#!/usr/bin/env python3
"""
Tree Autoencoder for Graph Classification — Multi-task Learning
================================================================
Dataset  : TUDataset (PROTEINS | ENZYMES)

Architecture
------------
Encoder (DiffPool-style soft tree):
  • SoftTreeEncoder  — DenseGIN message passing → learnable softmax assignment
                       per level → coarsened (x', A') = (S^T z, S^T A S).
  • TreeDecoder      — Unpools the root embedding to leaf level via the S
                       matrices, then reconstructs both adjacency (inner
                       product → BCE) and node features (linear head → MSE).
  • TreePredictor    — Bottom-up MLPs over the tree, root mean-pool → cls head.

Training (per fold)
-------------------
  Phase 1 — AE warmup:        adj-BCE + feat-MSE on encoder + decoder.
  Phase 2 — Joint finetuning: cls + adj-BCE + feat-MSE + entropy.
                              Encoder unfrozen with smaller LR.

Reporting
---------
  Stratified k-fold CV (default 10). Each fold: 90/10 train/val on the
  non-test remainder, val-checkpointed test eval. Final report is mean ± std
  test accuracy across folds. Use --folds 1 to revert to a single split.

Usage
-----
  python tree_ae_graph_clf.py --dataset ENZYMES --depth 3 --hidden 128
  python tree_ae_graph_clf.py --dataset ENZYMES --folds 1     # single split
"""

import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric.transforms as T
from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader
from torch_geometric.utils import to_dense_adj, to_dense_batch
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR
from sklearn.model_selection import StratifiedKFold, train_test_split


# ─────────────────────────── CLI ───────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset',     default='ENZYMES',
                   choices=['PROTEINS', 'ENZYMES'])
    p.add_argument('--depth',       type=int,   default=2,
                   help='Tree depth (3–5)')
    p.add_argument('--hidden',      type=int,   default=64)
    p.add_argument('--epochs',      type=int,   default=300)
    p.add_argument('--pretrain_epochs', type=int, default=150,
                   help='AE-only warm-up before classifier fine-tuning')
    p.add_argument('--batch_size',  type=int,   default=32)
    p.add_argument('--lr',          type=float, default=1e-3,
                   help='Predictor LR; also encoder LR in Phase 1')
    p.add_argument('--enc_lr',      type=float, default=1e-4,
                   help='Encoder LR in Phase 2 (lower than --lr to avoid '
                        'clobbering the pretrained representation)')
    p.add_argument('--ae_weight',   type=float, default=0.2,
                   help='Adjacency reconstruction loss weight')
    p.add_argument('--feat_weight', type=float, default=0.5,
                   help='Node-feature reconstruction loss weight')
    p.add_argument('--cls_weight',  type=float, default=1.0,
                   help='Classification loss weight')
    p.add_argument('--ent_weight',  type=float, default=0.01,
                   help='Assignment entropy regularisation weight')
    p.add_argument('--ratio',       type=int,   default=3,
                   help='Cluster-size reduction ratio per level')
    p.add_argument('--folds',       type=int,   default=10,
                   help='Stratified k-fold CV; use 1 for a single 70/10/20 split')
    p.add_argument('--seed',        type=int,   default=42)
    p.add_argument('--data_root',   default='../data')
    p.add_argument('--no_viz',      action='store_true',
                   help='Skip post-training visualization plots')
    return p.parse_args()


DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


# ─────────────────────── Dense GIN Layer ───────────────────────
class DenseGIN(nn.Module):
    """
    Graph Isomorphism Network on dense [B, N, F] tensors.
        h_i = MLP( (1 + ε) x_i + Σ_{j∈N(i)} x_j )
    ε is a learnable scalar (Xu et al., 2019). The MLP is two linear layers
    with a ReLU between them; LayerNorm + ReLU after to keep activations
    bounded under wide degree distributions.
    """
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim),
        )
        self.ln = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor, adj: torch.Tensor,
                mask: torch.Tensor | None = None) -> torch.Tensor:
        h = (1.0 + self.eps) * x + torch.bmm(adj, x)
        h = self.mlp(h)
        h = self.ln(h)
        if mask is not None:
            h = h * mask.unsqueeze(-1).float()
        return F.relu(h)


# ──────────────── One Level of the Soft-Tree Encoder ───────────
class EncoderLevel(nn.Module):
    """
    At level l:
      z   = GCN_embed(x, A)                    node embeddings [B, N, H]
      s   = softmax(GCN_assign(x, A) W)        soft assignment [B, N, K]
      x'  = S^T z                              pooled features [B, K, H]
      A'  = S^T A S                            pooled adjacency [B, K, K]
    """
    def __init__(self, in_dim: int, hidden: int, k_next: int):
        super().__init__()
        self.embed_gin  = DenseGIN(in_dim, hidden)
        self.assign_gin = DenseGIN(in_dim, hidden)
        self.assign_lin = nn.Linear(hidden, k_next)

    def forward(self, x, adj, mask):
        z = self.embed_gin(x, adj, mask)            # [B, N, H]

        # Soft assignment: mask padding → softmax → re-zero padding
        s = self.assign_gin(x, adj, mask)           # [B, N, H]
        s = self.assign_lin(s)                      # [B, N, K]

        # Dynamic cluster cap: never cluster more than the fewest real nodes in the batch

        s = s.masked_fill(~mask.unsqueeze(-1), float('-inf'))
        s = torch.softmax(s, dim=-1)
        s = torch.nan_to_num(s, nan=0.0)            # guard all-pad rows
        s = s * mask.unsqueeze(-1).float()

        # Coarsen
        x_next   = torch.bmm(s.transpose(1, 2), z)                      # [B,K,H]
        adj_next = torch.bmm(s.transpose(1, 2), torch.bmm(adj, s))      # [B,K,K]
        return z, s, x_next, adj_next


# ──────────────── Hierarchical Soft-Tree Encoder ───────────────
class SoftTreeEncoder(nn.Module):
    """
    Chains `depth` EncoderLevel modules to build a tree with
    geometrically decreasing cluster counts.

    Returns per-level:
      embeddings  — z_l   [B, N_l, H]  (GCN output, used by predictor)
      assigns     — S_l   [B, N_l, K_{l+1}]
      xs          — x_l   [B, N_l, H]  (pooled features, used by decoder)
      adjs        — A_l   [B, N_l, N_l]
      masks       — mask_l [B, N_l]
    """
    def __init__(self, in_dim: int, hidden: int, cluster_sizes: list[int]):
        super().__init__()
        dims = [in_dim] + [hidden] * len(cluster_sizes)
        self.levels = nn.ModuleList([
            EncoderLevel(dims[l], hidden, cluster_sizes[l])
            for l in range(len(cluster_sizes))
        ])

    def forward(self, x, adj, mask):
        embeddings, assigns         = [], []
        xs, adjs, masks             = [x], [adj], [mask]
        cur_x, cur_adj, cur_mask    = x, adj, mask

        for level in self.levels:
            z, s, x_next, adj_next = level(cur_x, cur_adj, cur_mask)
            embeddings.append(z)
            assigns.append(s)
            B, K = x_next.shape[:2]
            next_mask = torch.ones(B, K, dtype=torch.bool, device=x.device)
            xs.append(x_next)
            adjs.append(adj_next)
            masks.append(next_mask)
            cur_x, cur_adj, cur_mask = x_next, adj_next, next_mask

        return embeddings, assigns, xs, adjs, masks


# ─────────────────── Adjacency + Feature Decoder ───────────────
class TreeDecoder(nn.Module):
    """
    Upsample the root embedding back to leaf level via the assignment
    matrices (S_l @ h_{l+1} unpools coarse → fine), then reconstruct:
      • adjacency  via inner product:  A_recon = h h^T   (logits)
      • node feats via linear head:    X_recon = W_x h
    Returning both lets the AE objective use both topology and node
    chemistry — important on ENZYMES where node attributes carry most
    of the class signal.
    """
    def __init__(self, hidden: int, in_dim: int):
        super().__init__()
        self.proj      = nn.Linear(hidden, hidden)
        self.feat_head = nn.Linear(hidden, in_dim)

    def forward(self, xs: list, assigns: list):
        h = self.proj(xs[-1])                   # [B, K_root, H]
        for s in reversed(assigns):             # s: [B, N_fine, K_coarse]
            h = torch.bmm(s, h)                # [B, N_fine, H]
        adj_logits = torch.bmm(h, h.transpose(1, 2))   # [B, N_leaf, N_leaf]
        x_recon    = self.feat_head(h)                 # [B, N_leaf, F]
        return adj_logits, x_recon


# ──────────────────── Tree Predictor ───────────────────────────
class TreePredictor(nn.Module):
    """
    Bottom-up message passing through the soft tree:
      1. Transform leaf embeddings with MLP_0.
      2. Aggregate to parent: h_{l+1} = S_l^T h_l.
      3. Apply MLP_{l+1} at each parent level.
      4. Mean-pool the root and classify.
    """
    def __init__(self, hidden: int, num_classes: int, depth: int):
        super().__init__()
        self.mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden, hidden), nn.ReLU(),
                nn.Linear(hidden, hidden), nn.LayerNorm(hidden),
            )
            for _ in range(depth + 1)           # one per level (leaf→root)
        ])
        self.cls = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, embeddings: list, assigns: list) -> torch.Tensor:
        # embeddings[l]: [B, N_l, H]  — GCN output at each level
        # assigns[l]:    [B, N_l, K_{l+1}]
        h = self.mlps[0](embeddings[0])         # [B, N_leaf, H]

        for l, s in enumerate(assigns):
            # Aggregate children → parents
            h = torch.bmm(s.transpose(1, 2), h) # [B, K, H]
            h = self.mlps[l + 1](h)

        # h: [B, K_root, H] — mean pool then classify
        return self.cls(h.mean(dim=1))           # [B, num_classes]


# ──────────────────── Full Model ───────────────────────────────
class TreeAE(nn.Module):
    def __init__(self, in_dim: int, hidden: int, num_classes: int,
                 depth: int, cluster_sizes: list[int]):
        super().__init__()
        self.encoder   = SoftTreeEncoder(in_dim, hidden, cluster_sizes)
        self.decoder   = TreeDecoder(hidden, in_dim)
        self.predictor = TreePredictor(hidden, num_classes, depth)

    def forward(self, x, adj, mask):
        embeddings, assigns, xs, adjs, masks = self.encoder(x, adj, mask)
        adj_logits, x_recon = self.decoder(xs, assigns)
        A_recon = torch.sigmoid(adj_logits)                  # probabilities for external callers
        logits  = self.predictor(embeddings, assigns)
        return logits, A_recon, x_recon, assigns


# ─────────────────────── Loss Functions ────────────────────────
def reconstruction_loss(A_logits: torch.Tensor, A_true: torch.Tensor,
                        mask: torch.Tensor, pos_weight: float = 1.0) -> torch.Tensor:
    """Masked weighted BCE (from logits) between reconstructed and true adjacency."""
    valid  = mask.unsqueeze(1) & mask.unsqueeze(2)          # [B, N, N]
    target = A_true.clamp(0, 1).float()
    pw     = torch.tensor(pos_weight, dtype=torch.float32, device=A_logits.device)
    loss   = F.binary_cross_entropy_with_logits(A_logits, target, pos_weight=pw, reduction='none')
    denom  = valid.float().sum().clamp(min=1)
    return (loss * valid.float()).sum() / denom


def feature_loss(x_recon: torch.Tensor, x_true: torch.Tensor,
                 mask: torch.Tensor) -> torch.Tensor:
    """Masked MSE between reconstructed and true node features."""
    diff  = (x_recon - x_true).pow(2)                 # [B, N, F]
    m     = mask.unsqueeze(-1).float()
    denom = m.sum().clamp(min=1) * x_true.size(-1)
    return (diff * m).sum() / denom


def assignment_entropy(assigns: list) -> torch.Tensor:
    """Mean entropy of soft-assignment distributions (minimised → sharper)."""
    total = assigns[0].new_zeros(1)
    for s in assigns:
        ent   = -(s * (s + 1e-8).log()).sum(-1)  # [B, N]
        total = total + ent.mean()
    return total


# ────────────────────── Data Utilities ─────────────────────────
def load_dataset(name: str, root: str) -> TUDataset:
    ds = TUDataset(root=root, name=name, use_node_attr=True)
    if ds.num_node_features == 0:
        max_deg = 0
        for d in ds:
            if d.num_nodes > 0 and d.edge_index.numel() > 0:
                deg = (d.edge_index[0]
                         .bincount(minlength=d.num_nodes).max().item())
                max_deg = max(max_deg, int(deg))
        ds = TUDataset(root=root, name=name,
                       transform=T.OneHotDegree(max_deg))
    return ds


def compute_cluster_sizes(avg_nodes: float, depth: int, ratio: int) -> list[int]:
    """Geometrically decreasing cluster counts: avg_nodes / ratio^l."""
    sizes, k = [], int(avg_nodes)
    for _ in range(depth):
        k = max(1, k // ratio)
        sizes.append(k)
    return sizes


def to_dense(batch, device):
    data  = batch.to(device)
    x, mask = to_dense_batch(data.x, data.batch)                    # [B,N,F], [B,N]
    adj     = to_dense_adj(data.edge_index, data.batch,
                            max_num_nodes=x.size(1))                 # [B,N,N]
    y       = data.y.view(-1)                                        # [B]
    return x, adj, mask, y


# ─────────────────── Training / Evaluation ─────────────────────
@torch.no_grad()
def compute_pos_weight(loader, device: str) -> float:
    """Neg/pos ratio of adjacency entries across the training set."""
    total_pos = total_valid = 0
    for batch in loader:
        _, adj, mask, _ = to_dense(batch, device)
        valid        = mask.unsqueeze(1) & mask.unsqueeze(2)
        total_pos   += (adj.clamp(0, 1) * valid.float()).sum().item()
        total_valid += valid.float().sum().item()
    neg = total_valid - total_pos
    return neg / max(total_pos, 1.0)


def pretrain_epoch(model, loader, opt, args, device,
                   pos_weight: float = 1.0) -> tuple[float, float, float]:
    """AE-only warmup: adjacency + feature reconstruction (no classification).
    Returns (adj_loss, feat_loss, mean_root_norm). Root norm tracking is kept
    as a diagnostic for the norm-growth / collinearity failure mode."""
    model.train()
    total_adj = total_feat = total_norm = n = 0
    for batch in loader:
        x, adj, mask, _ = to_dense(batch, device)
        opt.zero_grad()
        embeddings, assigns, xs, _, _ = model.encoder(x, adj, mask)
        A_logits, x_recon = model.decoder(xs, assigns)

        adj_l  = reconstruction_loss(A_logits, adj, mask, pos_weight)
        feat_l = feature_loss(x_recon, x, mask)
        loss   = args.ae_weight * adj_l + args.feat_weight * feat_l

        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(model.encoder.parameters()) + list(model.decoder.parameters()), 2.0
        )
        opt.step()
        bs           = mask.size(0)
        total_adj   += adj_l.item()  * bs
        total_feat  += feat_l.item() * bs
        total_norm  += xs[-1].norm(dim=-1).mean().item() * bs
        n           += bs
    return total_adj / n, total_feat / n, total_norm / n


def train_epoch(model, loader, opt, args, device, pos_weight: float = 1.0):
    """Joint multi-task pass: cls + adj-AE + feat-AE + assignment entropy.
    Encoder is unfrozen — reconstruction acts as a regulariser, not a frozen
    pre-feature."""
    model.train()
    total_loss = total_cls = total_adj = total_feat = n = 0
    for batch in loader:
        x, adj, mask, y = to_dense(batch, device)
        opt.zero_grad()

        embeddings, assigns, xs, _, _ = model.encoder(x, adj, mask)
        A_logits, x_recon = model.decoder(xs, assigns)
        logits = model.predictor(embeddings, assigns)

        cls    = F.cross_entropy(logits, y)
        adj_l  = reconstruction_loss(A_logits, adj, mask, pos_weight)
        feat_l = feature_loss(x_recon, x, mask)
        ent    = assignment_entropy(assigns)

        loss = (args.cls_weight  * cls
                + args.ae_weight   * adj_l
                + args.feat_weight * feat_l
                + args.ent_weight  * ent)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

        bs          = y.size(0)
        total_loss += loss.item()  * bs
        total_cls  += cls.item()   * bs
        total_adj  += adj_l.item() * bs
        total_feat += feat_l.item()* bs
        n          += bs

    return total_loss / n, total_cls / n, total_adj / n, total_feat / n


@torch.no_grad()
def evaluate(model, loader, device) -> float:
    model.eval()
    correct = total = 0
    for batch in loader:
        x, adj, mask, y = to_dense(batch, device)
        logits, _, _, _ = model(x, adj, mask)
        correct        += (logits.argmax(-1) == y).sum().item()
        total          += y.size(0)
    return correct / total


# ──────────────────────── Splits ───────────────────────────────
def make_fold_splits(labels: np.ndarray, n_folds: int, seed: int):
    """Yield (train_idx, val_idx, test_idx) per fold.
    Stratified k-fold for the test slice; the remaining 90% is split
    stratified 90/10 into train/val. With n_folds == 1, fall back to a
    single stratified 70/10/20 split."""
    n = len(labels)
    idx = np.arange(n)

    if n_folds == 1:
        rest, test = train_test_split(
            idx, test_size=0.20, stratify=labels, random_state=seed
        )
        train, val = train_test_split(
            rest, test_size=0.125,                   # 0.125 * 0.8 = 0.10 of total
            stratify=labels[rest], random_state=seed,
        )
        yield train, val, test
        return

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for rest_idx, test_idx in skf.split(idx, labels):
        rest_labels  = labels[rest_idx]
        train, val   = train_test_split(
            rest_idx, test_size=0.10,
            stratify=rest_labels, random_state=seed,
        )
        yield train, val, test_idx


# ──────────────────────── Per-fold Runner ──────────────────────
def run_fold(fold_idx: int, n_folds: int, ds, train_idx, val_idx, test_idx,
             args, cluster_sizes, verbose: bool):
    """One fold: pretrain → joint finetune → test.
    Returns (best_val, test_acc, model_with_best_weights, test_ds, history)."""
    train_ds = ds[torch.as_tensor(train_idx, dtype=torch.long)]
    val_ds   = ds[torch.as_tensor(val_idx,   dtype=torch.long)]
    test_ds  = ds[torch.as_tensor(test_idx,  dtype=torch.long)]

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size)
    test_loader  = DataLoader(test_ds,  batch_size=args.batch_size)

    model = TreeAE(
        in_dim        = ds.num_node_features,
        hidden        = args.hidden,
        num_classes   = ds.num_classes,
        depth         = args.depth,
        cluster_sizes = cluster_sizes,
    ).to(DEVICE)

    pos_weight = compute_pos_weight(train_loader, DEVICE)
    if verbose:
        print(f"\n--- Fold {fold_idx}/{n_folds} ---")
        print(f"  train/val/test = {len(train_ds)}/{len(val_ds)}/{len(test_ds)}  "
              f"pos_weight = {pos_weight:.2f}")

    history = {
        "pretrain_epoch": [], "pretrain_adj": [], "pretrain_feat": [], "pretrain_norm": [],
        "finetune_epoch": [], "finetune_loss": [], "finetune_cls": [],
        "finetune_adj":   [], "finetune_feat": [],
        "finetune_train_acc": [], "finetune_val_acc": [],
    }

    # ── Phase 1: AE pretraining ──
    opt_ae   = Adam(
        list(model.encoder.parameters()) + list(model.decoder.parameters()),
        lr=args.lr, weight_decay=1e-4,
    )
    sched_ae = StepLR(opt_ae, step_size=50, gamma=0.5)

    for epoch in range(1, args.pretrain_epochs + 1):
        adj_l, feat_l, norm_h = pretrain_epoch(
            model, train_loader, opt_ae, args, DEVICE, pos_weight
        )
        sched_ae.step()
        if epoch % 10 == 0:
            history["pretrain_epoch"].append(epoch)
            history["pretrain_adj"].append(adj_l)
            history["pretrain_feat"].append(feat_l)
            history["pretrain_norm"].append(norm_h)
            if verbose:
                print(f"  [P1 {epoch:3d}/{args.pretrain_epochs}]  "
                      f"adj={adj_l:.4f}  feat={feat_l:.4f}  ‖h_root‖={norm_h:.3f}")

    # ── Phase 2: joint end-to-end finetuning (encoder unfrozen) ──
    opt_joint = Adam([
        {'params': model.encoder.parameters(),   'lr': args.enc_lr},
        {'params': model.decoder.parameters(),   'lr': args.enc_lr},
        {'params': model.predictor.parameters(), 'lr': args.lr},
    ], weight_decay=1e-4)
    sched_joint = StepLR(opt_joint, step_size=50, gamma=0.5)

    best_val, best_state = 0.0, None
    for epoch in range(1, args.epochs + 1):
        loss_l, cls_l, adj_l, feat_l = train_epoch(
            model, train_loader, opt_joint, args, DEVICE, pos_weight
        )
        sched_joint.step()

        if epoch % 10 == 0:
            tr_acc  = evaluate(model, train_loader, DEVICE)
            val_acc = evaluate(model, val_loader,   DEVICE)
            history["finetune_epoch"].append(epoch)
            history["finetune_loss"].append(loss_l)
            history["finetune_cls"].append(cls_l)
            history["finetune_adj"].append(adj_l)
            history["finetune_feat"].append(feat_l)
            history["finetune_train_acc"].append(tr_acc)
            history["finetune_val_acc"].append(val_acc)
            if val_acc > best_val:
                best_val   = val_acc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if verbose:
                print(f"  [P2 {epoch:3d}/{args.epochs}]  "
                      f"cls={cls_l:.4f} adj={adj_l:.4f} feat={feat_l:.4f}  "
                      f"train={tr_acc:.3f} val={val_acc:.3f}")

    if best_state is not None:
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})

    test_acc = evaluate(model, test_loader, DEVICE)
    print(f"  Fold {fold_idx}/{n_folds}  best_val={best_val:.4f}  test={test_acc:.4f}")
    return best_val, test_acc, model, test_ds, history


# ──────────────────────── Entry Point ──────────────────────────
def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(f"\n{'='*60}")
    print(f"  Tree-AE Graph Classification  |  {args.dataset}")
    print(f"{'='*60}")

    ds = load_dataset(args.dataset, args.data_root)
    print(f"  Graphs       : {len(ds)}")
    print(f"  Classes      : {ds.num_classes}")
    print(f"  Node features: {ds.num_node_features}")

    avg_nodes     = sum(d.num_nodes for d in ds) / len(ds)
    cluster_sizes = compute_cluster_sizes(avg_nodes, args.depth, args.ratio)
    print(f"  Avg nodes    : {avg_nodes:.1f}")
    print(f"  Tree depth   : {args.depth}")
    print(f"  Cluster sizes: {cluster_sizes}  (leaf → root)")
    print(f"  CV folds     : {args.folds}")
    print(f"  Device       : {DEVICE}")

    # Stratified labels for splitting
    labels = np.array([int(d.y.item()) for d in ds])

    val_accs, test_accs = [], []
    last_model = last_test_ds = last_history = None
    verbose = (args.folds == 1)        # full per-epoch logs only on single split

    for fold_idx, (tr, va, te) in enumerate(
        make_fold_splits(labels, args.folds, args.seed), start=1
    ):
        # Reseed each fold so per-fold randomness (init, shuffle order) is
        # reproducible without coupling folds to each other.
        torch.manual_seed(args.seed + fold_idx)
        best_val, test_acc, model, test_ds, history = run_fold(
            fold_idx, args.folds, ds, tr, va, te,
            args, cluster_sizes, verbose=verbose,
        )
        val_accs.append(best_val)
        test_accs.append(test_acc)
        last_model, last_test_ds, last_history = model, test_ds, history

    val_arr  = np.array(val_accs)
    test_arr = np.array(test_accs)
    print(f"\n{'='*60}")
    if args.folds == 1:
        print(f"  Best val accuracy : {val_arr[0]:.4f}")
        print(f"  Test accuracy     : {test_arr[0]:.4f}  (touched exactly once)")
        torch.save(last_model.state_dict(), 'best_model.pt')
        print("  Best model saved to best_model.pt")
    else:
        print(f"  {args.folds}-fold CV results")
        print(f"  Per-fold test    : "
              f"[{', '.join(f'{a:.3f}' for a in test_arr)}]")
        print(f"  Test accuracy    : {test_arr.mean():.4f} ± {test_arr.std():.4f}")
        print(f"  Best val accuracy: {val_arr.mean():.4f} ± {val_arr.std():.4f}")
    print(f"{'='*60}")

    # ── Visualizations (last fold, or single split) ─────────────
    if not args.no_viz:
        import json
        from visualize import render_all, OUT
        OUT.mkdir(exist_ok=True)
        with open(OUT / "training_history.json", "w") as f:
            json.dump(last_history, f, indent=2)
        if args.folds > 1:
            print(f"\n[viz] Plots are from fold {args.folds} of {args.folds}.")
        render_all(
            last_model, last_history, last_test_ds,
            num_classes   = ds.num_classes,
            cluster_sizes = cluster_sizes,
            batch_size    = args.batch_size,
        )


if __name__ == '__main__':
    main()
