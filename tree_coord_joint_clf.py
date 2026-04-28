#!/usr/bin/env python3
"""
Tree Coordinate-Clustering for Graph Classification — Joint Training
====================================================================
Dataset : TUDataset (ENZYMES default; PROTEINS supported)

Architecture
------------
A shared feed-forward NodeEncoder maps each node's raw features to a hidden
representation r. r is used twice:
  • Coordinate path  : r → CoordNet f → coords ∈ R^{coord_dim}
                       coords feed a coord-AE (adj BCE + feat MSE) and
                       a HierarchicalSoftCluster that emits the assignment
                       matrices S_l for the tree.
  • Classification   : (r, adj) → leaf DenseGIN → bottom-up MLPs aggregated
                       by S_l → root features (K_root × H) concatenated and
                       projected to logits.

Training
--------
Single joint optimiser. The total loss is

    L  =  cls_w · CE  +  adj_w · BCE(adj_logits, A)  +  feat_w · MSE(x_recon, x)

All gradients flow through all parameters every step — no detaches, no
two-phase warmup. The reconstruction terms act as auxiliary regularisation
on f and the encoder; the classification term shapes coords toward
class-discriminative clusters.

Notes vs. tree_coord_graph_clf
------------------------------
  • coord_dim defaulted to 16 (was 3) — wider channel for clustering
  • leaf DenseGIN restored in TreePredictor — classifier sees adjacency
  • adj decoder logits get a learnable bias — fixes the scale-invariance
    failure mode of pure -‖c_i − c_j‖²
  • cluster-size root floor raised to 4 — meaningful concat at the root
  • depth defaulted to 2 (was 3) — empirically better on ENZYMES
  • folds defaulted to 10 — single-fold variance was below the noise floor

Usage
-----
  python tree_coord_joint_clf.py --dataset ENZYMES
  python tree_coord_joint_clf.py --dataset ENZYMES --folds 1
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
                   help='Tree depth (number of clustering levels)')
    p.add_argument('--hidden',      type=int,   default=64)
    p.add_argument('--coord_dim',   type=int,   default=16,
                   help='Dimensionality of coords (3 for visualisation runs)')
    p.add_argument('--temperature', type=float, default=0.5,
                   help='Softmax temperature for distance → assignment')
    p.add_argument('--epochs',      type=int,   default=300)
    p.add_argument('--batch_size',  type=int,   default=32)
    p.add_argument('--lr',          type=float, default=1e-3)
    p.add_argument('--cls_weight',  type=float, default=1.0)
    p.add_argument('--adj_weight',  type=float, default=0.2)
    p.add_argument('--feat_weight', type=float, default=0.5)
    p.add_argument('--ratio',       type=int,   default=3,
                   help='Cluster-size reduction ratio per level')
    p.add_argument('--root_floor',  type=int,   default=4,
                   help='Minimum number of root clusters')
    p.add_argument('--folds',       type=int,   default=10,
                   help='Stratified k-fold CV; use 1 for single 70/10/20 split')
    p.add_argument('--seed',        type=int,   default=42)
    p.add_argument('--data_root',   default='../data')
    return p.parse_args()


DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


# ─────────────────────── Dense GIN Layer ───────────────────────
class DenseGIN(nn.Module):
    """Standard GIN on dense [B, N, F] tensors: h_i = MLP((1+ε)x_i + Σ x_j)."""
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim),
        )
        self.ln = nn.LayerNorm(out_dim)

    def forward(self, x, adj, mask=None):
        h = (1.0 + self.eps) * x + torch.bmm(adj, x)
        h = self.ln(self.mlp(h))
        if mask is not None:
            h = h * mask.unsqueeze(-1).float()
        return F.relu(h)


class NeighborOnlyGIN(nn.Module):
    """Neighbour-only aggregation: h_i = MLP( Σ_{j ∈ N(i)} x_j )."""
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim),
        )
        self.ln = nn.LayerNorm(out_dim)

    def forward(self, x, adj, mask=None):
        h = torch.bmm(adj, x)
        h = self.ln(self.mlp(h))
        if mask is not None:
            h = h * mask.unsqueeze(-1).float()
        return F.relu(h)


# ──────────────────── Shared Node Encoder ─────────────────────
class NodeEncoder(nn.Module):
    """Per-node feed-forward encoder: x ↦ r."""
    def __init__(self, in_dim: int, hidden: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden),
        )
        self.ln = nn.LayerNorm(hidden)

    def forward(self, x, mask=None):
        r = F.relu(self.ln(self.mlp(x)))
        if mask is not None:
            r = r * mask.unsqueeze(-1).float()
        return r


# ─────────────────── Coordinate Net  f  ────────────────────────
class CoordNet(nn.Module):
    """f : (r, A) → coords ∈ R^{coord_dim}. First layer is neighbour-only."""
    def __init__(self, hidden: int, coord_dim: int = 16):
        super().__init__()
        self.neigh = NeighborOnlyGIN(hidden, hidden)
        self.refine = DenseGIN(hidden, hidden)
        self.coord_head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, coord_dim),
        )

    def forward(self, r, adj, mask):
        h = self.neigh(r, adj, mask)
        h = self.refine(h, adj, mask)
        coords = self.coord_head(h)
        if mask is not None:
            coords = coords * mask.unsqueeze(-1).float()
        return coords, h


# ───────────────── Coordinate Decoder ──────────────────────────
class CoordDecoder(nn.Module):
    """Reconstructs adj from coord pairwise -‖·‖² with a learnable bias
    (anchors the logit scale — pure -‖·‖² is invariant to coord rescaling
    so BCE has no preferred magnitude). Reconstructs node features by an
    MLP on coords."""
    def __init__(self, coord_dim: int, in_dim: int, hidden: int):
        super().__init__()
        self.feat_head = nn.Sequential(
            nn.Linear(coord_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, in_dim),
        )
        self.adj_bias = nn.Parameter(torch.zeros(1))

    def forward(self, coords):
        diff       = coords.unsqueeze(2) - coords.unsqueeze(1)
        adj_logits = -(diff.pow(2)).sum(-1) + self.adj_bias
        x_recon    = self.feat_head(coords)
        return adj_logits, x_recon


# ──────────────── Hierarchical Soft Clustering ────────────────
class HierarchicalSoftCluster(nn.Module):
    """Soft tree from coordinates. K_l learnable centroids per level in
    coord space; S_l[i,k] = softmax(-‖c_i − μ_k‖² / τ); parent coords are
    soft-weighted means of children coords."""
    def __init__(self, cluster_sizes: list[int], coord_dim: int = 16,
                 temperature: float = 0.5):
        super().__init__()
        self.centers = nn.ParameterList([
            nn.Parameter(torch.randn(k, coord_dim) * 0.5)
            for k in cluster_sizes
        ])
        self.temperature = temperature

    def forward(self, coords, mask):
        assigns          = []
        coords_per_level = [coords]
        masks            = [mask]
        cur_coords, cur_mask = coords, mask

        for centers in self.centers:
            B, N, _ = cur_coords.shape
            K       = centers.size(0)
            diff    = cur_coords.unsqueeze(2) - centers.view(1, 1, K, -1)
            logits  = -(diff.pow(2)).sum(-1) / self.temperature
            logits  = logits.masked_fill(~cur_mask.unsqueeze(-1), float('-inf'))
            s       = torch.softmax(logits, dim=-1)
            s       = torch.nan_to_num(s, nan=0.0) * cur_mask.unsqueeze(-1).float()
            assigns.append(s)

            denom       = s.sum(dim=1).clamp(min=1e-6).unsqueeze(-1)
            next_coords = torch.bmm(s.transpose(1, 2), cur_coords) / denom
            next_mask   = torch.ones(B, K, dtype=torch.bool, device=coords.device)

            coords_per_level.append(next_coords)
            masks.append(next_mask)
            cur_coords, cur_mask = next_coords, next_mask

        return assigns, coords_per_level, masks


# ──────────────── Tree Predictor (concat + project) ───────────
class TreePredictor(nn.Module):
    """Leaf DenseGIN over (r, adj) → bottom-up via S^T → concat root → project.

    The leaf GIN is the only place message passing reaches the classifier:
    without it the predictor sees just per-node FFN features at the leaves,
    and adjacency only enters via the (low-rank) cluster assignment."""
    def __init__(self, hidden: int, num_classes: int,
                 depth: int, root_size: int):
        super().__init__()
        self.leaf_gin = DenseGIN(hidden, hidden)
        self.mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden, hidden), nn.ReLU(),
                nn.Linear(hidden, hidden), nn.LayerNorm(hidden),
            )
            for _ in range(depth + 1)
        ])
        self.proj = nn.Sequential(
            nn.Linear(root_size * hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, num_classes),
        )
        self.root_size = root_size
        self.hidden    = hidden

    def forward(self, r, adj, mask, assigns):
        h = self.leaf_gin(r, adj, mask)
        h = self.mlps[0](h)
        for l, s in enumerate(assigns):
            h = torch.bmm(s.transpose(1, 2), h)
            h = self.mlps[l + 1](h)
        B = h.size(0)
        flat = h.reshape(B, self.root_size * self.hidden)
        return self.proj(flat)


# ──────────────────── Full Joint Model ────────────────────────
class TreeCoordModel(nn.Module):
    def __init__(self, in_dim: int, hidden: int, num_classes: int,
                 depth: int, cluster_sizes: list[int],
                 coord_dim: int = 16, temperature: float = 0.5):
        super().__init__()
        self.encoder    = NodeEncoder(in_dim, hidden)
        self.f          = CoordNet(hidden, coord_dim)
        self.f_decoder  = CoordDecoder(coord_dim, in_dim, hidden)
        self.cluster    = HierarchicalSoftCluster(cluster_sizes, coord_dim, temperature)
        self.predictor  = TreePredictor(hidden, num_classes, depth, cluster_sizes[-1])

    def forward(self, x, adj, mask):
        r                          = self.encoder(x, mask)
        coords, _                  = self.f(r, adj, mask)
        adj_logits, x_recon        = self.f_decoder(coords)
        assigns, coords_per_lvl, _ = self.cluster(coords, mask)
        logits                     = self.predictor(r, adj, mask, assigns)
        return logits, adj_logits, x_recon, coords, assigns


# ─────────────────────── Loss Functions ────────────────────────
def adj_recon_loss(adj_logits, adj_true, mask, pos_weight: float = 1.0):
    valid  = mask.unsqueeze(1) & mask.unsqueeze(2)
    target = adj_true.clamp(0, 1).float()
    pw     = torch.tensor(pos_weight, dtype=torch.float32, device=adj_logits.device)
    loss   = F.binary_cross_entropy_with_logits(
        adj_logits, target, pos_weight=pw, reduction='none')
    denom  = valid.float().sum().clamp(min=1)
    return (loss * valid.float()).sum() / denom


def feat_recon_loss(x_recon, x_true, mask):
    diff  = (x_recon - x_true).pow(2)
    m     = mask.unsqueeze(-1).float()
    denom = m.sum().clamp(min=1) * x_true.size(-1)
    return (diff * m).sum() / denom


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


def compute_cluster_sizes(avg_nodes: float, depth: int, ratio: int,
                          root_floor: int = 4) -> list[int]:
    """Geometrically decreasing cluster counts with a root floor. The floor
    is propagated upward so sizes remain non-increasing leaf → root."""
    sizes, k = [], int(avg_nodes)
    for _ in range(depth):
        k = max(1, k // ratio)
        sizes.append(k)
    sizes[-1] = max(sizes[-1], root_floor)
    for i in range(len(sizes) - 2, -1, -1):
        sizes[i] = max(sizes[i], sizes[i + 1])
    return sizes


def to_dense(batch, device):
    data    = batch.to(device)
    x, mask = to_dense_batch(data.x, data.batch)
    adj     = to_dense_adj(data.edge_index, data.batch, max_num_nodes=x.size(1))
    y       = data.y.view(-1)
    return x, adj, mask, y


@torch.no_grad()
def compute_pos_weight(loader, device: str) -> float:
    total_pos = total_valid = 0.0
    for batch in loader:
        _, adj, mask, _ = to_dense(batch, device)
        valid        = mask.unsqueeze(1) & mask.unsqueeze(2)
        total_pos   += (adj.clamp(0, 1) * valid.float()).sum().item()
        total_valid += valid.float().sum().item()
    neg = total_valid - total_pos
    return neg / max(total_pos, 1.0)


# ─────────────────── Training / Evaluation ─────────────────────
def train_epoch(model, loader, opt, args, device, pos_weight):
    model.train()
    total_loss = total_cls = total_adj = total_feat = total_acc = 0.0
    n = 0
    for batch in loader:
        x, adj, mask, y = to_dense(batch, device)
        opt.zero_grad()

        logits, adj_logits, x_recon, _, _ = model(x, adj, mask)
        cls   = F.cross_entropy(logits, y)
        a_l   = adj_recon_loss(adj_logits, adj, mask, pos_weight)
        f_l   = feat_recon_loss(x_recon, x, mask)
        loss  = (args.cls_weight  * cls
                 + args.adj_weight  * a_l
                 + args.feat_weight * f_l)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

        bs = y.size(0)
        total_loss += loss.item() * bs
        total_cls  += cls.item()  * bs
        total_adj  += a_l.item()  * bs
        total_feat += f_l.item()  * bs
        total_acc  += (logits.argmax(-1) == y).float().mean().item() * bs
        n          += bs

    return (total_loss / n, total_cls / n, total_adj / n,
            total_feat / n, total_acc / n)


@torch.no_grad()
def evaluate(model, loader, device) -> float:
    model.eval()
    correct = total = 0
    for batch in loader:
        x, adj, mask, y = to_dense(batch, device)
        logits, _, _, _, _ = model(x, adj, mask)
        correct += (logits.argmax(-1) == y).sum().item()
        total   += y.size(0)
    return correct / total


# ──────────────────────── Splits ───────────────────────────────
def make_fold_splits(labels: np.ndarray, n_folds: int, seed: int):
    n = len(labels)
    idx = np.arange(n)
    if n_folds == 1:
        rest, test = train_test_split(
            idx, test_size=0.20, stratify=labels, random_state=seed)
        train, val = train_test_split(
            rest, test_size=0.125,
            stratify=labels[rest], random_state=seed)
        yield train, val, test
        return
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for rest_idx, test_idx in skf.split(idx, labels):
        train, val = train_test_split(
            rest_idx, test_size=0.10,
            stratify=labels[rest_idx], random_state=seed)
        yield train, val, test_idx


# ──────────────────────── Per-fold Runner ──────────────────────
def run_fold(fold_idx, n_folds, ds, train_idx, val_idx, test_idx,
             args, cluster_sizes, verbose):
    train_ds = ds[torch.as_tensor(train_idx, dtype=torch.long)]
    val_ds   = ds[torch.as_tensor(val_idx,   dtype=torch.long)]
    test_ds  = ds[torch.as_tensor(test_idx,  dtype=torch.long)]

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size)
    test_loader  = DataLoader(test_ds,  batch_size=args.batch_size)

    model = TreeCoordModel(
        in_dim        = ds.num_node_features,
        hidden        = args.hidden,
        num_classes   = ds.num_classes,
        depth         = args.depth,
        cluster_sizes = cluster_sizes,
        coord_dim     = args.coord_dim,
        temperature   = args.temperature,
    ).to(DEVICE)

    pos_weight = compute_pos_weight(train_loader, DEVICE)
    if verbose:
        print(f"\n--- Fold {fold_idx}/{n_folds} ---")
        print(f"  train/val/test = {len(train_ds)}/{len(val_ds)}/{len(test_ds)}  "
              f"pos_weight = {pos_weight:.2f}")

    opt   = Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = StepLR(opt, step_size=50, gamma=0.5)

    best_val, best_state = 0.0, None
    for epoch in range(1, args.epochs + 1):
        loss, cls, a_l, f_l, tr_acc = train_epoch(
            model, train_loader, opt, args, DEVICE, pos_weight)
        sched.step()

        if epoch % 10 == 0:
            val_acc = evaluate(model, val_loader, DEVICE)
            if val_acc > best_val:
                best_val   = val_acc
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
            if verbose:
                print(f"  [{epoch:3d}/{args.epochs}]  "
                      f"cls={cls:.4f} adj={a_l:.4f} feat={f_l:.4f}  "
                      f"train={tr_acc:.3f} val={val_acc:.3f}")

    if best_state is not None:
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})

    test_acc = evaluate(model, test_loader, DEVICE)
    print(f"  Fold {fold_idx}/{n_folds}  best_val={best_val:.4f}  test={test_acc:.4f}")
    return best_val, test_acc


# ──────────────────────── Entry Point ──────────────────────────
def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(f"\n{'='*60}")
    print(f"  Tree-Coord Joint Graph Classification  |  {args.dataset}")
    print(f"{'='*60}")

    ds = load_dataset(args.dataset, args.data_root)
    print(f"  Graphs       : {len(ds)}")
    print(f"  Classes      : {ds.num_classes}")
    print(f"  Node features: {ds.num_node_features}")

    avg_nodes     = sum(d.num_nodes for d in ds) / len(ds)
    cluster_sizes = compute_cluster_sizes(
        avg_nodes, args.depth, args.ratio, args.root_floor)
    print(f"  Avg nodes    : {avg_nodes:.1f}")
    print(f"  Tree depth   : {args.depth}")
    print(f"  Cluster sizes: {cluster_sizes}  (leaf → root)")
    print(f"  Coord dim    : {args.coord_dim}")
    print(f"  Temperature  : {args.temperature}")
    print(f"  CV folds     : {args.folds}")
    print(f"  Device       : {DEVICE}")

    labels = np.array([int(d.y.item()) for d in ds])
    val_accs, test_accs = [], []
    verbose = (args.folds == 1)

    for fold_idx, (tr, va, te) in enumerate(
        make_fold_splits(labels, args.folds, args.seed), start=1
    ):
        torch.manual_seed(args.seed + fold_idx)
        best_val, test_acc = run_fold(
            fold_idx, args.folds, ds, tr, va, te,
            args, cluster_sizes, verbose=verbose)
        val_accs.append(best_val)
        test_accs.append(test_acc)

    val_arr  = np.array(val_accs)
    test_arr = np.array(test_accs)
    print(f"\n{'='*60}")
    if args.folds == 1:
        print(f"  Best val accuracy : {val_arr[0]:.4f}")
        print(f"  Test accuracy     : {test_arr[0]:.4f}")
    else:
        print(f"  {args.folds}-fold CV results")
        print(f"  Per-fold test    : "
              f"[{', '.join(f'{a:.3f}' for a in test_arr)}]")
        print(f"  Test accuracy    : {test_arr.mean():.4f} ± {test_arr.std():.4f}")
        print(f"  Best val accuracy: {val_arr.mean():.4f} ± {val_arr.std():.4f}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
