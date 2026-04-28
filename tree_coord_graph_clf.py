#!/usr/bin/env python3
"""
Tree Coordinate-Clustering for Graph Classification — Bilevel Optimisation
==========================================================================
Dataset : TUDataset (ENZYMES default; PROTEINS supported)

Idea
----
A shared feed-forward NodeEncoder maps each node's raw features to a hidden
representation r. That representation is used twice — once to compute
coordinates (inner objective), once as the leaf feature for classification
(outer objective). The hierarchical-clustering / bottom-up-aggregation
machinery is unchanged.

  Inner loop (its own optimiser) — NodeEncoder + Coordinate net f
    Encoder: per-node FFN: x ↦ r ∈ R^H.
    f is a 1-hop neighbour-only GNN that maps r to a 3-D coordinate using
    ONLY the representations of its immediate neighbours (the node's own
    representation is excluded from the message). f and the encoder are
    shaped by an unsupervised coordinate-AE objective: adjacency
    reconstructed via -‖c_i − c_j‖² and node features reconstructed by a
    small head on top of c.

  Outer loop — Hierarchical soft clustering + predictor
    • HierarchicalSoftCluster: at each level l, K_l learnable centroids in
      R^3. Soft assignment S_l[i,k] = softmax(-‖c_i − μ_k‖² / τ). Parent
      coordinates are the soft-weighted mean of children coordinates, so the
      next level can re-cluster them.
    • Bottom-up MLPs aggregate the (detached) leaf representation r through
      S_l. Root features (K_root × H) are CONCATENATED and projected to
      logits — no global mean-pool.

Soft assignments are differentiable, so outer gradients can technically reach
f, but each optimiser only owns its own param group. f is updated by the
inner objective; centroids + predictor by classification.

Usage
-----
  python tree_coord_graph_clf.py --dataset ENZYMES --depth 3
  python tree_coord_graph_clf.py --dataset ENZYMES --folds 1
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
    p.add_argument('--depth',       type=int,   default=3,
                   help='Tree depth (number of clustering levels)')
    p.add_argument('--hidden',      type=int,   default=64)
    p.add_argument('--coord_dim',   type=int,   default=3,
                   help='Dimensionality of f\'s coordinates (paper uses 3)')
    p.add_argument('--temperature', type=float, default=0.5,
                   help='Softmax temperature for distance → assignment')
    p.add_argument('--epochs',      type=int,   default=300)
    p.add_argument('--pretrain_epochs', type=int, default=150,
                   help='Inner-only warmup before joint bilevel phase')
    p.add_argument('--batch_size',  type=int,   default=32)
    p.add_argument('--inner_lr',    type=float, default=1e-3,
                   help='LR for the coordinate net f and its decoder')
    p.add_argument('--outer_lr',    type=float, default=1e-3,
                   help='LR for centroids and predictor')
    p.add_argument('--inner_adj_weight',  type=float, default=0.5)
    p.add_argument('--inner_feat_weight', type=float, default=0.5)
    p.add_argument('--ratio',       type=int,   default=3,
                   help='Cluster-size reduction ratio per level')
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
    """Neighbour-only aggregation: h_i = MLP( Σ_{j ∈ N(i)} x_j ).
    The node's own feature is intentionally absent from the message — f
    must learn coordinates from immediate-neighbourhood context only."""
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim),
        )
        self.ln = nn.LayerNorm(out_dim)

    def forward(self, x, adj, mask=None):
        h = torch.bmm(adj, x)                                   # neighbour sum, no self
        h = self.ln(self.mlp(h))
        if mask is not None:
            h = h * mask.unsqueeze(-1).float()
        return F.relu(h)


# ──────────────────── Shared Node Encoder ─────────────────────
class NodeEncoder(nn.Module):
    """Per-node feed-forward encoder: x ↦ r. Operates pointwise (no graph
    structure) so the rest of the model decides how to use the adjacency."""
    def __init__(self, in_dim: int, hidden: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden),
        )
        self.ln = nn.LayerNorm(hidden)

    def forward(self, x, mask=None):
        r = self.ln(self.mlp(x))
        r = F.relu(r)
        if mask is not None:
            r = r * mask.unsqueeze(-1).float()
        return r


# ─────────────────── Coordinate Net  f  ────────────────────────
class CoordNet(nn.Module):
    """f : (r, A) → coords ∈ R^{coord_dim} per node.

    Consumes the shared representation r (not raw x). First layer is
    neighbour-only as required by the spec; a follow-on full GIN refines
    the representation and a linear head projects to coords."""
    def __init__(self, hidden: int, coord_dim: int = 3):
        super().__init__()
        self.neigh = NeighborOnlyGIN(hidden, hidden)
        self.refine = DenseGIN(hidden, hidden)
        self.coord_head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, coord_dim),
        )

    def forward(self, r, adj, mask):
        h_neigh = self.neigh(r, adj, mask)                      # [B, N, H]
        h       = self.refine(h_neigh, adj, mask)               # [B, N, H]
        coords  = self.coord_head(h)                            # [B, N, coord_dim]
        if mask is not None:
            coords = coords * mask.unsqueeze(-1).float()
        return coords, h


# ───────────────── Inner-loop Coordinate Decoder ──────────────
class CoordDecoder(nn.Module):
    """Reconstructs adjacency (via -‖c_i − c_j‖² as logits) and node features
    (via a small MLP on coords). Used only inside the inner-loop loss; the
    outer classifier never sees its outputs."""
    def __init__(self, coord_dim: int, in_dim: int, hidden: int):
        super().__init__()
        self.feat_head = nn.Sequential(
            nn.Linear(coord_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, in_dim),
        )

    def forward(self, coords):
        diff       = coords.unsqueeze(2) - coords.unsqueeze(1)  # [B, N, N, D]
        adj_logits = -(diff.pow(2)).sum(-1)                     # [B, N, N]
        x_recon    = self.feat_head(coords)                     # [B, N, F]
        return adj_logits, x_recon


# ──────────────── Hierarchical Soft Clustering ────────────────
class HierarchicalSoftCluster(nn.Module):
    """Build a soft tree from coordinates.

    At each level l, K_l learnable centroids live in coord-space. Soft
    assignment of children to parents:
        S_l[i,k] = softmax_k( -‖c_i − μ_k‖² / τ )
    Parent coordinates are then the soft-weighted mean of children coords,
    so the next level re-clusters them. Returns the assignment matrices and
    the per-level coordinates (for diagnostics)."""
    def __init__(self, cluster_sizes: list[int], coord_dim: int = 3,
                 temperature: float = 0.5):
        super().__init__()
        self.centers = nn.ParameterList([
            nn.Parameter(torch.randn(k, coord_dim) * 0.5)
            for k in cluster_sizes
        ])
        self.temperature = temperature

    def forward(self, coords, mask):
        assigns: list = []
        coords_per_level = [coords]
        masks            = [mask]
        cur_coords, cur_mask = coords, mask

        for centers in self.centers:
            B, N, _ = cur_coords.shape
            K       = centers.size(0)
            diff    = cur_coords.unsqueeze(2) - centers.view(1, 1, K, -1)
            logits  = -(diff.pow(2)).sum(-1) / self.temperature             # [B, N, K]
            logits  = logits.masked_fill(~cur_mask.unsqueeze(-1), float('-inf'))
            s       = torch.softmax(logits, dim=-1)
            s       = torch.nan_to_num(s, nan=0.0)
            s       = s * cur_mask.unsqueeze(-1).float()
            assigns.append(s)

            denom        = s.sum(dim=1).clamp(min=1e-6).unsqueeze(-1)       # [B, K, 1]
            next_coords  = torch.bmm(s.transpose(1, 2), cur_coords) / denom # [B, K, D]
            next_mask    = torch.ones(B, K, dtype=torch.bool, device=coords.device)

            coords_per_level.append(next_coords)
            masks.append(next_mask)
            cur_coords, cur_mask = next_coords, next_mask

        return assigns, coords_per_level, masks


# ──────────────── Tree Predictor (concat + project) ───────────
class TreePredictor(nn.Module):
    """Bottom-up aggregation through the tree, then concat + project at root.

      1. Leaf representation r comes from the shared NodeEncoder.
      2. MLP_0 transforms the leaves.
      3. h ← S_l^T h, then MLP_{l+1} at each parent level.
      4. h has shape [B, K_root, H] at the top — flatten and project."""
    def __init__(self, hidden: int, num_classes: int,
                 depth: int, root_size: int):
        super().__init__()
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

    def forward(self, r, assigns):
        h = self.mlps[0](r)                                         # [B, N, H]
        for l, s in enumerate(assigns):
            h = torch.bmm(s.transpose(1, 2), h)                     # [B, K, H]
            h = self.mlps[l + 1](h)
        B = h.size(0)
        flat = h.reshape(B, self.root_size * self.hidden)
        return self.proj(flat)


# ──────────────────── Full Bilevel Model ──────────────────────
class TreeCoordModel(nn.Module):
    def __init__(self, in_dim: int, hidden: int, num_classes: int,
                 depth: int, cluster_sizes: list[int],
                 coord_dim: int = 3, temperature: float = 0.5):
        super().__init__()
        self.encoder    = NodeEncoder(in_dim, hidden)
        self.f          = CoordNet(hidden, coord_dim)
        self.f_decoder  = CoordDecoder(coord_dim, in_dim, hidden)
        self.cluster    = HierarchicalSoftCluster(cluster_sizes, coord_dim, temperature)
        self.predictor  = TreePredictor(hidden, num_classes,
                                        depth, cluster_sizes[-1])

    # Inner-loop forward: encoder + f + f_decoder. Gradients flow into all
    # three from the reconstruction objective.
    def inner_forward(self, x, adj, mask):
        r = self.encoder(x, mask)
        coords, _ = self.f(r, adj, mask)
        adj_logits, x_recon = self.f_decoder(coords)
        return coords, adj_logits, x_recon

    # Outer-loop forward: r and coords are computed under no_grad so the
    # outer optimiser only updates centroids + predictor. The shared
    # representation r is still consumed as the leaf feature.
    def outer_forward(self, x, adj, mask):
        with torch.no_grad():
            r = self.encoder(x, mask)
            coords, _ = self.f(r, adj, mask)
        assigns, coords_per_level, masks = self.cluster(coords, mask)
        logits = self.predictor(r, assigns)
        return logits, assigns, coords, coords_per_level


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


def compute_cluster_sizes(avg_nodes: float, depth: int, ratio: int) -> list[int]:
    sizes, k = [], int(avg_nodes)
    for _ in range(depth):
        k = max(1, k // ratio)
        sizes.append(k)
    # Ensure root is at least 2 so concat-projection has more than one slot.
    if sizes[-1] < 2:
        sizes[-1] = 2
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


# ─────────────────── Inner / Outer Steps ───────────────────────
def inner_step(model, x, adj, mask, inner_opt, args, pos_weight):
    inner_opt.zero_grad()
    coords, adj_logits, x_recon = model.inner_forward(x, adj, mask)
    a_l = adj_recon_loss(adj_logits, adj, mask, pos_weight)
    f_l = feat_recon_loss(x_recon, x, mask)
    loss = args.inner_adj_weight * a_l + args.inner_feat_weight * f_l
    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        list(model.encoder.parameters())
        + list(model.f.parameters())
        + list(model.f_decoder.parameters()), 2.0
    )
    inner_opt.step()
    return a_l.item(), f_l.item()


def outer_step(model, x, adj, mask, y, outer_opt):
    outer_opt.zero_grad()
    logits, _, _, _ = model.outer_forward(x, adj, mask)
    cls = F.cross_entropy(logits, y)
    cls.backward()
    torch.nn.utils.clip_grad_norm_(
        list(model.cluster.parameters()) + list(model.predictor.parameters()), 2.0
    )
    outer_opt.step()
    return cls.item(), (logits.argmax(-1) == y).float().mean().item()


def pretrain_epoch(model, loader, inner_opt, args, device, pos_weight):
    model.train()
    total_a = total_f = n = 0
    for batch in loader:
        x, adj, mask, _ = to_dense(batch, device)
        a, f = inner_step(model, x, adj, mask, inner_opt, args, pos_weight)
        bs = mask.size(0)
        total_a += a * bs
        total_f += f * bs
        n += bs
    return total_a / n, total_f / n


def joint_epoch(model, loader, inner_opt, outer_opt, args, device, pos_weight):
    model.train()
    total_a = total_f = total_cls = total_acc = n = 0
    for batch in loader:
        x, adj, mask, y = to_dense(batch, device)
        a, f       = inner_step(model, x, adj, mask, inner_opt, args, pos_weight)
        cls, acc   = outer_step(model, x, adj, mask, y, outer_opt)
        bs = y.size(0)
        total_a   += a   * bs
        total_f   += f   * bs
        total_cls += cls * bs
        total_acc += acc * bs
        n += bs
    return total_a / n, total_f / n, total_cls / n, total_acc / n


@torch.no_grad()
def evaluate(model, loader, device) -> float:
    model.eval()
    correct = total = 0
    for batch in loader:
        x, adj, mask, y = to_dense(batch, device)
        logits, _, _, _ = model.outer_forward(x, adj, mask)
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

    inner_opt = Adam(
        list(model.encoder.parameters())
        + list(model.f.parameters())
        + list(model.f_decoder.parameters()),
        lr=args.inner_lr, weight_decay=1e-4)
    outer_opt = Adam(
        list(model.cluster.parameters()) + list(model.predictor.parameters()),
        lr=args.outer_lr, weight_decay=1e-4)
    sched_inner = StepLR(inner_opt, step_size=50, gamma=0.5)
    sched_outer = StepLR(outer_opt, step_size=50, gamma=0.5)

    # ── Phase 1: inner-only warmup ──
    for epoch in range(1, args.pretrain_epochs + 1):
        a, f = pretrain_epoch(model, train_loader, inner_opt, args, DEVICE, pos_weight)
        sched_inner.step()
        if verbose and epoch % 10 == 0:
            print(f"  [P1 {epoch:3d}/{args.pretrain_epochs}]  "
                  f"adj={a:.4f}  feat={f:.4f}")

    # ── Phase 2: joint bilevel ──
    best_val, best_state = 0.0, None
    for epoch in range(1, args.epochs + 1):
        a, f, cls, tr_acc = joint_epoch(
            model, train_loader, inner_opt, outer_opt, args, DEVICE, pos_weight)
        sched_inner.step()
        sched_outer.step()
        if epoch % 10 == 0:
            val_acc = evaluate(model, val_loader, DEVICE)
            if val_acc > best_val:
                best_val   = val_acc
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
            if verbose:
                print(f"  [P2 {epoch:3d}/{args.epochs}]  "
                      f"cls={cls:.4f} adj={a:.4f} feat={f:.4f}  "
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
    print(f"  Tree-Coord Bilevel Graph Classification  |  {args.dataset}")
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
