#!/usr/bin/env python3
"""
Embedded Tree — Hierarchical Graph Classification with Per-Level MP
===================================================================
Dataset : TUDataset (ENZYMES default; PROTEINS supported)

Differences vs. tree_coord_graph_clf
------------------------------------
  • Aggregating each cluster respects graph structure: at every level l we
    run a DenseGIN on (h_l, A_l, mask_l) BEFORE the S_l^T readout to level
    l+1. The level adjacency is propagated via A_{l+1} = S_l^T A_l S_l, so
    the message passing at every parent level is over the coarsened graph
    induced by the soft assignments.
  • The graph-structure (adjacency) reconstruction loss is removed. The
    inner objective for the coord net f is reduced to node-feature MSE
    only — no decoder of edges, no adjacency BCE.

Class-specific tree pressure (added)
-----------------------------------
  • outer_forward no longer detaches encoder/f. Cls gradients reach coord
    space (via the outer optimizer at a reduced LR) so coords become
    class-shaped and trees diverge across classes.
  • A tree-summary auxiliary head: per-graph cluster-mass histogram
    (concat across levels) is fed to a small MLP and supervised by an
    auxiliary CE. This forces the tree itself to be class-discriminative
    independently of the leaf MP path.
  • Per-graph centering of leaf coords removes the AE's translation gauge.
  • τ is annealed linearly from --tau_start to --tau_end so assignments
    sharpen over training.
  • Entropy regulariser on S_l (sharpening) and centroid-coverage
    regulariser on the level centroids (spread).
  • Cluster sizes obey a --root_floor so the root has enough cells for
    classes to occupy distinct centroid territory.

Visualizations (results/)
-------------------------
Each plot lives in its own file. Filenames are slugified from the original
header text; in-figure titles are removed. Per-sample / per-class plots
fan out into one file per item.

  Training curves (per metric):
    phase_1_inner_pretraining.png
    phase_2_ce_feat_losses.png
    phase_2_sharpening_coverage_regularisers.png
    tau_anneal_schedule.png
    phase_2_accuracy.png

  Per-sample (one file each):
    soft_assignment_s{l}_graph_{i}_y_{class}.png
    node_coordinates_graph_{i}_y_{class}.png   (t-SNE + edges, colour = node data)
    original_graph_{i}_y_{class}.png           (networkx layout, same colours)
    learned_tree_graph_{i}_y_{class}.png

  Whole-test-set:
    tsne_of_pooled_root_embeddings.png
    tree_summary_class_similarity.png

  Per-class:
    tree_signature_class_{c}.png

Architecture
------------
  Inner loop (its own optimiser) — NodeEncoder + Coordinate net f
    Encoder: per-node FFN x ↦ r ∈ R^H.
    f: 1-hop neighbour-only GIN on r → coords ∈ R^{coord_dim}.
    Inner objective: x_recon = MLP(coords); MSE(x_recon, x).

  Outer loop — Hierarchical soft clustering + tree predictor
    HierarchicalSoftCluster: K_l learnable centroids per level in coord
    space; S_l[i,k] = softmax(-‖c_i − μ_k‖² / τ); parent coords = soft
    weighted means of children coords.
    TreePredictor: at each level l, GIN(h_l, A_l, mask_l) → readout via
    S_l^T → coarsen A_l → next level. Root features (K_root × H) are
    concatenated and projected to logits.

Usage
-----
  python embedded_tree.py --dataset ENZYMES
  python embedded_tree.py --dataset ENZYMES --folds 1
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers 3d projection)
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
import networkx as nx
from sklearn.manifold import TSNE
from sklearn.model_selection import StratifiedKFold, train_test_split


# ─────────────────────────── CLI ───────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset',     default='ENZYMES',
                   choices=['PROTEINS', 'ENZYMES'])
    p.add_argument('--depth',       type=int,   default=3,
                   help='Tree depth (number of clustering levels)')
    p.add_argument('--hidden',      type=int,   default=64)
    p.add_argument('--coord_dim',   type=int,   default=0,
                   help='Dimensionality of f\'s coordinates. 0 = auto: '
                        'pick > log2(estimated chromatic number) from a '
                        'sample of graphs. Set explicitly to override.')
    p.add_argument('--temperature', type=float, default=0.5,
                   help='(Legacy) static τ; ignored when --tau_start/--tau_end '
                        'differ — annealing wins.')
    p.add_argument('--tau_start',   type=float, default=1.0,
                   help='Initial softmax temperature for soft assignment')
    p.add_argument('--tau_end',     type=float, default=0.1,
                   help='Final softmax temperature (linear anneal over epochs)')
    p.add_argument('--root_floor',  type=int,   default=4,
                   help='Minimum number of root clusters (propagated up)')
    p.add_argument('--tree_weight', type=float, default=0.1,
                   help='Weight on the tree-summary auxiliary CE')
    p.add_argument('--supcon_weight', type=float, default=0.05,
                   help='Weight on supervised-contrastive loss over tree '
                        'summaries. Pulls same-class summaries together, '
                        'pushes different-class apart. 0 disables.')
    p.add_argument('--supcon_temperature', type=float, default=0.1,
                   help='NT-Xent temperature for SupCon (lower = sharper).')
    p.add_argument('--center_weight', type=float, default=0.0,
                   help='Weight on center loss over tree summaries '
                        '(simpler alternative to SupCon). 0 disables.')
    p.add_argument('--label_smoothing', type=float, default=0.1,
                   help='Label smoothing for cls CE (and tree-aux CE).')
    p.add_argument('--dropout',     type=float, default=0.3,
                   help='Dropout on r and on level features in the predictor.')
    p.add_argument('--ent_weight',  type=float, default=0.05,
                   help='Weight on assignment-entropy minimisation (sharpening)')
    p.add_argument('--no_entropy',  action='store_true',
                   help='Disable the assignment-entropy regulariser '
                        '(equivalent to --ent_weight 0).')
    p.add_argument('--cov_weight',  type=float, default=0.01,
                   help='Weight on centroid-coverage regulariser '
                        '(maximises pairwise centroid distance)')
    p.add_argument('--enc_outer_lr_mult', type=float, default=0.1,
                   help='Encoder/f LR in outer optimizer = outer_lr * this')
    p.add_argument('--detach_for_outer', action='store_true',
                   help='(Ablation) Restore bilevel detach: cls gradients '
                        'do not reach encoder/f.')
    p.add_argument('--no_centering', action='store_true',
                   help='(Ablation) Skip per-graph centering of leaf coords.')
    p.add_argument('--epochs',      type=int,   default=300)
    p.add_argument('--pretrain_epochs', type=int, default=100,
                   help='Inner-only warmup before joint bilevel phase')
    p.add_argument('--batch_size',  type=int,   default=32)
    p.add_argument('--inner_lr',    type=float, default=1e-3,
                   help='LR for encoder + coord net + feat decoder')
    p.add_argument('--outer_lr',    type=float, default=1e-3,
                   help='LR for centroids + predictor')
    p.add_argument('--inner_feat_weight', type=float, default=1.0,
                   help='Weight on the inner feature-reconstruction loss')
    p.add_argument('--ratio',       type=int,   default=3,
                   help='Cluster-size reduction ratio per level')
    p.add_argument('--folds',       type=int,   default=10,
                   help='Stratified k-fold CV; use 1 for single 70/10/20 split')
    p.add_argument('--seed',        type=int,   default=42)
    p.add_argument('--data_root',   default='../data')
    p.add_argument('--no_viz',      action='store_true',
                   help='Skip post-training visualizations')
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
    """Per-node feed-forward encoder: x ↦ r. Dropout on r is the simplest
    regulariser available — it's applied to every downstream consumer of
    the representation (predictor leaves, coord net input, etc.)."""
    def __init__(self, in_dim: int, hidden: int, dropout: float = 0.0):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden),
        )
        self.ln = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x, mask=None):
        r = F.relu(self.ln(self.mlp(x)))
        r = self.drop(r)
        if mask is not None:
            r = r * mask.unsqueeze(-1).float()
        return r


# ─────────────────── Coordinate Net  f  ────────────────────────
class CoordNet(nn.Module):
    """f : (r, A) → coords. First layer is neighbour-only as required."""
    def __init__(self, hidden: int, coord_dim: int = 3):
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


# ───────── Inner-loop Feature Decoder (no adjacency) ──────────
class FeatureDecoder(nn.Module):
    """Reconstructs raw node features from coords. Adjacency reconstruction
    is intentionally removed — no graph-structure loss in this script."""
    def __init__(self, coord_dim: int, in_dim: int, hidden: int):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(coord_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, in_dim),
        )

    def forward(self, coords):
        return self.head(coords)


# ──────────────── Hierarchical Soft Clustering ────────────────
class HierarchicalSoftCluster(nn.Module):
    """K_l learnable centroids per level; S_l[i,k] = softmax(-‖c_i−μ_k‖²/τ);
    parent coords are the soft-weighted mean of children coords."""
    def __init__(self, cluster_sizes: list[int], coord_dim: int = 3,
                 temperature: float = 0.5, center_per_graph: bool = True):
        super().__init__()
        self.centers = nn.ParameterList([
            nn.Parameter(torch.randn(k, coord_dim) * 0.5)
            for k in cluster_sizes
        ])
        self.temperature      = temperature
        self.center_per_graph = center_per_graph

    def set_temperature(self, t: float):
        self.temperature = float(t)

    def _center_per_graph(self, coords, mask):
        """Subtract per-graph mean of valid coords. Removes the global
        translation gauge of the AE objective so the cluster routing depends
        on within-graph layout, not absolute position."""
        valid   = mask.unsqueeze(-1).float()
        n_valid = valid.sum(dim=1, keepdim=True).clamp(min=1)
        mean    = (coords * valid).sum(dim=1, keepdim=True) / n_valid
        return (coords - mean) * valid

    def forward(self, coords, mask):
        if self.center_per_graph:
            coords = self._center_per_graph(coords, mask)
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


# ────── Tree Predictor — per-level message passing + readout ──
class TreePredictor(nn.Module):
    """At each level l:
        1. h_l ← GIN_l(h_l, A_l, mask_l)               # MP within the level
        2. h_{l+1} = S_l^T h_l                         # readout to parents
        3. A_{l+1} = S_l^T A_l S_l                     # coarsened adjacency
       The root level (l = depth) gets a final GIN over the coarsest graph
       before the root features (K_root × H) are concatenated and projected
       to logits. depth+1 GINs total (one per level)."""
    def __init__(self, hidden: int, num_classes: int,
                 depth: int, root_size: int, dropout: float = 0.0):
        super().__init__()
        self.gins = nn.ModuleList([
            DenseGIN(hidden, hidden) for _ in range(depth + 1)
        ])
        self.drops = nn.ModuleList([
            nn.Dropout(dropout) if dropout > 0 else nn.Identity()
            for _ in range(depth + 1)
        ])
        self.proj = nn.Sequential(
            nn.Linear(root_size * hidden, hidden), nn.ReLU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(hidden, num_classes),
        )
        self.root_size = root_size
        self.hidden    = hidden

    def forward(self, r, adj, mask, assigns):
        h        = r
        cur_adj  = adj
        cur_mask = mask

        for l, s in enumerate(assigns):
            # 1. Message passing on the current level's graph
            h = self.gins[l](h, cur_adj, cur_mask)
            h = self.drops[l](h)                                    # dropout between GIN and readout
            # 2. Readout to next level
            h = torch.bmm(s.transpose(1, 2), h)                     # [B, K, H]
            # 3. Coarsen adjacency for the next level's GIN
            cur_adj = torch.bmm(s.transpose(1, 2),
                                torch.bmm(cur_adj, s))              # [B, K, K]
            B, K     = h.shape[:2]
            cur_mask = torch.ones(B, K, dtype=torch.bool, device=h.device)

        # Final message passing at the root level
        h = self.gins[-1](h, cur_adj, cur_mask)
        h = self.drops[-1](h)
        flat = h.reshape(h.size(0), self.root_size * self.hidden)
        return self.proj(flat)


# ──────────────────── Full Model ──────────────────────────────
class EmbeddedTreeModel(nn.Module):
    def __init__(self, in_dim: int, hidden: int, num_classes: int,
                 depth: int, cluster_sizes: list[int],
                 coord_dim: int = 3, temperature: float = 0.5,
                 center_per_graph: bool = True,
                 detach_for_outer: bool = False,
                 dropout: float = 0.0):
        super().__init__()
        self.encoder    = NodeEncoder(in_dim, hidden, dropout=dropout)
        self.f          = CoordNet(hidden, coord_dim)
        self.f_decoder  = FeatureDecoder(coord_dim, in_dim, hidden)
        self.cluster    = HierarchicalSoftCluster(
            cluster_sizes, coord_dim, temperature,
            center_per_graph=center_per_graph)
        self.predictor  = TreePredictor(hidden, num_classes,
                                        depth, cluster_sizes[-1],
                                        dropout=dropout)
        self.detach_for_outer = detach_for_outer
        # Tree-summary auxiliary classifier — forces the assignment tree
        # itself to be class-discriminative, independent of the leaf MP path.
        self.tree_summary_dim = sum(cluster_sizes)
        self.tree_head = nn.Sequential(
            nn.Linear(self.tree_summary_dim, hidden), nn.ReLU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(hidden, num_classes),
        )
        # Per-class prototypes for center loss; live in summary space.
        # Always present; used only when --center_weight > 0.
        self.class_prototypes = nn.Parameter(
            torch.randn(num_classes, self.tree_summary_dim) * 0.1)

    # Inner-loop forward: feat-only reconstruction.
    def inner_forward(self, x, adj, mask):
        r         = self.encoder(x, mask)
        coords, _ = self.f(r, adj, mask)
        x_recon   = self.f_decoder(coords)
        return coords, x_recon

    @staticmethod
    def _tree_summary(assigns):
        """Per-graph normalised cluster-mass histogram concatenated across
        levels: [B, sum(K_l)]. Padded nodes contribute zero (they were
        already masked inside the cluster module)."""
        parts = []
        for s in assigns:
            mass = s.sum(dim=1)                                      # [B, K]
            norm = mass.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            parts.append(mass / norm)
        return torch.cat(parts, dim=-1)                              # [B, sum_K]

    # Outer-loop forward: by default cls + tree gradients flow into encoder
    # and f via the outer optimizer (with reduced LR) so coords and the
    # tree become class-shaped. If detach_for_outer is True we restore the
    # original bilevel detach (ablation only).
    def outer_forward(self, x, adj, mask):
        if self.detach_for_outer:
            with torch.no_grad():
                r              = self.encoder(x, mask)
                coords, _      = self.f(r, adj, mask)
        else:
            r              = self.encoder(x, mask)
            coords, _      = self.f(r, adj, mask)
        assigns, coords_per_level, masks = self.cluster(coords, mask)
        logits         = self.predictor(r, adj, mask, assigns)
        tree_summary   = self._tree_summary(assigns)
        tree_logits    = self.tree_head(tree_summary)
        return logits, tree_logits, assigns, masks, coords, coords_per_level


# ─────────────────────── Loss Functions ────────────────────────
def feat_recon_loss(x_recon, x_true, mask):
    diff  = (x_recon - x_true).pow(2)
    m     = mask.unsqueeze(-1).float()
    denom = m.sum().clamp(min=1) * x_true.size(-1)
    return (diff * m).sum() / denom


def assignment_entropy(assigns, masks):
    """Mean per-node entropy of soft assignments. Minimising this sharpens
    `S_l` toward one-hot, making cluster routing crisp enough for trees to
    visibly diverge across classes."""
    total = assigns[0].new_zeros(())
    for s, m in zip(assigns, masks[:-1]):
        ent   = -(s * (s + 1e-8).log()).sum(-1)              # [B, N]
        m_f   = m.float()
        denom = m_f.sum().clamp(min=1)
        total = total + (ent * m_f).sum() / denom
    return total / max(len(assigns), 1)


def centroid_coverage_loss(cluster_module):
    """Encourage centroids at each level to spread out: minimise the negative
    mean off-diagonal pairwise squared distance. Without this, centroids can
    collapse together and every graph routes through a single cluster."""
    total = None
    for centers in cluster_module.centers:
        K = centers.size(0)
        if K < 2:
            continue
        diff  = centers.unsqueeze(0) - centers.unsqueeze(1)          # [K, K, D]
        dist2 = (diff.pow(2)).sum(-1)                                # [K, K]
        off   = ~torch.eye(K, dtype=torch.bool, device=centers.device)
        term  = -dist2[off].mean()
        total = term if total is None else total + term
    if total is None:
        return torch.zeros((), device=next(cluster_module.parameters()).device)
    return total / len(cluster_module.centers)


def supcon_loss(features, labels, temperature: float = 0.1):
    """Supervised Contrastive (Khosla et al. 2020). Operates on L2-
    normalised features. Pulls same-label features together, pushes
    different-label apart in cosine space. Anchors with no in-batch
    positive pair are skipped."""
    feats = F.normalize(features, dim=-1)
    B     = feats.size(0)
    sim   = (feats @ feats.t()) / max(temperature, 1e-6)
    sim   = sim - sim.max(dim=-1, keepdim=True).values.detach()

    label_eq  = labels.unsqueeze(0) == labels.unsqueeze(1)
    self_mask = torch.eye(B, dtype=torch.bool, device=feats.device)
    pos_mask  = label_eq & ~self_mask
    not_self  = (~self_mask).float()

    exp_sim   = torch.exp(sim) * not_self
    log_denom = torch.log(exp_sim.sum(dim=-1, keepdim=True).clamp(min=1e-12))
    log_prob  = sim - log_denom

    pos_count = pos_mask.float().sum(dim=-1)
    valid     = pos_count > 0
    if not valid.any():
        return feats.new_zeros(())
    mean_lp_pos = (log_prob * pos_mask.float()).sum(dim=-1) / pos_count.clamp(min=1)
    return -mean_lp_pos[valid].mean()


def center_loss_fn(features, labels, prototypes):
    """‖features − μ_y‖² averaged. Prototypes are an [C, D] parameter
    tensor optimised alongside the rest of the outer params."""
    return (features - prototypes[labels]).pow(2).sum(dim=-1).mean()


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


def estimate_chromatic_number(dataset, sample_size: int = 100,
                              seed: int = 42):
    """Greedy upper-bound on the chromatic number across a sample of graphs.
    Uses Welsh-Powell ordering (highest degree first). Returns
    (max, mean) over the sampled graphs.

    Greedy gives an upper bound — actual χ may be lower — but it's the
    cheap quantity we need: we want coord_dim large enough to embed at
    least the worst-case colouring. Computing exact χ is NP-hard."""
    import random
    rng = random.Random(seed)
    n_total = len(dataset)
    indices = rng.sample(range(n_total), min(sample_size, n_total))

    chis = []
    for idx in indices:
        data = dataset[idx]
        n = data.num_nodes
        if n == 0 or data.edge_index.numel() == 0:
            chis.append(1)
            continue
        adj = [[] for _ in range(n)]
        for u, v in data.edge_index.t().tolist():
            adj[u].append(v)
        order   = sorted(range(n), key=lambda i: -len(adj[i]))
        color   = [-1] * n
        max_col = 0
        for u in order:
            used = {color[v] for v in adj[u] if color[v] >= 0}
            c = 0
            while c in used:
                c += 1
            color[u] = c
            if c + 1 > max_col:
                max_col = c + 1
        chis.append(max_col)
    return (max(chis) if chis else 1,
            float(np.mean(chis)) if chis else 1.0)


def recommend_coord_dim(chi_max: int, slack: int = 2,
                        floor: int = 4) -> int:
    """coord_dim = ⌈log₂(χ)⌉ + slack, with a hard floor. The intuition: a
    χ-colourable graph admits a binary encoding of vertices into
    ⌈log₂ χ⌉ dims; coord_dim must be wider than that for the cluster
    routing to have headroom beyond a pure colouring."""
    bits = int(np.ceil(np.log2(max(chi_max, 2))))
    return max(floor, bits + slack)


def compute_cluster_sizes(avg_nodes: float, depth: int, ratio: int,
                          root_floor: int = 4) -> list[int]:
    """Geometric cluster sizes with a root floor; propagated upward so sizes
    remain non-increasing leaf → root. A higher floor gives classes more
    centroid territory to compete over."""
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


# ─────────────────── Inner / Outer Steps ───────────────────────
def inner_step(model, x, adj, mask, inner_opt, args):
    inner_opt.zero_grad()
    coords, x_recon = model.inner_forward(x, adj, mask)
    f_l = feat_recon_loss(x_recon, x, mask)
    loss = args.inner_feat_weight * f_l
    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        list(model.encoder.parameters())
        + list(model.f.parameters())
        + list(model.f_decoder.parameters()), 2.0
    )
    inner_opt.step()
    return f_l.item()


def outer_step(model, x, adj, mask, y, outer_opt, args):
    outer_opt.zero_grad()
    logits, tree_logits, assigns, masks, _, _ = model.outer_forward(x, adj, mask)

    ls_eps   = float(args.label_smoothing)
    cls      = F.cross_entropy(logits, y, label_smoothing=ls_eps)
    tree_cls = F.cross_entropy(tree_logits, y, label_smoothing=ls_eps)
    ent      = assignment_entropy(assigns, masks)
    cov      = centroid_coverage_loss(model.cluster)

    # Metric-learning losses on the raw tree summary.
    summary = model._tree_summary(assigns)
    sc = (supcon_loss(summary, y, args.supcon_temperature)
          if args.supcon_weight > 0 else summary.new_zeros(()))
    cn = (center_loss_fn(summary, y, model.class_prototypes)
          if args.center_weight > 0 else summary.new_zeros(()))

    loss = (cls
            + args.tree_weight    * tree_cls
            + args.ent_weight     * ent
            + args.cov_weight     * cov
            + args.supcon_weight  * sc
            + args.center_weight  * cn)

    loss.backward()
    # Clip across every parameter that received outer gradients.
    torch.nn.utils.clip_grad_norm_(
        list(model.cluster.parameters())
        + list(model.predictor.parameters())
        + list(model.tree_head.parameters())
        + [model.class_prototypes]
        + list(model.encoder.parameters())
        + list(model.f.parameters()), 2.0
    )
    outer_opt.step()
    acc = (logits.argmax(-1) == y).float().mean().item()
    return (cls.item(), tree_cls.item(), ent.item(), cov.item(),
            sc.item(), cn.item(), acc)


def pretrain_epoch(model, loader, inner_opt, args, device):
    model.train()
    total_f = n = 0
    for batch in loader:
        x, adj, mask, _ = to_dense(batch, device)
        f = inner_step(model, x, adj, mask, inner_opt, args)
        bs = mask.size(0)
        total_f += f * bs
        n += bs
    return total_f / n


def joint_epoch(model, loader, inner_opt, outer_opt, args, device):
    model.train()
    total_f = total_cls = total_tree = total_ent = total_cov = 0.0
    total_sc = total_cn = total_acc = 0.0
    n = 0
    for batch in loader:
        x, adj, mask, y = to_dense(batch, device)
        f                                  = inner_step(model, x, adj, mask, inner_opt, args)
        cls, tree, ent, cov, sc, cn, ac    = outer_step(model, x, adj, mask, y,
                                                        outer_opt, args)
        bs = y.size(0)
        total_f    += f    * bs
        total_cls  += cls  * bs
        total_tree += tree * bs
        total_ent  += ent  * bs
        total_cov  += cov  * bs
        total_sc   += sc   * bs
        total_cn   += cn   * bs
        total_acc  += ac   * bs
        n += bs
    return (total_f / n, total_cls / n, total_tree / n,
            total_ent / n, total_cov / n,
            total_sc / n, total_cn / n, total_acc / n)


@torch.no_grad()
def evaluate(model, loader, device) -> float:
    model.eval()
    correct = total = 0
    for batch in loader:
        x, adj, mask, y = to_dense(batch, device)
        logits, _, _, _, _, _ = model.outer_forward(x, adj, mask)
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

    model = EmbeddedTreeModel(
        in_dim           = ds.num_node_features,
        hidden           = args.hidden,
        num_classes      = ds.num_classes,
        depth            = args.depth,
        cluster_sizes    = cluster_sizes,
        coord_dim        = args.coord_dim,
        temperature      = args.temperature,
        center_per_graph = not args.no_centering,
        detach_for_outer = args.detach_for_outer,
        dropout          = args.dropout,
    ).to(DEVICE)

    if verbose:
        print(f"\n--- Fold {fold_idx}/{n_folds} ---")
        print(f"  train/val/test = {len(train_ds)}/{len(val_ds)}/{len(test_ds)}")

    inner_opt = Adam(
        list(model.encoder.parameters())
        + list(model.f.parameters())
        + list(model.f_decoder.parameters()),
        lr=args.inner_lr, weight_decay=1e-4)

    # Outer optimizer now also touches encoder + f at a reduced LR so cls
    # gradients can shape coords toward class-discriminative regions. The
    # inner objective still owns the primary update on those params.
    outer_enc_lr = args.outer_lr * args.enc_outer_lr_mult
    outer_opt = Adam([
        {'params': list(model.cluster.parameters())
                   + list(model.predictor.parameters())
                   + list(model.tree_head.parameters())
                   + [model.class_prototypes],
         'lr': args.outer_lr},
        {'params': list(model.encoder.parameters())
                   + list(model.f.parameters()),
         'lr': outer_enc_lr},
    ], weight_decay=1e-4)
    sched_inner = StepLR(inner_opt, step_size=50, gamma=0.5)
    sched_outer = StepLR(outer_opt, step_size=50, gamma=0.5)

    history = {
        "pretrain_epoch": [], "pretrain_feat": [],
        "joint_epoch":    [], "joint_feat": [], "joint_cls": [],
        "joint_tree": [], "joint_ent": [], "joint_cov": [],
        "joint_supcon": [], "joint_center": [], "joint_tau": [],
        "joint_train_acc": [], "joint_val_acc": [],
    }

    # ── Phase 1: inner-only warmup (feature reconstruction) ──
    model.cluster.set_temperature(args.tau_start)
    for epoch in range(1, args.pretrain_epochs + 1):
        f = pretrain_epoch(model, train_loader, inner_opt, args, DEVICE)
        sched_inner.step()
        if epoch % 10 == 0:
            history["pretrain_epoch"].append(epoch)
            history["pretrain_feat"].append(f)
            if verbose:
                print(f"  [P1 {epoch:3d}/{args.pretrain_epochs}]  feat={f:.4f}")

    # ── Phase 2: joint bilevel + τ anneal + tree pressure ──
    best_val, best_state = 0.0, None
    for epoch in range(1, args.epochs + 1):
        progress = (epoch - 1) / max(args.epochs - 1, 1)
        tau = args.tau_start * (1.0 - progress) + args.tau_end * progress
        model.cluster.set_temperature(tau)

        f, cls, tree, ent, cov, sc, cn, tr_acc = joint_epoch(
            model, train_loader, inner_opt, outer_opt, args, DEVICE)
        sched_inner.step()
        sched_outer.step()
        if epoch % 10 == 0:
            val_acc = evaluate(model, val_loader, DEVICE)
            history["joint_epoch"].append(epoch)
            history["joint_feat"].append(f)
            history["joint_cls"].append(cls)
            history["joint_tree"].append(tree)
            history["joint_ent"].append(ent)
            history["joint_cov"].append(cov)
            history["joint_supcon"].append(sc)
            history["joint_center"].append(cn)
            history["joint_tau"].append(tau)
            history["joint_train_acc"].append(tr_acc)
            history["joint_val_acc"].append(val_acc)
            if val_acc > best_val:
                best_val   = val_acc
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
            if verbose:
                print(f"  [P2 {epoch:3d}/{args.epochs}]  "
                      f"cls={cls:.4f} tree={tree:.4f} ent={ent:.3f} "
                      f"cov={cov:.3f} sc={sc:.3f} cn={cn:.3f} "
                      f"feat={f:.4f} τ={tau:.3f}  "
                      f"train={tr_acc:.3f} val={val_acc:.3f}")

    if best_state is not None:
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})

    test_acc = evaluate(model, test_loader, DEVICE)
    print(f"  Fold {fold_idx}/{n_folds}  best_val={best_val:.4f}  test={test_acc:.4f}")
    return best_val, test_acc, model, test_ds, history


# ─────────────────────── Visualization ─────────────────────────
OUT = Path("results")

_P = {
    "blue":  "#1B3B6F",
    "red":   "#B0433F",
    "gold":  "#C9A46C",
    "plum":  "#2F1B2E",
    "fill":  "#D8C4D6",
    "light": "#E6E6E6",
    "mid":   "#66606B",
}
_PALETTE_CYCLE = [_P["blue"], _P["red"], _P["gold"], _P["plum"],
                  "#5C8A8A", "#8A5C72"]
CMAP_SEQ = LinearSegmentedColormap.from_list("pal_seq", [_P["light"], _P["plum"]])

_RC = {
    "figure.facecolor": "white",
    "axes.facecolor":   "white",
    "axes.edgecolor":   _P["mid"],
    "axes.labelcolor":  _P["plum"],
    "xtick.color":      _P["mid"],
    "ytick.color":      _P["mid"],
    "text.color":       _P["plum"],
    "font.family":      "sans-serif",
    "axes.titlesize":   11,
    "axes.labelsize":   9,
    "xtick.labelsize":  8,
    "ytick.labelsize":  8,
}


def _c(i: int) -> str:
    return _PALETTE_CYCLE[i % len(_PALETTE_CYCLE)]


def _slug(s: str) -> str:
    """Slugify a header into a filesystem-safe filename stem."""
    repl = {"τ": "tau", "—": "-", "‖": "", "·": "", "²": "2"}
    for k, v in repl.items():
        s = s.replace(k, v)
    out, prev_us = [], False
    for ch in s.lower():
        if ch.isalnum():
            out.append(ch)
            prev_us = False
        elif ch in " -_/|":
            if out and not prev_us:
                out.append("_"); prev_us = True
    while out and out[-1] == "_":
        out.pop()
    return "".join(out) or "plot"


def _save(fig, name: str):
    fig.savefig(OUT / f"{_slug(name)}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {_slug(name)}.png")


@torch.no_grad()
def _extract_samples(model, data_list, device):
    """Per-graph tensors needed for visualization. Coords are extracted post
    per-graph centering so the scatter plot matches what the cluster sees."""
    model.eval()
    out = []
    for data in data_list:
        loader = DataLoader([data], batch_size=1)
        batch  = next(iter(loader))
        x, adj, mask, y = to_dense(batch, device)
        r = model.encoder(x, mask)
        coords_raw, _ = model.f(r, adj, mask)
        coords        = model.cluster._center_per_graph(coords_raw, mask)
        assigns, _, _ = model.cluster(coords_raw, mask)
        N = int(mask[0].sum().item())
        out.append({
            "n_nodes":   N,
            "y":         int(y[0].item()),
            "coords":    coords[0, :N].cpu().numpy(),
            "node_data": x[0, :N].cpu().numpy(),
            "adj":       adj[0, :N, :N].cpu().numpy(),
            "assigns":   [s[0, :s.shape[1] if l > 0 else N].cpu().numpy()
                          for l, s in enumerate(assigns)],
            "assigns_full": [s[0].cpu().numpy() for s in assigns],
        })
    return out


def _node_rgb(node_data):
    """Map node data to per-node RGB. ENZYMES has the 3-class secondary-
    structure one-hot in the last 3 dims of x, so taking the last 3 dims
    and clipping to [0,1] gives 3 pure colours (red/green/blue) for the
    one-hot case, and a smooth gradient for continuous data."""
    if node_data is None or node_data.size == 0:
        return None
    if node_data.shape[1] >= 3:
        rgb = node_data[:, -3:].astype(float)
    else:
        rgb = np.zeros((node_data.shape[0], 3), dtype=float)
        rgb[:, :node_data.shape[1]] = node_data
    # Per-channel min-max normalisation so non-one-hot inputs are visible.
    for c in range(3):
        lo, hi = rgb[:, c].min(), rgb[:, c].max()
        if hi > lo:
            rgb[:, c] = (rgb[:, c] - lo) / (hi - lo)
        else:
            rgb[:, c] = 0.0
    return np.clip(rgb, 0, 1)


@torch.no_grad()
def _extract_class_summaries(model, loader, device):
    """Collect per-graph tree-summary vectors and labels across the whole
    test set. Returns (summaries [G, sum_K], labels [G])."""
    model.eval()
    sums, ys = [], []
    for batch in loader:
        x, adj, mask, y = to_dense(batch, device)
        r = model.encoder(x, mask)
        coords, _ = model.f(r, adj, mask)
        assigns, _, _ = model.cluster(coords, mask)
        sums.append(model._tree_summary(assigns).cpu())
        ys.append(y.cpu())
    return torch.cat(sums).numpy(), torch.cat(ys).numpy()


@torch.no_grad()
def _extract_root_embeddings(model, loader, device):
    """Mean-pool root features after the predictor's per-level GINs."""
    model.eval()
    embeds, labels = [], []
    for batch in loader:
        x, adj, mask, y = to_dense(batch, device)
        r = model.encoder(x, mask)
        coords, _ = model.f(r, adj, mask)
        assigns, _, _ = model.cluster(coords, mask)
        h        = r
        cur_adj  = adj
        cur_mask = mask
        for l, s in enumerate(assigns):
            h = model.predictor.gins[l](h, cur_adj, cur_mask)
            h = torch.bmm(s.transpose(1, 2), h)
            cur_adj = torch.bmm(s.transpose(1, 2), torch.bmm(cur_adj, s))
            B, K = h.shape[:2]
            cur_mask = torch.ones(B, K, dtype=torch.bool, device=h.device)
        h = model.predictor.gins[-1](h, cur_adj, cur_mask)
        embeds.append(h.mean(dim=1).cpu())
        labels.append(y.cpu())
    return torch.cat(embeds).numpy(), torch.cat(labels).numpy()


def _line_plot(name, x_series, ys, xlabel, ylabel, ylim=None):
    """Single-axes line plot saved to its own file. `ys` is a list of
    (label, color, values) tuples."""
    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for label, color, vals in ys:
            ax.plot(x_series, vals, color=color, lw=2, label=label)
        ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.legend(frameon=False, fontsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        _save(fig, name)


def plot_training_curves(history):
    _line_plot("Phase 1 Inner pretraining",
               history["pretrain_epoch"],
               [("feat MSE", _c(0), history["pretrain_feat"])],
               xlabel="Epoch", ylabel="Loss")

    _line_plot("Phase 2 CE feat losses",
               history["joint_epoch"],
               [("cls CE",        _c(1), history["joint_cls"]),
                ("tree CE aux",   _c(2), history["joint_tree"]),
                ("feat MSE",      _c(0), history["joint_feat"])],
               xlabel="Epoch", ylabel="Loss")

    _line_plot("Phase 2 Sharpening coverage regularisers",
               history["joint_epoch"],
               [("assignment entropy",    _c(3), history["joint_ent"]),
                ("centroid coverage neg", _c(4), history["joint_cov"])],
               xlabel="Epoch", ylabel="Value")

    if history.get("joint_supcon") or history.get("joint_center"):
        series = []
        if history.get("joint_supcon"):
            series.append(("supcon", _c(2), history["joint_supcon"]))
        if history.get("joint_center"):
            series.append(("center loss", _c(5), history["joint_center"]))
        _line_plot("Phase 2 Metric losses on summary",
                   history["joint_epoch"], series,
                   xlabel="Epoch", ylabel="Loss")

    _line_plot("Tau anneal schedule",
               history["joint_epoch"],
               [("tau", _c(5), history["joint_tau"])],
               xlabel="Epoch", ylabel="tau")

    _line_plot("Phase 2 Accuracy",
               history["joint_epoch"],
               [("train", _c(0), history["joint_train_acc"]),
                ("val",   _c(1), history["joint_val_acc"])],
               xlabel="Epoch", ylabel="Accuracy", ylim=(0, 1))


def plot_assignment_heatmaps(samples):
    for i, sample in enumerate(samples):
        for l, S in enumerate(sample["assigns_full"]):
            with plt.rc_context(_RC):
                fig, ax = plt.subplots(figsize=(5, 4.5))
                im = ax.imshow(S, cmap=CMAP_SEQ, aspect="auto",
                               vmin=0, vmax=max(S.max(), 1e-6),
                               interpolation="nearest")
                ax.set_xlabel(f"cluster  (K={S.shape[1]})")
                ax.set_ylabel(f"node  (N={S.shape[0]})")
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                fig.tight_layout()
                _save(fig, f"Soft assignment S{l} graph {i} y {sample['y']}")


def _edges_from_adj(adj, n_nodes):
    """Upper-triangular edge list from a dense adjacency matrix."""
    A = np.asarray(adj)[:n_nodes, :n_nodes]
    return np.argwhere(np.triu(A > 0, k=1))


def _draw_edges_2d(ax, points, edges, alpha=0.30, lw=0.6):
    for i, j in edges:
        ax.plot([points[i, 0], points[j, 0]],
                [points[i, 1], points[j, 1]],
                color=_P["mid"], alpha=alpha, linewidth=lw, zorder=1)


def _draw_edges_3d(ax, points, edges, alpha=0.30, lw=0.6):
    for i, j in edges:
        ax.plot([points[i, 0], points[j, 0]],
                [points[i, 1], points[j, 1]],
                [points[i, 2], points[j, 2]],
                color=_P["mid"], alpha=alpha, linewidth=lw, zorder=1)


def plot_coordinate_scatter(samples, coord_dim):
    """One file per sample. Colour comes from node data (last 3 dims of x
    treated as RGB, so on ENZYMES the secondary-structure one-hot maps to
    red/green/blue). Edges from the original adjacency are overlaid on the
    embedded points, so structure is visible alongside layout.
        coord_dim == 3 → 3-D scatter of raw coords.
        coord_dim  > 3 → 2-D t-SNE projection of coords.
    The PCA fallback only kicks in if there are too few points for t-SNE."""
    is_3d = (coord_dim == 3)
    for i, samp in enumerate(samples):
        C    = samp["coords"]
        N    = C.shape[0]
        rgb  = _node_rgb(samp.get("node_data"))
        edges = _edges_from_adj(samp["adj"], N) if "adj" in samp else np.empty((0, 2), int)
        scatter_kwargs = dict(s=45, edgecolors=_P["plum"], linewidths=0.4)

        with plt.rc_context(_RC):
            fig = plt.figure(figsize=(5.5, 5))
            if is_3d:
                ax = fig.add_subplot(111, projection="3d")
                _draw_edges_3d(ax, C, edges)
                color_kw = dict(c=rgb) if rgb is not None else dict(color=_c(0))
                ax.scatter(C[:, 0], C[:, 1], C[:, 2],
                           depthshade=False, zorder=3,
                           **color_kw, **scatter_kwargs)
                ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
            else:
                if N >= 5:
                    perp = float(min(30, max(2, N // 4)))
                    P = TSNE(n_components=2, perplexity=perp,
                             random_state=42,
                             init="pca").fit_transform(C)
                    proj_label = "t-SNE"
                else:
                    Cz = C - C.mean(0, keepdims=True)
                    _, _, Vt = np.linalg.svd(Cz, full_matrices=False)
                    P = Cz @ Vt[:2].T
                    proj_label = "PCA"
                ax = fig.add_subplot(111)
                _draw_edges_2d(ax, P, edges)
                color_kw = dict(c=rgb) if rgb is not None else dict(color=_c(0))
                ax.scatter(P[:, 0], P[:, 1], zorder=3,
                           **color_kw, **scatter_kwargs)
                ax.set_xlabel(f"{proj_label} 1")
                ax.set_ylabel(f"{proj_label} 2")
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
            fig.tight_layout()
            _save(fig, f"Node coordinates graph {i} y {samp['y']}")


def plot_original_graph(samples):
    """One file per sample: the original graph drawn with networkx. Node
    colours match the t-SNE plot so structural and embedding views can be
    compared side by side."""
    for i, samp in enumerate(samples):
        N    = samp["n_nodes"]
        rgb  = _node_rgb(samp.get("node_data"))
        edges = _edges_from_adj(samp["adj"], N)

        G = nx.Graph()
        G.add_nodes_from(range(N))
        G.add_edges_from(((int(u), int(v)) for u, v in edges))

        # Spring layout with fixed seed so re-runs give stable plots.
        pos = nx.spring_layout(G, seed=42, iterations=80)

        node_colors = rgb if rgb is not None else _c(0)
        with plt.rc_context(_RC):
            fig, ax = plt.subplots(figsize=(5.5, 5))
            nx.draw_networkx_edges(G, pos, ax=ax,
                                   edge_color=_P["mid"], alpha=0.5,
                                   width=1.0)
            nx.draw_networkx_nodes(G, pos, ax=ax,
                                   node_color=node_colors,
                                   node_size=220,
                                   edgecolors=_P["plum"], linewidths=0.6)
            ax.set_axis_off()
            fig.tight_layout()
            _save(fig, f"Original graph {i} y {samp['y']}")


def plot_tsne(embeds, labels, num_classes):
    perplexity = min(30, max(5, len(embeds) // 4))
    Z = TSNE(n_components=2, random_state=42,
             perplexity=perplexity).fit_transform(embeds)
    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(7, 6))
        for cls in range(num_classes):
            idx = labels == cls
            ax.scatter(Z[idx, 0], Z[idx, 1],
                       color=_c(cls), s=30, alpha=0.75, edgecolors="none",
                       label=f"class {cls}")
        ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")
        ax.legend(frameon=False, ncol=min(4, num_classes),
                  fontsize=8, loc="best")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        _save(fig, "tSNE of pooled root embeddings")


def _draw_tree(ax, assigns, n_leaves):
    depth       = len(assigns)
    n_per_level = [n_leaves] + [S.shape[1] for S in assigns]
    pos = {}
    for lvl, n in enumerate(n_per_level):
        y = lvl / max(depth, 1)
        for i in range(n):
            pos[(lvl, i)] = ((i + 0.5) / n, y)

    for lvl, S in enumerate(assigns):
        S_use = S[:n_leaves] if lvl == 0 else S
        for i in range(S_use.shape[0]):
            for j in range(S_use.shape[1]):
                w = float(S_use[i, j])
                if w < 0.10:
                    continue
                (x0, y0), (x1, y1) = pos[(lvl, i)], pos[(lvl + 1, j)]
                ax.plot([x0, x1], [y0, y1],
                        color=_c(j), alpha=w * 0.35, linewidth=0.6, zorder=1)

    for lvl, S in enumerate(assigns):
        S_use = S[:n_leaves] if lvl == 0 else S
        for i in range(S_use.shape[0]):
            j = int(np.argmax(S_use[i]))
            w = float(S_use[i, j])
            (x0, y0), (x1, y1) = pos[(lvl, i)], pos[(lvl + 1, j)]
            ax.plot([x0, x1], [y0, y1],
                    color=_c(j), alpha=0.80,
                    linewidth=max(0.6, w * 3.0), zorder=3)

    for (lvl, i), (x, y) in pos.items():
        sz = 70 if lvl == 0 else 180
        ax.scatter(x, y, s=sz, color=_c(lvl),
                   edgecolors=_P["plum"], linewidths=0.7, zorder=5)

    for lvl, n in enumerate(n_per_level):
        lbl = "root" if lvl == depth else f"L{lvl}"
        ax.text(-0.02, pos[(lvl, 0)][1], f"{lbl} (N={n})",
                va="center", ha="right", fontsize=7,
                color=_P["mid"], clip_on=False)

    ax.set_xlim(0, 1); ax.set_ylim(-0.10, 1.10)
    ax.axis("off")


def plot_per_class_signatures(summaries, labels, num_classes, cluster_sizes):
    """One file per class: bar chart of the mean cluster-mass histogram.
    Vertical dashed lines mark level boundaries."""
    boundaries = np.cumsum([0] + list(cluster_sizes))
    x          = np.arange(boundaries[-1])
    for cls in range(num_classes):
        sel = labels == cls
        if sel.sum() == 0:
            continue
        mean = summaries[sel].mean(axis=0)
        with plt.rc_context(_RC):
            fig, ax = plt.subplots(figsize=(7, 3.5))
            for l in range(len(cluster_sizes)):
                lo, hi = boundaries[l], boundaries[l + 1]
                ax.bar(x[lo:hi], mean[lo:hi], color=_c(l),
                       edgecolor=_P["plum"], linewidth=0.3,
                       label=f"L{l}" if l < len(cluster_sizes) else "root")
            for b in boundaries[1:-1]:
                ax.axvline(b - 0.5, color=_P["mid"], lw=0.5,
                           ls="--", alpha=0.5)
            ax.set_xlabel("cluster index (concat across levels)")
            ax.set_ylabel("mean mass")
            ax.set_xticks([])
            ax.legend(frameon=False, fontsize=8)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            fig.tight_layout()
            _save(fig, f"Tree signature class {cls}")


def plot_class_similarity(summaries, labels, num_classes):
    """C×C heatmap of mean cosine similarity of tree summaries grouped by
    class. Diagonal brighter than off-diagonal => class-specific trees.
    intra/inter/gap are printed to stdout (no in-figure title)."""
    norm  = np.linalg.norm(summaries, axis=1, keepdims=True).clip(min=1e-8)
    Z     = summaries / norm
    M     = np.full((num_classes, num_classes), np.nan)
    for i in range(num_classes):
        si = Z[labels == i]
        if len(si) == 0:
            continue
        for j in range(num_classes):
            sj = Z[labels == j]
            if len(sj) == 0:
                continue
            M[i, j] = float((si @ sj.T).mean())

    intra    = np.nanmean(np.diag(M))
    off_mask = ~np.eye(num_classes, dtype=bool)
    inter    = np.nanmean(M[off_mask])
    print(f"  Tree-summary class similarity: "
          f"intra={intra:.3f}  inter={inter:.3f}  gap={intra - inter:+.3f}")

    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        im = ax.imshow(M, cmap=CMAP_SEQ,
                       vmin=np.nanmin(M), vmax=np.nanmax(M))
        ax.set_xticks(range(num_classes))
        ax.set_yticks(range(num_classes))
        ax.set_xlabel("class"); ax.set_ylabel("class")
        for i in range(num_classes):
            for j in range(num_classes):
                if not np.isnan(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.2f}",
                            ha="center", va="center",
                            color="white" if M[i, j] > 0.6 else _P["plum"],
                            fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        _save(fig, "Tree summary class similarity")


def plot_tree_structure(samples):
    for i, samp in enumerate(samples):
        with plt.rc_context(_RC):
            fig, ax = plt.subplots(figsize=(6, 6))
            _draw_tree(ax, samp["assigns_full"], samp["n_nodes"])
            fig.tight_layout()
            _save(fig, f"Learned tree graph {i} y {samp['y']}")


def render_all(model, history, test_ds, num_classes, coord_dim, batch_size,
               cluster_sizes):
    OUT.mkdir(exist_ok=True)
    print("\nGenerating visualizations ...")

    with open(OUT / "training_history.json", "w") as fh:
        json.dump(history, fh, indent=2)

    # Pick one representative graph per class for the per-class tree plot.
    by_class = {}
    for i in range(len(test_ds)):
        c = int(test_ds[i].y.item())
        by_class.setdefault(c, []).append(i)
    rep_indices = [by_class[c][0] for c in sorted(by_class)
                   if c < int(num_classes) and by_class.get(c)]
    rep_indices = rep_indices[:int(num_classes)]
    vis_data    = [test_ds[i] for i in rep_indices]
    samples     = _extract_samples(model, vis_data, DEVICE)

    plot_training_curves(history)
    plot_assignment_heatmaps(samples)
    plot_coordinate_scatter(samples, coord_dim)
    plot_original_graph(samples)

    test_loader   = DataLoader(test_ds, batch_size=batch_size)
    embeds, labels = _extract_root_embeddings(model, test_loader, DEVICE)
    plot_tsne(embeds, labels, int(num_classes))

    plot_tree_structure(samples)

    summaries, sum_labels = _extract_class_summaries(
        model, test_loader, DEVICE)
    plot_per_class_signatures(summaries, sum_labels,
                              int(num_classes), cluster_sizes)
    plot_class_similarity(summaries, sum_labels, int(num_classes))

    print(f"All outputs saved to {OUT.resolve()}/")


# ──────────────────────── Entry Point ──────────────────────────
def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(f"\n{'='*60}")
    print(f"  Embedded-Tree Graph Classification  |  {args.dataset}")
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

    # Auto-select coord_dim from a sample-based chromatic estimate.
    chi_max, chi_mean = estimate_chromatic_number(ds)
    if args.coord_dim <= 0:
        args.coord_dim = recommend_coord_dim(chi_max)
        coord_src = (f"auto: ⌈log₂(χ_max={chi_max})⌉ + slack")
    else:
        coord_src = "user-set"
    print(f"  Chromatic χ  : sample max = {chi_max}, mean = {chi_mean:.2f}")
    print(f"  Coord dim    : {args.coord_dim}  ({coord_src})")

    # Optional: zero out entropy weight via dedicated flag.
    if args.no_entropy:
        args.ent_weight = 0.0
    print(f"  τ schedule   : {args.tau_start} → {args.tau_end}  (linear over epochs)")
    print(f"  Tree weight  : {args.tree_weight}  (aux CE on tree summary)")
    print(f"  SupCon weight: {args.supcon_weight}  (τ={args.supcon_temperature})")
    print(f"  Center weight: {args.center_weight}  (per-class summary prototype)")
    print(f"  Label smooth : {args.label_smoothing}")
    print(f"  Dropout      : {args.dropout}")
    print(f"  Ent weight   : {args.ent_weight}   (sharpen S_l)")
    print(f"  Cov weight   : {args.cov_weight}   (centroid spread)")
    print(f"  CV folds     : {args.folds}")
    print(f"  Device       : {DEVICE}")

    labels = np.array([int(d.y.item()) for d in ds])
    val_accs, test_accs = [], []
    last_model = last_test_ds = last_history = None
    verbose = (args.folds == 1)

    for fold_idx, (tr, va, te) in enumerate(
        make_fold_splits(labels, args.folds, args.seed), start=1
    ):
        torch.manual_seed(args.seed + fold_idx)
        best_val, test_acc, model, test_ds, history = run_fold(
            fold_idx, args.folds, ds, tr, va, te,
            args, cluster_sizes, verbose=verbose)
        val_accs.append(best_val)
        test_accs.append(test_acc)
        last_model, last_test_ds, last_history = model, test_ds, history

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

    if not args.no_viz and last_model is not None:
        if args.folds > 1:
            print(f"\n[viz] Plots are from fold {args.folds} of {args.folds}.")
        render_all(
            last_model, last_history, last_test_ds,
            num_classes   = ds.num_classes,
            coord_dim     = args.coord_dim,
            batch_size    = args.batch_size,
            cluster_sizes = cluster_sizes,
        )


if __name__ == '__main__':
    main()
