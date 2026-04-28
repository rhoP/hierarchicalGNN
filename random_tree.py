#!/usr/bin/env python3
"""
Random Tree — embedded_tree baseline with non-learned coordinates
=================================================================
Same architecture and losses as embedded_tree.py, except the coordinate
net f is removed. Each forward pass samples i.i.d. Gaussian coordinates
per node; nothing about the coords is optimised. The cluster centroids
and predictor still train normally.

This script answers a single question: how much of embedded_tree's
performance comes from learning coordinates vs. from the rest of the
machinery? If accuracy stays flat, the cluster routing and tree head
are doing most of the work even without a coordinate signal. If
accuracy drops sharply, the learned coords carry real information.

Usage
-----
  python random_tree.py --dataset ENZYMES --folds 1
  python random_tree.py --dataset ENZYMES --coord_dim 8

Differences vs. embedded_tree.py
--------------------------------
  • CoordNet f and the FeatureDecoder are gone.
  • The inner-loop reconstruction objective is gone (no f to train).
  • Single optimiser, single training loop. No --pretrain_epochs phase.
  • --no_centering, --detach_for_outer, --inner_lr, --inner_feat_weight,
    --pretrain_epochs, --enc_outer_lr_mult are removed (no inner loop).
  • Coord visualisation still runs but shows random scatter.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR
from torch_geometric.loader import DataLoader

# Reuse building blocks, losses, utilities, and styled plot functions
# directly. Anything that touches model.f is rebuilt below.
from embedded_tree import (
    NodeEncoder, HierarchicalSoftCluster, TreePredictor,
    assignment_entropy, centroid_coverage_loss,
    supcon_loss, center_loss_fn,
    estimate_chromatic_number, recommend_coord_dim,
    compute_cluster_sizes, to_dense, load_dataset,
    make_fold_splits,
    # visualisation helpers
    plot_training_curves, plot_assignment_heatmaps, plot_coordinate_scatter,
    plot_tsne, plot_class_similarity, plot_per_class_signatures,
    plot_tree_structure, plot_original_graph,
    _node_rgb,                                   # noqa: F401
    OUT, DEVICE,
)


# ─────────────────────────── CLI ───────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset',     default='ENZYMES',
                   choices=['PROTEINS', 'ENZYMES'])
    p.add_argument('--depth',       type=int,   default=3)
    p.add_argument('--hidden',      type=int,   default=64)
    p.add_argument('--coord_dim',   type=int,   default=0,
                   help='Random coord dimensionality. 0 = auto from chromatic '
                        'estimate (matches embedded_tree).')
    p.add_argument('--coord_scale', type=float, default=1.0,
                   help='Std-dev of the i.i.d. Gaussian coord noise.')
    p.add_argument('--temperature', type=float, default=0.5,
                   help='(Legacy) static τ if --tau_start == --tau_end.')
    p.add_argument('--tau_start',   type=float, default=1.0)
    p.add_argument('--tau_end',     type=float, default=0.1)
    p.add_argument('--root_floor',  type=int,   default=4)
    p.add_argument('--ratio',       type=int,   default=3)

    # Loss weights — same defaults and meanings as embedded_tree.
    p.add_argument('--tree_weight', type=float, default=0.1)
    p.add_argument('--supcon_weight', type=float, default=0.05)
    p.add_argument('--supcon_temperature', type=float, default=0.1)
    p.add_argument('--center_weight', type=float, default=0.0)
    p.add_argument('--label_smoothing', type=float, default=0.1)
    p.add_argument('--dropout',     type=float, default=0.3)
    p.add_argument('--ent_weight',  type=float, default=0.05)
    p.add_argument('--no_entropy',  action='store_true')
    p.add_argument('--cov_weight',  type=float, default=0.00)
    p.add_argument('--no_centering', action='store_true',
                   help='Skip per-graph centering of the random coords.')

    p.add_argument('--epochs',      type=int,   default=300)
    p.add_argument('--batch_size',  type=int,   default=32)
    p.add_argument('--lr',          type=float, default=1e-3)
    p.add_argument('--folds',       type=int,   default=10)
    p.add_argument('--seed',        type=int,   default=42)
    p.add_argument('--data_root',   default='../data')
    p.add_argument('--no_viz',      action='store_true')
    return p.parse_args()


# ──────────────────── Random-Coord Model ──────────────────────
class RandomCoordModel(nn.Module):
    """No CoordNet. Coordinates are i.i.d. N(0, coord_scale²) per forward.
    Everything else (encoder, cluster centroids, predictor, tree head,
    class prototypes) is identical to EmbeddedTreeModel."""

    def __init__(self, in_dim: int, hidden: int, num_classes: int,
                 depth: int, cluster_sizes: list[int],
                 coord_dim: int = 5, temperature: float = 0.5,
                 center_per_graph: bool = True,
                 dropout: float = 0.0,
                 coord_scale: float = 1.0):
        super().__init__()
        self.encoder    = NodeEncoder(in_dim, hidden, dropout=dropout)
        self.cluster    = HierarchicalSoftCluster(
            cluster_sizes, coord_dim, temperature,
            center_per_graph=center_per_graph)
        self.predictor  = TreePredictor(hidden, num_classes,
                                        depth, cluster_sizes[-1],
                                        dropout=dropout)
        self.coord_dim   = coord_dim
        self.coord_scale = coord_scale

        self.tree_summary_dim = sum(cluster_sizes)
        self.tree_head = nn.Sequential(
            nn.Linear(self.tree_summary_dim, hidden), nn.ReLU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(hidden, num_classes),
        )
        self.class_prototypes = nn.Parameter(
            torch.randn(num_classes, self.tree_summary_dim) * 0.1)

    def compute_coords(self, x, mask):
        """Fresh i.i.d. Gaussian coords each call. Padded nodes are zeroed
        but real nodes get new random coords every forward pass — so even
        the same graph routes differently between training steps."""
        B, N = x.shape[:2]
        coords = torch.randn(B, N, self.coord_dim, device=x.device) * self.coord_scale
        if mask is not None:
            coords = coords * mask.unsqueeze(-1).float()
        return coords

    @staticmethod
    def _tree_summary(assigns):
        parts = []
        for s in assigns:
            mass = s.sum(dim=1)
            norm = mass.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            parts.append(mass / norm)
        return torch.cat(parts, dim=-1)

    def forward(self, x, adj, mask):
        r              = self.encoder(x, mask)
        coords         = self.compute_coords(x, mask)
        assigns, coords_per_level, masks = self.cluster(coords, mask)
        logits         = self.predictor(r, adj, mask, assigns)
        tree_summary   = self._tree_summary(assigns)
        tree_logits    = self.tree_head(tree_summary)
        return logits, tree_logits, assigns, masks, coords, coords_per_level


# ─────────────────── Training / Evaluation ─────────────────────
def train_step(model, x, adj, mask, y, opt, args):
    opt.zero_grad()
    logits, tree_logits, assigns, masks, _, _ = model(x, adj, mask)

    ls       = float(args.label_smoothing)
    cls      = F.cross_entropy(logits, y, label_smoothing=ls)
    tree_cls = F.cross_entropy(tree_logits, y, label_smoothing=ls)
    ent      = assignment_entropy(assigns, masks)
    cov      = centroid_coverage_loss(model.cluster)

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
    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
    opt.step()
    acc = (logits.argmax(-1) == y).float().mean().item()
    return (cls.item(), tree_cls.item(), ent.item(), cov.item(),
            sc.item(), cn.item(), acc)


def train_epoch(model, loader, opt, args, device):
    model.train()
    total_cls = total_tree = total_ent = total_cov = 0.0
    total_sc = total_cn = total_acc = 0.0
    n = 0
    for batch in loader:
        x, adj, mask, y = to_dense(batch, device)
        cls, tree, ent, cov, sc, cn, ac = train_step(
            model, x, adj, mask, y, opt, args)
        bs = y.size(0)
        total_cls  += cls  * bs
        total_tree += tree * bs
        total_ent  += ent  * bs
        total_cov  += cov  * bs
        total_sc   += sc   * bs
        total_cn   += cn   * bs
        total_acc  += ac   * bs
        n += bs
    return (total_cls / n, total_tree / n, total_ent / n, total_cov / n,
            total_sc / n, total_cn / n, total_acc / n)


@torch.no_grad()
def evaluate(model, loader, device, n_passes: int = 1) -> float:
    """Eval over n_passes forward calls and average. Each pass uses fresh
    random coords so a single pass under-reports stability; default 1
    matches embedded_tree's reporting cadence."""
    model.eval()
    correct = total = 0
    for _ in range(n_passes):
        for batch in loader:
            x, adj, mask, y = to_dense(batch, device)
            logits, _, _, _, _, _ = model(x, adj, mask)
            correct += (logits.argmax(-1) == y).sum().item()
            total   += y.size(0)
    return correct / max(total, 1)


# ────────────── Sample / embedding extraction (no f) ──────────
@torch.no_grad()
def _extract_samples(model, data_list, device):
    model.eval()
    out = []
    for data in data_list:
        loader = DataLoader([data], batch_size=1)
        batch  = next(iter(loader))
        x, adj, mask, y = to_dense(batch, device)
        coords_raw    = model.compute_coords(x, mask)
        coords        = model.cluster._center_per_graph(coords_raw, mask) \
                        if model.cluster.center_per_graph else coords_raw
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


@torch.no_grad()
def _extract_root_embeddings(model, loader, device):
    model.eval()
    embeds, labels = [], []
    for batch in loader:
        x, adj, mask, y = to_dense(batch, device)
        r = model.encoder(x, mask)
        coords = model.compute_coords(x, mask)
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


@torch.no_grad()
def _extract_class_summaries(model, loader, device):
    model.eval()
    sums, ys = [], []
    for batch in loader:
        x, adj, mask, y = to_dense(batch, device)
        coords = model.compute_coords(x, mask)
        assigns, _, _ = model.cluster(coords, mask)
        sums.append(model._tree_summary(assigns).cpu())
        ys.append(y.cpu())
    return torch.cat(sums).numpy(), torch.cat(ys).numpy()


# ──────────────────────── Per-fold Runner ──────────────────────
def run_fold(fold_idx, n_folds, ds, train_idx, val_idx, test_idx,
             args, cluster_sizes, verbose):
    train_ds = ds[torch.as_tensor(train_idx, dtype=torch.long)]
    val_ds   = ds[torch.as_tensor(val_idx,   dtype=torch.long)]
    test_ds  = ds[torch.as_tensor(test_idx,  dtype=torch.long)]

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size)
    test_loader  = DataLoader(test_ds,  batch_size=args.batch_size)

    model = RandomCoordModel(
        in_dim           = ds.num_node_features,
        hidden           = args.hidden,
        num_classes      = ds.num_classes,
        depth            = args.depth,
        cluster_sizes    = cluster_sizes,
        coord_dim        = args.coord_dim,
        temperature      = args.temperature,
        center_per_graph = not args.no_centering,
        dropout          = args.dropout,
        coord_scale      = args.coord_scale,
    ).to(DEVICE)

    if verbose:
        print(f"\n--- Fold {fold_idx}/{n_folds} ---")
        print(f"  train/val/test = {len(train_ds)}/{len(val_ds)}/{len(test_ds)}")

    opt   = Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = StepLR(opt, step_size=50, gamma=0.5)

    history = {
        "joint_epoch":    [], "joint_cls": [], "joint_tree": [],
        "joint_ent": [], "joint_cov": [],
        "joint_supcon": [], "joint_center": [], "joint_tau": [],
        "joint_train_acc": [], "joint_val_acc": [],
        # Empty pretrain section so plot_training_curves can index it.
        "pretrain_epoch": [], "pretrain_feat": [],
        "joint_feat": [],
    }

    best_val, best_state = 0.0, None
    for epoch in range(1, args.epochs + 1):
        progress = (epoch - 1) / max(args.epochs - 1, 1)
        tau = args.tau_start * (1.0 - progress) + args.tau_end * progress
        model.cluster.set_temperature(tau)

        cls, tree, ent, cov, sc, cn, tr_acc = train_epoch(
            model, train_loader, opt, args, DEVICE)
        sched.step()

        if epoch % 10 == 0:
            val_acc = evaluate(model, val_loader, DEVICE)
            history["joint_epoch"].append(epoch)
            history["joint_cls"].append(cls)
            history["joint_tree"].append(tree)
            history["joint_ent"].append(ent)
            history["joint_cov"].append(cov)
            history["joint_supcon"].append(sc)
            history["joint_center"].append(cn)
            history["joint_tau"].append(tau)
            history["joint_train_acc"].append(tr_acc)
            history["joint_val_acc"].append(val_acc)
            history["joint_feat"].append(0.0)
            if val_acc > best_val:
                best_val   = val_acc
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
            if verbose:
                print(f"  [{epoch:3d}/{args.epochs}]  "
                      f"cls={cls:.4f} tree={tree:.4f} ent={ent:.3f} "
                      f"cov={cov:.3f} sc={sc:.3f} cn={cn:.3f} τ={tau:.3f}  "
                      f"train={tr_acc:.3f} val={val_acc:.3f}")

    if best_state is not None:
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})

    test_acc = evaluate(model, test_loader, DEVICE)
    print(f"  Fold {fold_idx}/{n_folds}  best_val={best_val:.4f}  test={test_acc:.4f}")
    return best_val, test_acc, model, test_ds, history


# ───────────────────── Visualization driver ────────────────────
def render_all(model, history, test_ds, num_classes, coord_dim, batch_size,
               cluster_sizes):
    OUT.mkdir(exist_ok=True)
    print("\nGenerating visualizations ...")
    with open(OUT / "training_history.json", "w") as fh:
        json.dump(history, fh, indent=2)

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

    if args.no_entropy:
        args.ent_weight = 0.0

    print(f"\n{'='*60}")
    print(f"  Random-Tree (no coord learning)  |  {args.dataset}")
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

    chi_max, chi_mean = estimate_chromatic_number(ds)
    if args.coord_dim <= 0:
        args.coord_dim = recommend_coord_dim(chi_max)
        coord_src = f"auto: ⌈log₂(χ_max={chi_max})⌉ + slack"
    else:
        coord_src = "user-set"
    print(f"  Chromatic χ  : sample max = {chi_max}, mean = {chi_mean:.2f}")
    print(f"  Coord dim    : {args.coord_dim}  ({coord_src})  [random, not learned]")
    print(f"  Coord scale  : {args.coord_scale}")
    print(f"  τ schedule   : {args.tau_start} → {args.tau_end}")
    print(f"  Tree weight  : {args.tree_weight}")
    print(f"  SupCon weight: {args.supcon_weight}  (τ={args.supcon_temperature})")
    print(f"  Center weight: {args.center_weight}")
    print(f"  Label smooth : {args.label_smoothing}")
    print(f"  Dropout      : {args.dropout}")
    print(f"  Ent weight   : {args.ent_weight}")
    print(f"  Cov weight   : {args.cov_weight}")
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
