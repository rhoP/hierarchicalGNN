#!/usr/bin/env python3
"""
Visualization utilities for Tree-AE Graph Classifier.

Importable plotting helpers used by tree_ae_graph_clf.py after training:
  01_training_curves.png      — loss components + accuracy over epochs
  02_adj_reconstruction.png   — original vs reconstructed adjacency (4 samples)
  03_assignment_heatmaps.png  — soft S_l matrices for one sample graph
  04_embedding_tsne.png       — t-SNE of root-level embeddings, coloured by class
  05_tree_structure.png       — hierarchical tree layout for 4 sample graphs
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import torch
from sklearn.manifold import TSNE
from torch_geometric.loader import DataLoader

from tree_ae_graph_clf import DEVICE, to_dense

# ─────────────────────── Colour palette ────────────────────────
_P = {
    "blue":  "#1B3B6F",
    "red":   "#B0433F",
    "gold":  "#C9A46C",
    "plum":  "#2F1B2E",
    "fill":  "#D8C4D6",
    "light": "#E6E6E6",
    "mid":   "#66606B",
}
_PALETTE_CYCLE = [_P["blue"], _P["red"], _P["gold"], _P["plum"]]


def _c(i: int) -> str:
    """Return palette colour by index, cycling over the 4 primary hues."""
    return _PALETTE_CYCLE[i % 4]


# Diverging: blue → lavender fill → red  (centred at 0; for Morse values)
CMAP_DIV = LinearSegmentedColormap.from_list(
    "pal_div", [_P["blue"], _P["fill"], _P["red"]]
)
# Sequential: light grey → deep plum  (for Φ potential, low→high)
CMAP_SEQ = LinearSegmentedColormap.from_list("pal_seq", [_P["light"], _P["plum"]])

OUT = Path("results")
OUT.mkdir(exist_ok=True)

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


# ──────────────────── Extraction helpers ───────────────────────
@torch.no_grad()
def extract_samples(model, data_list):
    """Return per-graph tensors needed for visualisation (batch_size=1 per graph)."""
    model.eval()
    out = []
    for data in data_list:
        loader = DataLoader([data], batch_size=1)
        batch  = next(iter(loader))
        x, adj, mask, y = to_dense(batch, DEVICE)
        embeddings, assigns, xs, adjs, masks = model.encoder(x, adj, mask)
        _, A_recon, _, _ = model(x, adj, mask)
        out.append({
            "adj":     adj[0].cpu().numpy(),
            "A_recon": A_recon[0].cpu().numpy(),
            "assigns": [s[0].cpu().numpy() for s in assigns],
            "y":       int(y[0].item()),
            "n_nodes": int(mask[0].sum().item()),
        })
    return out


@torch.no_grad()
def extract_embeddings(model, loader):
    """Collect mean-pooled root-cluster embeddings for every graph in loader."""
    model.eval()
    embeds, labels = [], []
    for batch in loader:
        x, adj, mask, y = to_dense(batch, DEVICE)
        _, _, xs, _, _  = model.encoder(x, adj, mask)
        root = xs[-1].mean(dim=1)   # [B, H]
        embeds.append(root.cpu())
        labels.append(y.cpu())
    return torch.cat(embeds).numpy(), torch.cat(labels).numpy()


# ─────────────────── Plot 1 — Training curves ──────────────────
def plot_training_curves(history):
    """Two-row layout:
        [Phase 1 adj+feat]   [Phase 2 cls + AE components]
        [           Phase 2 train/val accuracy            ]
    """
    with plt.rc_context(_RC):
        fig = plt.figure(figsize=(11, 7))
        gs  = fig.add_gridspec(2, 2, hspace=0.48, wspace=0.35)
        ax_p1  = fig.add_subplot(gs[0, 0])
        ax_p2  = fig.add_subplot(gs[0, 1])
        ax_acc = fig.add_subplot(gs[1, :])
        fig.suptitle("Training History", fontsize=13)

        # Phase 1: adjacency + feature reconstruction
        ax_p1.plot(history["pretrain_epoch"], history["pretrain_adj"],
                   color=_c(2), lw=2, label="adj BCE")
        ax_p1.plot(history["pretrain_epoch"], history["pretrain_feat"],
                   color=_c(0), lw=2, label="feat MSE")
        ax_p1.set_title("Phase 1 — AE pretraining", fontsize=10)
        ax_p1.set_xlabel("Epoch")
        ax_p1.set_ylabel("Loss")
        ax_p1.legend(frameon=False, fontsize=8)
        ax_p1.spines["top"].set_visible(False)
        ax_p1.spines["right"].set_visible(False)

        # Phase 2: cls + adj + feat (joint loss components)
        ax_p2.plot(history["finetune_epoch"], history["finetune_cls"],
                   color=_c(1), lw=2, label="cls (CE)")
        ax_p2.plot(history["finetune_epoch"], history["finetune_adj"],
                   color=_c(2), lw=2, label="adj BCE")
        ax_p2.plot(history["finetune_epoch"], history["finetune_feat"],
                   color=_c(0), lw=2, label="feat MSE")
        ax_p2.set_title("Phase 2 — Joint fine-tuning", fontsize=10)
        ax_p2.set_xlabel("Epoch")
        ax_p2.set_ylabel("Loss")
        ax_p2.legend(frameon=False, fontsize=8)
        ax_p2.spines["top"].set_visible(False)
        ax_p2.spines["right"].set_visible(False)

        ax_acc.plot(history["finetune_epoch"], history["finetune_train_acc"],
                    color=_c(0), lw=2, label="train")
        ax_acc.plot(history["finetune_epoch"], history["finetune_val_acc"],
                    color=_c(1), lw=2, label="val")
        ax_acc.set_title("Phase 2 — Accuracy", fontsize=10)
        ax_acc.set_xlabel("Epoch")
        ax_acc.set_ylabel("Accuracy")
        ax_acc.set_ylim(0, 1)
        ax_acc.legend(frameon=False)
        ax_acc.spines["top"].set_visible(False)
        ax_acc.spines["right"].set_visible(False)

        fig.savefig(OUT / "01_training_curves.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    print("Saved 01_training_curves.png")


# ─────────────────── Plot 2 — Adjacency reconstruction ─────────
def plot_adj_reconstruction(samples):
    n = len(samples)
    with plt.rc_context(_RC):
        fig, axes = plt.subplots(n, 2, figsize=(6, 2.8 * n), squeeze=False)
        fig.suptitle("Adjacency Reconstruction", fontsize=13)

        for row, samp in enumerate(samples):
            N = samp["n_nodes"]
            for col, mat in enumerate([samp["adj"][:N, :N], samp["A_recon"][:N, :N]]):
                axes[row, col].imshow(
                    mat, cmap=CMAP_SEQ, vmin=0, vmax=1,
                    aspect="auto", interpolation="nearest"
                )
                axes[row, col].set_xticks([])
                axes[row, col].set_yticks([])
            axes[row, 0].set_ylabel(f"graph {row}  (y={samp['y']})",
                                    fontsize=8, color=_P["mid"])

        axes[0, 0].set_title("Original",      fontsize=10)
        axes[0, 1].set_title("Reconstructed", fontsize=10)

        fig.tight_layout()
        fig.savefig(OUT / "02_adj_reconstruction.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    print("Saved 02_adj_reconstruction.png")


# ─────────────────── Plot 3 — Assignment heatmaps ──────────────
def plot_assignment_heatmaps(sample):
    assigns = sample["assigns"]
    depth   = len(assigns)
    with plt.rc_context(_RC):
        fig, axes = plt.subplots(1, depth, figsize=(4.5 * depth, 4.5), squeeze=False)
        fig.suptitle(f"Soft Assignment Matrices  (graph y={sample['y']})", fontsize=13)

        for l, (ax, S) in enumerate(zip(axes[0], assigns)):
            im = ax.imshow(S, cmap=CMAP_SEQ, aspect="auto", vmin=0, vmax=S.max(),
                           interpolation="nearest")
            ax.set_title(f"S_{l}   [{S.shape[0]} → {S.shape[1]}]", fontsize=10)
            ax.set_xlabel(f"cluster  (K={S.shape[1]})")
            if l == 0:
                ax.set_ylabel(f"node  (N={S.shape[0]})")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        fig.tight_layout()
        fig.savefig(OUT / "03_assignment_heatmaps.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    print("Saved 03_assignment_heatmaps.png")


# ─────────────────── Plot 4 — t-SNE embeddings ─────────────────
def plot_tsne(embeds, labels, num_classes):
    perplexity = min(30, max(5, len(embeds) // 4))
    Z = TSNE(n_components=2, random_state=42, perplexity=perplexity).fit_transform(embeds)

    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(7, 6))
        fig.suptitle("t-SNE of Root-Level Graph Embeddings", fontsize=13)

        for cls in range(num_classes):
            idx = labels == cls
            ax.scatter(Z[idx, 0], Z[idx, 1],
                       color=_c(cls), s=30, alpha=0.75, edgecolors="none",
                       label=f"class {cls}")

        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")
        ax.legend(frameon=False, ncol=min(4, num_classes), fontsize=8, loc="best")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        fig.tight_layout()
        fig.savefig(OUT / "04_embedding_tsne.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    print("Saved 04_embedding_tsne.png")


# ─────────────────── Plot 5 — Tree structure ───────────────────
def _draw_tree(ax, assigns, n_leaves, cluster_sizes, title=""):
    """
    Layered tree layout: leaves at bottom (y=0), root at top (y=1).
    Edges are drawn as hard top-1 assignments; width scales with confidence.
    Soft edges above 0.1 are shown faintly behind the hard edges.
    """
    depth       = len(assigns)
    # Use actual K per level from assigns (dynamic cap may make K < cluster_sizes[l])
    n_per_level = [n_leaves] + [S.shape[1] for S in assigns]
    pos         = {}

    for lvl, n in enumerate(n_per_level):
        y = lvl / max(depth, 1)
        for i in range(n):
            pos[(lvl, i)] = ((i + 0.5) / n, y)

    # Soft background edges (all assignments above threshold)
    for lvl, S in enumerate(assigns):
        n_fine = S.shape[0]
        for i in range(n_fine):
            for j in range(S.shape[1]):
                w = float(S[i, j])
                if w < 0.10:
                    continue
                (x0, y0), (x1, y1) = pos[(lvl, i)], pos[(lvl + 1, j)]
                ax.plot([x0, x1], [y0, y1],
                        color=_c(j), alpha=w * 0.35, linewidth=0.6, zorder=1)

    # Hard top-1 edges (dominant assignment per node)
    for lvl, S in enumerate(assigns):
        n_fine = S.shape[0]
        for i in range(n_fine):
            j = int(np.argmax(S[i]))
            w = float(S[i, j])
            (x0, y0), (x1, y1) = pos[(lvl, i)], pos[(lvl + 1, j)]
            ax.plot([x0, x1], [y0, y1],
                    color=_c(j), alpha=0.80,
                    linewidth=max(0.6, w * 3.0), zorder=3)

    # Nodes
    for (lvl, i), (x, y) in pos.items():
        sz = 70 if lvl == 0 else 180
        ax.scatter(x, y, s=sz, color=_c(lvl),
                   edgecolors=_P["plum"], linewidths=0.7, zorder=5)

    # Level labels to the left of each row
    for lvl, n in enumerate(n_per_level):
        lbl = "root" if lvl == depth else f"L{lvl}"
        ax.text(-0.02, pos[(lvl, 0)][1], f"{lbl} (N={n})",
                va="center", ha="right", fontsize=7,
                color=_P["mid"], clip_on=False)

    ax.set_xlim(0, 1)
    ax.set_ylim(-0.10, 1.10)
    ax.set_title(title, fontsize=9, color=_P["mid"])
    ax.axis("off")


def plot_tree_structure(samples, cluster_sizes):
    n  = len(samples)
    nc = min(n, 4)
    nr = (n + nc - 1) // nc

    with plt.rc_context(_RC):
        fig, axes = plt.subplots(nr, nc, figsize=(5.5 * nc, 5.5 * nr), squeeze=False)
        fig.suptitle("Learned Tree Structure  (solid = top-1 assignment)", fontsize=13)
        axes_flat = axes.reshape(-1)

        for i, samp in enumerate(samples):
            _draw_tree(axes_flat[i], samp["assigns"], samp["n_nodes"],
                       cluster_sizes, title=f"graph {i}  |  y={samp['y']}")

        for j in range(n, len(axes_flat)):
            axes_flat[j].axis("off")

        fig.tight_layout()
        fig.savefig(OUT / "05_tree_structure.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    print("Saved 05_tree_structure.png")


# ─────────────────────── Driver helper ─────────────────────────
def render_all(model, history, test_ds, num_classes: int, cluster_sizes,
               batch_size: int = 32):
    """Render every plot in this module against a trained model + history.
    Called from tree_ae_graph_clf.py after training.
    """
    print("\nGenerating visualizations ...")

    n_vis    = min(4, len(test_ds))
    vis_data = [test_ds[i] for i in range(n_vis)]
    samples  = extract_samples(model, vis_data)

    plot_training_curves(history)
    plot_adj_reconstruction(samples)
    plot_assignment_heatmaps(samples[0])

    test_loader   = DataLoader(test_ds, batch_size=batch_size)
    embeds, labels = extract_embeddings(model, test_loader)
    plot_tsne(embeds, labels, int(num_classes))

    plot_tree_structure(samples, cluster_sizes)
    print(f"All outputs saved to {OUT.resolve()}/")
