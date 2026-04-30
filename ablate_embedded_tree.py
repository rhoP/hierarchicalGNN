#!/usr/bin/env python3
"""
Quick ablation study for embedded_tree.py
=========================================

Runs the script multiple times, each with one component disabled, and
reports test / val accuracy in a sortable table. Each run is a single
70/10/20 stratified split with shortened training, so the absolute numbers
are noisy — what matters is the *delta* relative to the "full" baseline.

Each ablation flips one knob:
  full                — every component on (baseline)
  no_tree_aux         — --tree_weight 0       (concern 3)
  no_entropy          — --ent_weight 0        (concern 4)
  no_coverage         — --cov_weight 0        (concern 4)
  no_tau_anneal       — --tau_start = --tau_end = 0.5  (concern 4)
  no_root_floor       — --root_floor 1        (concern 5)
  no_centering        — --no_centering        (concern 6)
  detach_for_outer    — --detach_for_outer    (concern 2 reverted)

Usage
-----
  python ablate_embedded_tree.py
  python ablate_embedded_tree.py --dataset PROTEINS --epochs 80
  python ablate_embedded_tree.py --seeds 42 7 13      # average over seeds
"""

import argparse
import csv
import re
import statistics
import subprocess
import sys
from pathlib import Path

OUT      = Path("results")
SCRIPT   = Path(__file__).parent / "embedded_tree.py"

# Each entry: (name, dict of CLI overrides). Empty dict = baseline.
ABLATIONS: list[tuple[str, dict[str, str | None]]] = [
    ("full",             {}),
    ("no_tree_aux",      {"--tree_weight": "0"}),
    ("no_entropy",       {"--no_entropy": None}),
    ("no_coverage",      {"--cov_weight":  "0"}),
    ("no_tau_anneal",    {"--tau_start": "0.5", "--tau_end": "0.5"}),
    ("no_root_floor",    {"--root_floor": "1"}),
    ("no_centering",     {"--no_centering": None}),     # store_true flag
    ("detach_for_outer", {"--detach_for_outer": None}),
]


# ─────────────────────── Result parser ─────────────────────────
RE_TEST = re.compile(r"Test accuracy\s*[:=]\s*([0-9.]+)")
RE_VAL  = re.compile(r"Best val accuracy\s*[:=]\s*([0-9.]+)")


def parse_metrics(stdout: str) -> tuple[float | None, float | None]:
    test = val = None
    m = RE_TEST.search(stdout)
    if m:
        test = float(m.group(1))
    m = RE_VAL.search(stdout)
    if m:
        val = float(m.group(1))
    return test, val


# ─────────────────────────── CLI ───────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset',    default='ENZYMES',
                   choices=['ENZYMES', 'PROTEINS'])
    p.add_argument('--pretrain_epochs', type=int, default=30)
    p.add_argument('--epochs',     type=int, default=100)
    p.add_argument('--folds',      type=int, default=1,
                   help='Pass through to embedded_tree (1 = single split).')
    p.add_argument('--seeds',      type=int, nargs='+', default=[42],
                   help='One run per seed; results averaged across seeds.')
    p.add_argument('--data_root',  default='../data')
    p.add_argument('--only',       nargs='+', default=None,
                   help='Run only these named ablations.')
    p.add_argument('--out',        default=str(OUT / "ablation.md"),
                   help='Where to write the markdown table.')
    return p.parse_args()


# ─────────────────────────── Runner ────────────────────────────
def run_one(name: str, overrides: dict, args, seed: int) -> dict:
    """Run a single configuration and return parsed metrics."""
    cmd = [
        sys.executable, str(SCRIPT),
        "--dataset",         args.dataset,
        "--folds",           str(args.folds),
        "--epochs",          str(args.epochs),
        "--pretrain_epochs", str(args.pretrain_epochs),
        "--seed",            str(seed),
        "--data_root",       args.data_root,
        "--no_viz",
    ]
    for k, v in overrides.items():
        cmd.append(k)
        if v is not None:
            cmd.append(v)

    print(f"  [{name:<18s} seed={seed}] running ...", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    test, val = parse_metrics(proc.stdout)

    if test is None:
        print(f"    !! could not parse test accuracy")
        print(proc.stdout[-1500:])
        if proc.stderr:
            print("    stderr:", proc.stderr[-800:])

    return {"name": name, "seed": seed, "test": test, "val": val,
            "returncode": proc.returncode}


def aggregate(rows: list[dict]) -> list[dict]:
    """Group rows by ablation name and average across seeds."""
    by_name: dict[str, list[dict]] = {}
    for r in rows:
        by_name.setdefault(r["name"], []).append(r)

    agg = []
    for name, rs in by_name.items():
        tests = [r["test"] for r in rs if r["test"] is not None]
        vals  = [r["val"]  for r in rs if r["val"]  is not None]
        agg.append({
            "name":     name,
            "n":        len(rs),
            "test":     statistics.mean(tests) if tests else float("nan"),
            "test_std": statistics.stdev(tests) if len(tests) > 1 else 0.0,
            "val":      statistics.mean(vals)  if vals  else float("nan"),
        })
    return agg


# ─────────────────────────── Output ────────────────────────────
def render_table(agg: list[dict], baseline_name: str = "full") -> str:
    base_test = next((a["test"] for a in agg
                      if a["name"] == baseline_name), float("nan"))
    by_test = sorted(agg, key=lambda a: -a["test"]
                     if a["test"] == a["test"] else 0)

    lines = []
    lines.append("| ablation            | test    | std     | val     |   Δ vs full |   n |")
    lines.append("|---------------------|---------|---------|---------|-------------|-----|")
    for a in by_test:
        delta = (a["test"] - base_test) if a["test"] == a["test"] else float("nan")
        sign  = "+" if delta >= 0 else ""
        lines.append(
            f"| {a['name']:<19s} "
            f"| {a['test']:.4f} "
            f"| {a['test_std']:.4f} "
            f"| {a['val']:.4f} "
            f"| {sign}{delta:.4f}     "
            f"| {a['n']:>3d} |"
        )
    return "\n".join(lines)


def write_csv(rows: list[dict], path: Path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["name", "seed", "test", "val",
                                          "returncode"])
        w.writeheader()
        w.writerows(rows)


# ─────────────────────────── Main ──────────────────────────────
def main():
    args = parse_args()
    OUT.mkdir(exist_ok=True)

    configs = ABLATIONS
    if args.only:
        configs = [c for c in ABLATIONS if c[0] in args.only]
        if not configs:
            sys.exit(f"No ablations matched --only {args.only}")

    print(f"\n{'='*60}")
    print(f"  Ablation study  |  dataset={args.dataset}")
    print(f"  configs={len(configs)}  seeds={args.seeds}  "
          f"epochs={args.epochs} pretrain={args.pretrain_epochs}")
    print(f"{'='*60}\n")

    rows: list[dict] = []
    for name, ovs in configs:
        for seed in args.seeds:
            rows.append(run_one(name, ovs, args, seed))

    agg = aggregate(rows)

    table = render_table(agg)
    print("\n" + table + "\n")

    out_md = Path(args.out)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    header  = (f"# Ablation: embedded_tree on {args.dataset}\n\n"
               f"- pretrain_epochs={args.pretrain_epochs}, "
               f"epochs={args.epochs}, folds={args.folds}, "
               f"seeds={args.seeds}\n"
               f"- Each row averages |seeds| runs of one config.\n"
               f"- `Δ vs full` is signed test-accuracy gap to the baseline.\n\n")
    out_md.write_text(header + table + "\n")
    print(f"Wrote {out_md}")

    csv_path = out_md.with_suffix(".csv")
    write_csv(rows, csv_path)
    print(f"Wrote {csv_path}")


if __name__ == "__main__":
    main()
