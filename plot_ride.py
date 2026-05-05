"""Plot training metrics from train_ride.py runs (baseline vs RIDe)."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(run_dir):
    p = Path(run_dir) / "logs" / "metrics.jsonl"
    rows = []
    if not p.exists():
        return rows
    with p.open() as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp_root", type=str,
                   default="/scratch/gpfs/EHAZAN/tharuntk/leworldmodel-exp/ride_runs")
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", type=str, default=None)
    args = p.parse_args()

    metrics_keys = [
        ("loss", "Total loss"),
        ("pred_loss_1step", "1-step prediction MSE"),
        ("pred_loss_msr", "Multi-step rollout MSE"),
        ("sigreg_loss", "SIGReg statistic"),
        ("idm_loss", "IDM action MSE"),
        ("emb_var", "Latent variance (target ~1.0)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    for i, run in enumerate(args.runs):
        run_dir = Path(args.exp_root) / run
        rows = load(run_dir)
        if not rows:
            print(f"[skip] {run}: no rows")
            continue
        steps = np.array([r["step"] for r in rows])
        for j, (k, t) in enumerate(metrics_keys):
            ax = axes.flat[j]
            vals = np.array([r.get(k, np.nan) for r in rows], dtype=float)
            mask = ~np.isnan(vals)
            if mask.sum() < 2:
                continue
            ax.plot(steps[mask], vals[mask], color=colors[i % len(colors)],
                    label=run, alpha=0.85)
            ax.set_xlabel("step")
            ax.set_title(t)
            ax.grid(True, alpha=0.3)

    for ax in axes.flat:
        ax.legend(fontsize=8, loc="best")
    plt.tight_layout()
    out = args.out or str(Path(args.exp_root) / "ride_curves.png")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=120)
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
