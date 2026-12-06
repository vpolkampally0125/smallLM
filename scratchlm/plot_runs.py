"""Plot loss curves vs gradient step and vs wall-clock time, and print a summary table.

    uv run python plot_runs.py runs/lr3e-4 runs/lr3e-3 runs/lr1e-2 --out lr_sweep.png
    uv run python plot_runs.py runs/* --logy --out all.png

Left column: x = gradient step. Right column: x = wall-clock seconds.
Top row: validation loss. Bottom row: training loss. One colored line per run.
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scratchlm.experiment_logger import read_metrics


def series(records, key, xkey):
    pts = [(r[xkey], r[key]) for r in records if key in r and r[key] == r[key]]
    return [p[0] for p in pts], [p[1] for p in pts]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="Run directories (each contains metrics.jsonl).")
    ap.add_argument("--out", default="curves.png")
    ap.add_argument("--logy", action="store_true", help="Log-scale y axis.")
    ap.add_argument("--ymax", type=float, default=None, help="Clip y axis (hides early spikes).")
    args = ap.parse_args()

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey="row")
    rows = []
    for run_dir in args.runs:
        records = read_metrics(run_dir)
        if not records:
            print(f"skipping {run_dir}: no metrics.jsonl")
            continue
        name = os.path.basename(os.path.normpath(run_dir))
        for r, key in enumerate(["val_loss", "train_loss"]):
            for c, xkey in enumerate(["step", "wall_time"]):
                xs, ys = series(records, key, xkey)
                if xs:
                    axes[r][c].plot(xs, ys, label=name, marker="o" if len(xs) < 40 else None, markersize=3)
        last_val = next((x["val_loss"] for x in reversed(records) if "val_loss" in x), None)
        last_train = next((x["train_loss"] for x in reversed(records) if "train_loss" in x), None)
        rows.append((name, records[-1]["step"], records[-1]["wall_time"], last_train, last_val))

    titles = {(0, 0): "Validation loss vs step", (0, 1): "Validation loss vs wall-clock",
              (1, 0): "Training loss vs step", (1, 1): "Training loss vs wall-clock"}
    for (r, c), t in titles.items():
        ax = axes[r][c]
        ax.set_title(t)
        ax.set_xlabel("gradient step" if c == 0 else "wall-clock time (s)")
        ax.set_ylabel("loss")
        ax.grid(alpha=0.3)
        if args.logy:
            ax.set_yscale("log")
        if args.ymax:
            ax.set_ylim(top=args.ymax)
        if ax.get_lines():
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out, dpi=130)
    print(f"saved {args.out}\n")

    f = lambda v: "-" if v is None else f"{v:.4f}"
    print("| run | steps | wall-clock (s) | final train loss | final val loss |")
    print("|---|---|---|---|---|")
    for name, step, wt, tl, vl in rows:
        print(f"| {name} | {step} | {wt:.0f} | {f(tl)} | {f(vl)} |")


if __name__ == "__main__":
    main()