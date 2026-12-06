"""Run a learning-rate sweep sequentially. Safe to re-run after a Colab disconnect.

    python sweep.py --lrs 1e-4 3e-4 1e-3 3e-3 1e-2 --steps 2000 --batch-size 128 --prefix sw1 \
        --train-data data/train.bin --val-data data/val.bin --vocab-size 10000 --compile

For each lr it runs `python -m scratchlm.training` with run name <prefix>-lr<lr>, cosine decay ending
exactly at --steps, and min_lr = lr / 10. Behavior:
  * a run that already finished (final val_loss logged at --steps) is skipped;
  * a run with a checkpoint but not finished is continued with --resume;
  * a run whose train loss goes NaN/inf or above --diverge-loss (after warmup) is killed, marked with a
    DIVERGED file in its run folder, and skipped on re-runs. Keep these as your divergent curves.
Anything after `--` (or unknown flags) is passed straight to training.py.
"""
import argparse
import json
import math
import os
import subprocess
import sys

from scratchlm.experiment_logger import read_metrics


def finished(run_dir: str, steps: int) -> bool:
    return any("val_loss" in r and r["step"] >= steps for r in read_metrics(run_dir))


def run_one(cmd: list[str], run_dir: str, warmup: int, diverge_loss: float) -> str:
    """Stream a training process; return 'ok', 'diverged', or 'failed'."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    verdict = None
    for line in proc.stdout:
        print(line, end="")
        if not line.startswith("{"):
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        loss = rec.get("train_loss")
        if loss is not None and rec["step"] > warmup and (not math.isfinite(loss) or loss > diverge_loss):
            verdict = f"step {rec['step']}: train_loss={loss}"
            proc.terminate()
            break
    proc.wait()
    if verdict:
        with open(os.path.join(run_dir, "DIVERGED"), "w") as f:
            f.write(verdict + "\n")
        return "diverged"
    return "ok" if proc.returncode == 0 else "failed"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lrs", type=float, nargs="+", required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--warmup-frac", type=float, default=0.05, help="Warmup steps as a fraction of --steps.")
    ap.add_argument("--min-lr-frac", type=float, default=0.1, help="min_lr = lr * this.")
    ap.add_argument("--prefix", default="sw")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--ckpt-dir", default="ckpt")
    ap.add_argument("--eval-interval", type=int, default=250)
    ap.add_argument("--log-interval", type=int, default=25)
    ap.add_argument("--diverge-loss", type=float, default=15.0, help="Kill a run if train loss exceeds this after warmup.")
    args, extra = ap.parse_known_args()
    extra = [a for a in extra if a != "--"]

    warmup = max(1, int(args.steps * args.warmup_frac))
    summary = []
    for lr in args.lrs:
        name = f"{args.prefix}-lr{lr:g}"
        run_dir = os.path.join(args.runs_dir, name)
        if os.path.exists(os.path.join(run_dir, "DIVERGED")):
            print(f"[skip] {name}: previously diverged")
            summary.append((name, "diverged (earlier)"))
            continue
        if finished(run_dir, args.steps):
            print(f"[skip] {name}: already finished")
            summary.append((name, "finished (earlier)"))
            continue

        os.makedirs(args.ckpt_dir, exist_ok=True)
        cmd = [
            sys.executable, "-m", "scratchlm.training",
            "--lr", str(lr), "--min-lr", str(lr * args.min_lr_frac),
            "--warmup-steps", str(warmup),
            "--max-steps", str(args.steps), "--cosine-steps", str(args.steps),
            "--batch-size", str(args.batch_size),
            "--eval-interval", str(args.eval_interval), "--log-interval", str(args.log_interval),
            "--checkpoint-interval", str(args.eval_interval * 2),
            "--run-name", name, "--runs-dir", args.runs_dir,
            "--checkpoint-path", os.path.join(args.ckpt_dir, f"{name}.pt"),
            "--resume",
        ] + extra
        print(f"\n=== {name} ===\n{' '.join(cmd)}\n")
        result = run_one(cmd, run_dir, warmup, args.diverge_loss)
        summary.append((name, result))

    print("\nSweep summary:")
    for name, result in summary:
        print(f"  {name}: {result}")
    names = " ".join(os.path.join(args.runs_dir, n) for n, _ in summary)
    print(f"\nPlot with:  python plot_runs.py {names} --out {args.prefix}_sweep.png --ymax 8")


if __name__ == "__main__":
    main()
