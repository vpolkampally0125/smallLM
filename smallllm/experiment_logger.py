"""Experiment tracking: every metric is stamped with the gradient step AND wall-clock time.

Each run gets a folder:
    runs/<run_name>/config.json     all hyperparameters + git commit + start time
    runs/<run_name>/metrics.jsonl   one JSON object per line:
        {"step": 40, "wall_time": 12.7, "timestamp": 1731800000.1, "val_loss": 0.31}

`wall_time` is seconds since the start of the run, INCLUDING eval and checkpoint time, and it keeps
accumulating across --resume (it picks up from the last logged value). Optionally mirrors to wandb.

Usage:
    logger = ExperimentLogger("runs", run_name="lr3e-3", config=vars(args), resume=args.resume)
    logger.log({"train_loss": 2.1, "lr": 3e-3}, step=100)
    logger.close()
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from datetime import datetime


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None
    except Exception:
        return None


def read_metrics(run_dir: str) -> list[dict]:
    """Load all records from a run's metrics.jsonl (used by plot_runs.py and for resuming)."""
    path = os.path.join(run_dir, "metrics.jsonl")
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


class ExperimentLogger:
    def __init__(
        self,
        root: str,
        run_name: str | None = None,
        config: dict | None = None,
        resume: bool = False,
        wandb_project: str | None = None,
        echo: bool = True,
    ):
        self.run_name = run_name or datetime.now().strftime("run-%Y%m%d-%H%M%S")
        self.run_dir = os.path.join(root, self.run_name)
        os.makedirs(self.run_dir, exist_ok=True)
        self.echo = echo

        self.offset = 0.0
        if resume:
            prior = read_metrics(self.run_dir)
            if prior:
                self.offset = prior[-1]["wall_time"]
        elif os.path.exists(os.path.join(self.run_dir, "metrics.jsonl")):
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            os.rename(os.path.join(self.run_dir, "metrics.jsonl"), os.path.join(self.run_dir, f"metrics.{stamp}.old.jsonl"))
        self.t_start = time.time()

        cfg = {
            "run_name": self.run_name,
            "started": datetime.now().isoformat(timespec="seconds"),
            "git_commit": _git_commit(),
            "resumed": resume,
            "config": config or {},
        }
        cfg_name = "config.json" if not os.path.exists(os.path.join(self.run_dir, "config.json")) else f"config.resume-{int(time.time())}.json"
        with open(os.path.join(self.run_dir, cfg_name), "w") as f:
            json.dump(cfg, f, indent=2, default=str)

        self._file = open(os.path.join(self.run_dir, "metrics.jsonl"), "a", buffering=1)

        self._wandb = None
        if wandb_project:
            import wandb

            wandb.init(project=wandb_project, name=self.run_name, config=config or {}, resume="allow", id=self.run_name)
            wandb.define_metric("step")
            wandb.define_metric("wall_time")
            wandb.define_metric("*", step_metric="step")
            self._wandb = wandb

    def wall_time(self) -> float:
        return self.offset + (time.time() - self.t_start)

    def log(self, metrics: dict, step: int) -> None:
        record = {"step": step, "wall_time": round(self.wall_time(), 3), "timestamp": round(time.time(), 3), **metrics}
        self._file.write(json.dumps(record) + "\n")
        if self.echo:
            print(json.dumps(record))
        if self._wandb is not None:
            self._wandb.log({k: v for k, v in record.items() if k != "timestamp"})

    def close(self) -> None:
        self._file.close()
        if self._wandb is not None:
            self._wandb.finish()