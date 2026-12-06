"""Training script for a Transformer language model (with experiment tracking).

Example:
    uv run python scratchlm/training.py \
        --train-data data/train.bin --val-data data/val.bin \
        --vocab-size 10000 --context-length 256 \
        --d-model 512 --num-layers 4 --num-heads 16 --d-ff 1344 \
        --batch-size 32 --max-steps 5000 \
        --run-name baseline --checkpoint-path checkpoints/baseline.pt
"""

import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from scratchlm.adamw import AdamW
from scratchlm.checkpoint import load_checkpoint, save_checkpoint
from scratchlm.data_loading import get_batch
from scratchlm.clipping import gradient_clipping
from scratchlm.experiment_logger import ExperimentLogger
from scratchlm.scheduler import get_lr_cosine_schedule
from scratchlm.transformer_lm import transformer_lm as TransformerLM


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a Transformer LM.")

    p.add_argument("--train-data", required=True, help="Path to tokenized training data (flat array of token IDs).")
    p.add_argument("--val-data", required=True, help="Path to tokenized validation data.")
    p.add_argument("--data-dtype", default="uint16", help="NumPy dtype of the token files.")

    p.add_argument("--vocab-size", type=int, required=True)
    p.add_argument("--context-length", type=int, default=256)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--num-layers", type=int, default=4)
    p.add_argument("--num-heads", type=int, default=16)
    p.add_argument("--d-ff", type=int, default=1344)
    p.add_argument("--rope-theta", type=float, default=10000.0)

    p.add_argument("--lr", type=float, default=3e-4, help="Maximum learning rate (alpha_max).")
    p.add_argument("--min-lr", type=float, default=3e-5, help="Final learning rate (alpha_min).")
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--cosine-steps", type=int, default=None, help="T_c; defaults to --max-steps.")
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.999)
    p.add_argument("--eps", type=float, default=1e-8)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0, help="Max gradient l2 norm (<= 0 disables).")

    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-steps", type=int, default=5000)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--compile", action="store_true", help="torch.compile the model (faster on GPU after a one-time warmup).")

    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--eval-interval", type=int, default=250)
    p.add_argument("--eval-batches", type=int, default=20, help="Validation batches averaged per evaluation.")
    p.add_argument("--checkpoint-path", required=True, help="Where to write checkpoints.")
    p.add_argument("--checkpoint-interval", type=int, default=500)
    p.add_argument("--resume", action="store_true", help="Resume from --checkpoint-path if it exists.")
    p.add_argument("--wandb-project", default=None, help="Also log to Weights and Biases if set.")
    p.add_argument("--run-name", default=None, help="Folder name under --runs-dir. Reuse it with --resume to continue a run.")
    p.add_argument("--runs-dir", default="runs", help="Where metrics.jsonl and config.json are written.")
    return p.parse_args()


def load_memmap(path: str, dtype: str) -> np.ndarray:
    if path.endswith(".npy"):
        arr = np.load(path, mmap_mode="r")
        assert arr.dtype == np.dtype(dtype), f"{path} is {arr.dtype}, expected {dtype}"
        return arr
    return np.memmap(path, dtype=np.dtype(dtype), mode="r")


@torch.no_grad()
def evaluate(model, data, args) -> float:
    model.eval()
    losses = []
    for _ in range(args.eval_batches):
        x, y = get_batch(data, args.batch_size, args.context_length, args.device)
        logits = model(x)
        losses.append(F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1)).item())
    model.train()
    return float(np.mean(losses))


def main() -> None:
    args = parse_args()
    cosine_steps = args.cosine_steps or args.max_steps

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_data = load_memmap(args.train_data, args.data_dtype)
    val_data = load_memmap(args.val_data, args.data_dtype)
    print(f"train tokens: {len(train_data):,}  val tokens: {len(val_data):,}")

    model = TransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        rope_theta=args.rope_theta,
    ).to(args.device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_params:,}  device: {args.device}")

    optimizer = AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(args.beta1, args.beta2),
        eps=args.eps,
    )

    start_step = 0
    if args.resume and os.path.exists(args.checkpoint_path):
        start_step = load_checkpoint(args.checkpoint_path, model, optimizer)
        print(f"resumed from {args.checkpoint_path} at step {start_step}")

    if args.device.startswith("cuda"):
        torch.set_float32_matmul_precision("high")
    raw_model = model
    if args.compile:
        model = torch.compile(model)

    ckpt_dir = os.path.dirname(args.checkpoint_path)
    if ckpt_dir:
        os.makedirs(ckpt_dir, exist_ok=True)

    logger = ExperimentLogger(
        args.runs_dir,
        run_name=args.run_name,
        config={**vars(args), "n_params": n_params},
        resume=args.resume and os.path.exists(args.checkpoint_path),
        wandb_project=args.wandb_project,
    )
    log = logger.log

    model.train()
    tokens_per_step = args.batch_size * args.context_length
    t0 = time.time()

    for step in range(start_step, args.max_steps):
        lr = get_lr_cosine_schedule(step, args.lr, args.min_lr, args.warmup_steps, cosine_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr

        x, y = get_batch(train_data, args.batch_size, args.context_length, args.device)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if args.grad_clip > 0:
            gradient_clipping(model.parameters(), args.grad_clip)
        optimizer.step()

        done = step + 1
        if done % args.log_interval == 0:
            elapsed = time.time() - t0
            log(
                {
                    "train_loss": round(loss.item(), 4),
                    "lr": lr,
                    "tokens_per_sec": round(tokens_per_step * args.log_interval / elapsed),
                },
                done,
            )
            t0 = time.time()

        if done % args.eval_interval == 0 or done == args.max_steps:
            log({"val_loss": round(evaluate(model, val_data, args), 4)}, done)
            t0 = time.time()

        if done % args.checkpoint_interval == 0 or done == args.max_steps:
            save_checkpoint(raw_model, optimizer, done, args.checkpoint_path)

    logger.close()


if __name__ == "__main__":
    main()