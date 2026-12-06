# scratchlm

A decoder-only Transformer language model and everything around it, written from scratch in PyTorch: BPE tokenizer, model, optimizer, training loop and text generation. The only pieces taken from libraries are tensor primitives like `torch.Tensor` and `nn.Parameter`.

## What's in here

All code is in `scratchlm/`.

| Area | Files |
| --- | --- |
| Tokenizer | `train_bpe.py` (byte-level BPE training), `tokenizer.py` (encode/decode) |
| Model | `linear.py`, `embedding.py`, `rmsnorm.py`, `rope.py`, `swiglu.py`, `softmax.py`, `scaled_dot_product.py`, `multihead.py`, `transformer_block.py`, `transformer_lm.py` |
| Training | `cross_entropy.py`, `sgd.py`, `adamw.py`, `scheduler.py` (warmup + cosine), `clipping.py`, `data_loading.py`, `checkpoint.py`, `training.py` |
| Generation | `decode.py` (temperature, top-p, stops at `<|endoftext|>`) |
| Experiments | `experiment_logger.py`, `plot_runs.py`, `../sweep.py` (learning-rate sweeps) |

The model is pre-norm, with RMSNorm, rotary position embeddings and SwiGLU feed-forward layers.

## Setup

Requires Python 3.12+ and [uv](https://github.com/astral-sh/uv).

```sh
uv run pytest
```

Download the data (TinyStories and a sample of OpenWebText):

```sh
mkdir -p data && cd data
wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt
wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt
wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_train.txt.gz
wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_valid.txt.gz
gunzip owt_*.gz
cd ..
```

## Usage

**1. Train a tokenizer.** `run_train_bpe.py` has the input file and vocab size hardcoded at the top, so edit those first, then:

```sh
uv run python -m scratchlm.run_train_bpe
```

This writes the vocab and merges as pickle files.

**2. Encode the dataset** into a NumPy array of token IDs:

```sh
uv run python -m scratchlm.encode_dataset data/TinyStoriesV2-GPT4-train.txt train.npy \
    --vocab tiny_stories_vocab.pkl --merges tiny_stories_merges.pkl
```

**3. Train.**

```sh
uv run python -m scratchlm.training \
    --train-data train.npy --val-data val.npy --vocab-size 10000 \
    --checkpoint-path ckpt/run.pt --run-name baseline
```

Metrics go to `runs/<run-name>/metrics.jsonl`. Add `--resume` to continue a run, `--compile` for `torch.compile`, and `--wandb-project` to also log to Weights & Biases. See `--help` for the model and optimizer flags.

**4. Generate.**

```sh
uv run python scratchlm/decode.py --checkpoint ckpt/run.pt \
    --vocab tiny_stories_vocab.pkl --merges tiny_stories_merges.pkl \
    --vocab-size 10000 --context-length 256 --d-model 512 --num-layers 4 \
    --num-heads 16 --d-ff 1344 --prompt "Once upon a time" \
    --max-new-tokens 200 --temperature 0.8 --top-p 0.9
```

The model flags must match the ones used for training.

**5. Compare runs.**

```sh
uv run python scratchlm/plot_runs.py runs/* --out curves.png
uv run python sweep.py --lrs 1e-4 3e-4 1e-3 --steps 2000 --prefix sw1 \
    --train-data train.npy --val-data val.npy --vocab-size 10000
```
