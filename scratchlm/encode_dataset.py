"""Encode a text file into a uint16 NumPy array of token IDs.

Usage:
    python encode_dataset.py data/TinyStoriesV2-GPT4-train.txt ts_train.npy \
        --vocab ts_vocab.pkl --merges ts_merges.pkl
"""
import argparse
import time

import numpy as np

from scratchlm.tokenizer import Tokenizer

BATCH_SIZE = 1_000_000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_path", help="text file to encode")
    parser.add_argument("output_path", help="output .npy file")
    parser.add_argument("--vocab", required=True, help="pickled vocab file")
    parser.add_argument("--merges", required=True, help="pickled merges file")
    parser.add_argument("--special-tokens", nargs="+", default=["<|endoftext|>"])
    args = parser.parse_args()

    tok = Tokenizer.from_files(args.vocab, args.merges, special_tokens=args.special_tokens)

    assert len(tok.vocab) <= 65536, f"vocab size {len(tok.vocab)} won't fit in uint16"

    arrays = []
    batch = []
    n_tokens = 0
    t0 = time.perf_counter()

    with open(args.input_path, encoding="utf-8") as f:
        for token_id in tok.encode_iterable(f):
            batch.append(token_id)
            if len(batch) >= BATCH_SIZE:
                arrays.append(np.array(batch, dtype=np.uint16))
                n_tokens += len(batch)
                batch = []
                elapsed = time.perf_counter() - t0
                print(f"{n_tokens:>12,} tokens  ({n_tokens / elapsed:,.0f} tok/s)", flush=True)

    if batch:
        arrays.append(np.array(batch, dtype=np.uint16))
        n_tokens += len(batch)

    ids = np.concatenate(arrays) if arrays else np.array([], dtype=np.uint16)
    np.save(args.output_path, ids)

    elapsed = time.perf_counter() - t0
    print(f"\nDone: {n_tokens:,} tokens -> {args.output_path} "
          f"({ids.nbytes / 1e9:.2f} GB) in {elapsed / 60:.1f} min")


if __name__ == "__main__":
    main()