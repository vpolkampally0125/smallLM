import pickle
import time

from scratchlm.train_bpe import tokenizer


def main():
    vocab, merges = tokenizer(
        "data/owt_train.txt",
        vocab_size=32000,
        special_tokens=["<|endoftext|>"],
    )
    return vocab, merges


if __name__ == "__main__":
    start = time.time()
    vocab, merges = main()
    elapsed = time.time() - start
    print(f"BPE training took {elapsed:.1f} s ({elapsed / 3600:.2f} h)")

    with open("tiny_stories_vocab.pkl", "wb") as f:
        pickle.dump(vocab, f)
    with open("tiny_stories_merges.pkl", "wb") as f:
        pickle.dump(merges, f)

    longest = max(vocab.values(), key=len)
    print(f"Longest token ({len(longest)} bytes): {longest!r}")