import regex as re
import multiprocessing as mp
from collections import Counter, defaultdict
from scratchlm.pretokenization_example import find_chunk_boundaries

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def _pretokenize_chunk(
    input_path: str, start: int, end: int, special_tokens: list[str]
) -> Counter:
    """Worker: pre-tokenize one chunk of the file. Must be top-level (picklable)."""
    with open(input_path, "rb") as f:
        f.seek(start)
        chunk = f.read(end - start).decode("utf-8", errors="ignore")
    counts = Counter()
    split_pattern = "|".join(re.escape(tok) for tok in special_tokens)
    segments = re.split(split_pattern, chunk) if special_tokens else [chunk]
    for segment in segments:
        for match in re.finditer(PAT, segment):
            counts[match.group()] += 1
    return counts


def tokenizer(
    input_path: str, vocab_size: int, special_tokens: list[str]
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    num_workers = mp.cpu_count()
    with open(input_path, "rb") as file:
        boundaries = find_chunk_boundaries(
            file,
            desired_num_chunks=num_workers,
            split_special_token=b"<|endoftext|>",
        )

    chunk_args = [
        (input_path, start, end, special_tokens)
        for start, end in zip(boundaries[:-1], boundaries[1:])
    ]
    word_counts = Counter()
    if len(chunk_args) > 1:
        with mp.Pool(processes=min(num_workers, len(chunk_args))) as pool:
            for chunk_counts in pool.starmap(_pretokenize_chunk, chunk_args):
                word_counts.update(chunk_counts)
    else:
        word_counts = _pretokenize_chunk(*chunk_args[0])

    word_freqs: dict[tuple[bytes, ...], int] = {}
    for word, count in word_counts.items():
        encoded = word.encode("utf-8")
        word_freqs[tuple(bytes([b]) for b in encoded)] = count

    vocab = {i: bytes([i]) for i in range(256)}
    for special_token in special_tokens:
        vocab[len(vocab)] = special_token.encode("utf-8")

    pair_counts: Counter = Counter()
    pair_to_words: defaultdict = defaultdict(set)
    for word, count in word_freqs.items():
        for pair in zip(word, word[1:]):
            pair_counts[pair] += count
            pair_to_words[pair].add(word)

    merges: list[tuple[bytes, bytes]] = []
    while len(vocab) < vocab_size:
        if not pair_counts:
            break

        max_pair = max(pair_counts, key=lambda p: (pair_counts[p], p))
        vocab[len(vocab)] = max_pair[0] + max_pair[1]
        merges.append(max_pair)

        affected_words = pair_to_words.pop(max_pair, set())
        for word in affected_words:
            count = word_freqs.pop(word, None)
            if count is None:
                continue

            for pair in zip(word, word[1:]):
                pair_counts[pair] -= count
                if pair_counts[pair] <= 0:
                    del pair_counts[pair]
                if pair != max_pair and word in pair_to_words.get(pair, ()):
                    pair_to_words[pair].discard(word)

            new_word = merge_word(word, max_pair)

            existed = new_word in word_freqs
            word_freqs[new_word] = word_freqs.get(new_word, 0) + count
            for pair in zip(new_word, new_word[1:]):
                pair_counts[pair] += count
                if not existed:
                    pair_to_words[pair].add(new_word)

    return vocab, merges


def merge_word(
    word: tuple[bytes, ...], pair: tuple[bytes, bytes]
) -> tuple[bytes, ...]:
    merged = pair[0] + pair[1]
    new_word = []
    i = 0
    while i < len(word):
        if i < len(word) - 1 and word[i] == pair[0] and word[i + 1] == pair[1]:
            new_word.append(merged)
            i += 2
        else:
            new_word.append(word[i])
            i += 1
    return tuple(new_word)