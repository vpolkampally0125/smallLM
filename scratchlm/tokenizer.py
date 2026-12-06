import pickle
import regex as re
from collections.abc import Iterable, Iterator

from scratchlm.train_bpe import PAT


class Tokenizer:
    def __init__(self, vocab: dict[int, bytes],
                 merges: list[tuple[bytes, bytes]],
                 special_tokens: list[str] | None = None):
        self.vocab = vocab
        self.merges = merges
        self.special_tokens = special_tokens if special_tokens is not None else []

        self.bytes_to_id = {b: i for i, b in vocab.items()}
        self.merge_ranks = {pair: rank for rank, pair in enumerate(merges)}

        for tok in self.special_tokens:
            tok_bytes = tok.encode("utf-8")
            if tok_bytes not in self.bytes_to_id:
                new_id = len(self.vocab)
                self.vocab[new_id] = tok_bytes
                self.bytes_to_id[tok_bytes] = new_id

        if self.special_tokens:
            sorted_specials = sorted(self.special_tokens, key=len, reverse=True)
            self._special_pattern = re.compile(
                "(" + "|".join(re.escape(tok) for tok in sorted_specials) + ")"
            )
        else:
            self._special_pattern = None
        self._special_set = set(self.special_tokens)

        self._word_cache: dict[str, list[int]] = {}

    @classmethod
    def from_files(cls, vocab_filepath: str, merges_filepath: str,
                   special_tokens: list[str] | None = None) -> "Tokenizer":
        with open(vocab_filepath, "rb") as f:
            vocab = pickle.load(f)
        with open(merges_filepath, "rb") as f:
            merges = pickle.load(f)
        return cls(vocab, merges, special_tokens)

    def _encode_word(self, pre_token: str) -> list[int]:
        """BPE-encode one ordinary pre-token (not a special token)."""
        cached = self._word_cache.get(pre_token)
        if cached is not None:
            return cached

        token_list = [bytes([b]) for b in pre_token.encode("utf-8")]

        while len(token_list) > 1:
            best_rank = None
            best_pos = None
            for i in range(len(token_list) - 1):
                rank = self.merge_ranks.get((token_list[i], token_list[i + 1]))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pos = i
            if best_pos is None:
                break
            token_list[best_pos] = token_list[best_pos] + token_list[best_pos + 1]
            del token_list[best_pos + 1]

        ids = [self.bytes_to_id[token] for token in token_list]
        self._word_cache[pre_token] = ids
        return ids

    def encode(self, text: str) -> list[int]:
        if self._special_pattern is not None:
            segments = self._special_pattern.split(text)
        else:
            segments = [text]

        encoded_ids: list[int] = []
        for segment in segments:
            if segment in self._special_set:
                encoded_ids.append(self.bytes_to_id[segment.encode("utf-8")])
            else:
                for match in re.finditer(PAT, segment):
                    encoded_ids.extend(self._encode_word(match.group()))
        return encoded_ids

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        buffer = ""
        for chunk in iterable:
            buffer += chunk
            cut = len(buffer)

            while cut > 0 and buffer[cut - 1].isspace():
                cut -= 1
            if cut == len(buffer):

                while cut > 0 and not buffer[cut - 1].isspace():
                    cut -= 1
                while cut > 0 and buffer[cut - 1].isspace():
                    cut -= 1
            yield from self.encode(buffer[:cut])
            buffer = buffer[cut:]
        if buffer:
            yield from self.encode(buffer)

    def decode(self, ids: list[int]) -> str:
        parts = []
        for i in ids:
            if i not in self.vocab:
                raise ValueError(f"Token {i} not found in vocabulary.")
            parts.append(self.vocab[i])
        return b"".join(parts).decode("utf-8", errors="replace")