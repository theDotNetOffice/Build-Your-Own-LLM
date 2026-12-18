"""
Ep 4: our own byte-level BPE tokenizer.

BPE (byte pair encoding) starts from the 256 possible byte values and learns
"merges": it finds the pair of neighbouring tokens that appears most often in
the training text, gives that pair a new token ID, and repeats until the
vocabulary is as big as we asked for.

Because it starts from bytes, it can encode ANY text (English, Hindi, emoji,
code) and it never needs an "unknown" token.

This file is reused in Project 1 (MiniGPT), so it only uses the Python
standard library.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

# Text is cut into chunks before BPE runs, so a merge never joins two words.
# A chunk is: an optional space + letters, or an optional space + up to 3 digits,
# or an optional space + symbols, or a run of whitespace.
SPLIT_PATTERN = r" ?[^\W\d_]+| ?\d{1,3}| ?(?:[^\w\s]|_)+|\s+"

# Special tokens are never split and never learned from text.
DEFAULT_SPECIAL_TOKENS = ["<|pad|>", "<|start|>", "<|end|>"]

FILE_FORMAT = "dotnetoffice-bpe-v1"


def count_pairs(ids: list[int], counts: Counter | None = None, weight: int = 1) -> Counter:
    """Count every pair of neighbouring tokens, for example [5, 6, 5, 6] -> (5,6): 2, (6,5): 1."""
    counts = Counter() if counts is None else counts
    for pair in zip(ids, ids[1:]):
        counts[pair] += weight
    return counts


def merge_pair(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace every place where `pair` appears side by side with `new_id`."""
    out = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    """Train, encode, decode, save and load a byte-level BPE vocabulary."""

    def __init__(self, special_tokens: list[str] | None = None):
        self.merges: dict[tuple[int, int], int] = {}        # (left id, right id) -> new id, in learning order
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.special_tokens: dict[str, int] = {}
        self.split_regex = re.compile(SPLIT_PATTERN)
        self._special_names = list(DEFAULT_SPECIAL_TOKENS if special_tokens is None else special_tokens)
        self._add_special_tokens()

    # ------------------------------------------------------------------ setup
    def _add_special_tokens(self) -> None:
        """Special tokens get the IDs after the last merge."""
        self.special_tokens = {}
        next_id = 256 + len(self.merges)
        for name in self._special_names:
            self.special_tokens[name] = next_id
            next_id += 1
        self._special_regex = (
            re.compile("(" + "|".join(re.escape(s) for s in self.special_tokens) + ")")
            if self.special_tokens else None
        )

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges) + len(self.special_tokens)

    # --------------------------------------------------------------- training
    def train(self, text: str, vocab_size: int, verbose: bool = False, log=print) -> list[str]:
        """Learn merges from `text` until the vocabulary has `vocab_size` tokens.

        Returns a list of human-readable lines, one per merge (used by the demos).
        """
        n_merges = vocab_size - 256 - len(self._special_names)
        if n_merges < 0:
            raise ValueError(f"vocab_size must be at least {256 + len(self._special_names)}")

        # Count each distinct chunk once, with how often it appears. "the" may appear
        # 500 times, but we only need to store it once with the number 500.
        chunk_counts = Counter(self.split_regex.findall(text))
        chunks = {chunk: list(chunk.encode("utf-8")) for chunk in chunk_counts}

        self.merges = {}
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.special_tokens = {}                     # given their IDs again after training
        history = []
        for step in range(n_merges):
            pair_counts = Counter()
            for chunk, ids in chunks.items():
                count_pairs(ids, pair_counts, weight=chunk_counts[chunk])
            if not pair_counts:
                break                                    # every chunk is already one token
            # Most frequent pair wins. On a tie, the smaller pair wins, so training is repeatable.
            best = min(pair_counts, key=lambda p: (-pair_counts[p], p))
            new_id = 256 + step
            self.merges[best] = new_id
            self.vocab[new_id] = self.vocab[best[0]] + self.vocab[best[1]]
            for chunk in chunks:
                chunks[chunk] = merge_pair(chunks[chunk], best, new_id)
            line = (f"merge {step + 1:>3}: {self.show(best[0])} + {self.show(best[1])}"
                    f" -> {self.show(new_id)} (id {new_id}, seen {pair_counts[best]} times)")
            history.append(line)
            if verbose:
                log(line)
        self._add_special_tokens()
        return history

    # --------------------------------------------------------------- encoding
    def _encode_chunk(self, chunk: str) -> list[int]:
        ids = list(chunk.encode("utf-8"))
        while len(ids) >= 2:
            # Of all the pairs in this chunk, apply the one that was learned first.
            pair = min(zip(ids, ids[1:]), key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break                                    # nothing left to merge
            ids = merge_pair(ids, pair, self.merges[pair])
        return ids

    def encode(self, text: str, allow_special: bool = True) -> list[int]:
        """Text -> list of token IDs."""
        parts = [text]
        if allow_special and self._special_regex is not None:
            parts = self._special_regex.split(text)
        ids: list[int] = []
        for part in parts:
            if allow_special and part in self.special_tokens:
                ids.append(self.special_tokens[part])
            elif part:
                for chunk in self.split_regex.findall(part):
                    ids.extend(self._encode_chunk(chunk))
        return ids

    def decode(self, ids: list[int]) -> str:
        """List of token IDs -> text."""
        id_to_special = {v: k.encode("utf-8") for k, v in self.special_tokens.items()}
        data = b"".join(id_to_special[i] if i in id_to_special else self.vocab[i] for i in ids)
        # A cut-off sequence can end in the middle of a character, so never crash on it.
        return data.decode("utf-8", errors="replace")

    # -------------------------------------------------------------- helpers
    def piece(self, token_id: int) -> str:
        """One token as readable text. Spaces are shown as '·' so you can see them."""
        for name, sid in self.special_tokens.items():
            if sid == token_id:
                return name
        raw = self.vocab[token_id]
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            # Part of a character, for example one of the 3 bytes of a Hindi letter.
            return "<" + " ".join(f"{b:02X}" for b in raw) + ">"
        return text.replace(" ", "·").replace("\n", "\\n")

    def show(self, token_id: int) -> str:
        """A token in quotes, for printing merges, for example '·build'."""
        return "'" + self.piece(token_id) + "'"

    def pieces(self, text: str) -> list[str]:
        """Text -> the tokens as readable pieces, for example ['The', '·build', '·passed']."""
        return [self.piece(i) for i in self.encode(text)]

    def fit_to_context(self, ids: list[int], context_length: int) -> list[int]:
        """Cut a sequence to the context length, or fill it up with the pad token."""
        if len(ids) >= context_length:
            return ids[:context_length]
        return ids + [self.special_tokens["<|pad|>"]] * (context_length - len(ids))

    # ------------------------------------------------------------ save / load
    def save(self, path: str | Path) -> None:
        """Save the merges (in order) and special tokens as a readable JSON file."""
        data = {
            "format": FILE_FORMAT,
            "split_pattern": SPLIT_PATTERN,
            "merges": [[a, b] for (a, b) in self.merges],     # dict keeps learning order
            "special_tokens": self._special_names,
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(data, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("format") != FILE_FORMAT:
            raise ValueError(f"{path} is not a {FILE_FORMAT} file")
        tok = cls(special_tokens=data["special_tokens"])
        for step, (a, b) in enumerate(data["merges"]):
            new_id = 256 + step
            tok.merges[(a, b)] = new_id
            tok.vocab[new_id] = tok.vocab[a] + tok.vocab[b]
        tok._add_special_tokens()
        return tok
