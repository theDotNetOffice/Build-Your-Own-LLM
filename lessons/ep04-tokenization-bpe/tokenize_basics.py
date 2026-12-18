"""
Ep 4: tokenization basics, part 1 of the code.

Run it from VS Code, PyCharm or a terminal:
    python tokenize_basics.py

It compares the three ways to cut text into tokens, on our own office notes:
  1. Characters: tiny vocabulary, but very long sequences
  2. Words: short sequences, but a huge vocabulary and unknown words
  3. Subwords: the middle way, which is what our BPE tokenizer gives us
Then it shows what a vocabulary and token IDs are.

Everything is printed and also saved to outputs/tokenize_basics.txt next to this file.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from tokenizer import BPETokenizer

HERE = Path(__file__).resolve().parent
DATA_FILE = HERE / "data" / "office_notes.txt"
SENTENCE = "The nightly build failed, so Priya reran the deployment."
NEW_SENTENCE = "Priya redeployed the Kubernetes cluster."


def load_notes() -> str:
    return DATA_FILE.read_text(encoding="utf-8")


def char_tokens(text: str) -> list[str]:
    return list(text)


def word_tokens(text: str) -> list[str]:
    # Words and punctuation marks, for example ["The", "build", "failed", ","]
    return re.findall(r"\w+|[^\w\s]", text)


def build_vocab(tokens: list[str], extra: list[str]) -> dict[str, int]:
    """Give every distinct token an ID. Extra tokens (like <unk>) come first."""
    vocab = {tok: i for i, tok in enumerate(extra)}
    for tok in sorted(set(tokens)):
        vocab.setdefault(tok, len(vocab))
    return vocab


def to_ids(tokens: list[str], vocab: dict[str, int]) -> list[int]:
    unk = vocab["<unk>"]
    return [vocab.get(tok, unk) for tok in tokens]


def main() -> list[str]:
    notes = load_notes()
    out = ["Ep 4: tokenization basics", ""]
    out.append(f"Training text: data/office_notes.txt, {len(notes):,} characters, "
               f"{len(notes.encode('utf-8')):,} bytes, {len(word_tokens(notes)):,} words and marks")
    out.append("")

    # 1. Characters ------------------------------------------------------
    chars = char_tokens(notes)
    char_vocab = build_vocab(chars, ["<unk>"])
    out.append("1. Character tokens")
    out.append(f"   sentence: {SENTENCE}")
    out.append(f"   tokens  : {char_tokens(SENTENCE)[:12]} ...")
    out.append(f"   tokens in sentence: {len(char_tokens(SENTENCE))}")
    out.append(f"   vocabulary size (all notes): {len(char_vocab)}")
    out.append("")

    # 2. Words -----------------------------------------------------------
    words = word_tokens(notes)
    word_vocab = build_vocab(words, ["<unk>"])
    counts = Counter(words)
    once = sum(1 for c in counts.values() if c == 1)
    out.append("2. Word tokens")
    out.append(f"   tokens  : {word_tokens(SENTENCE)}")
    out.append(f"   tokens in sentence: {len(word_tokens(SENTENCE))}")
    out.append(f"   vocabulary size (all notes): {len(word_vocab)}")
    out.append(f"   words seen only once: {once} of {len(counts)}")
    out.append(f"   'build', 'builds', 'built' are 3 separate IDs: "
               f"{[word_vocab[w] for w in ['build', 'builds', 'built']]}")
    new_ids = to_ids(word_tokens(NEW_SENTENCE), word_vocab)
    out.append(f"   new sentence: {NEW_SENTENCE}")
    out.append(f"   word IDs    : {new_ids}   (0 = <unk>, the word is unknown)")
    out.append("")

    # 3. Subwords --------------------------------------------------------
    # A quick preview of our BPE tokenizer (train_tokenizer.py explains every step).
    bpe = BPETokenizer()
    bpe.train(notes, vocab_size=512)
    out.append("3. Subword tokens (our BPE tokenizer, vocabulary of 512)")
    out.append(f"   tokens  : {bpe.pieces(SENTENCE)}")
    out.append(f"   tokens in sentence: {len(bpe.encode(SENTENCE))}")
    out.append(f"   new sentence: {bpe.pieces(NEW_SENTENCE)}")
    out.append(f"   unknown tokens: 0 (every word can be built from smaller pieces)")
    out.append("")

    # 4. Vocabulary and token IDs -----------------------------------------
    out.append("4. Vocabulary and token IDs")
    out.append("   a vocabulary is a dictionary: token -> ID")
    for tok in ["build", "deployment", "invoice"]:
        out.append(f"   {tok!r:>14} -> {word_vocab[tok]}")
    out.append(f"   the sentence as word IDs: {to_ids(word_tokens(SENTENCE), word_vocab)}")

    text = "\n".join(out)
    print(text)
    (HERE / "outputs").mkdir(exist_ok=True)
    (HERE / "outputs" / "tokenize_basics.txt").write_text(text + "\n", encoding="utf-8")
    print("Saved outputs/tokenize_basics.txt")
    return out


if __name__ == "__main__":
    main()
