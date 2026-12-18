"""
Ep 4: our tokenizer next to the Hugging Face tokenizers library, part 3 of the code.

Run it from VS Code, PyCharm or a terminal:
    python compare_hf.py

The Hugging Face `tokenizers` library (pinned in requirements.txt) has a fast
BPE trainer written in Rust. We train it from scratch on the SAME office notes,
with the SAME vocabulary size, so nothing is downloaded from the internet.
Then we compare:
  1. The tokens each one makes for the same sentences
  2. How long training and encoding take
  3. That both decode back to the exact text

Results are printed and also saved to outputs/compare_hf.txt.
"""

from __future__ import annotations

import time
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from tokenizer import BPETokenizer

HERE = Path(__file__).resolve().parent
DATA_FILE = HERE / "data" / "office_notes.txt"
VOCAB_SIZE = 512
SPECIAL_TOKENS = ["<|pad|>", "<|start|>", "<|end|>"]
TEST_TEXTS = [
    "The nightly build failed, so Priya reran the deployment.",
    "Sprint planning for next month. The team will add search to the customer portal.",
    "My grandmother grows tomatoes, chillies and mint on her balcony.",
    "नमस्ते",
]


def train_hf(text: str) -> Tokenizer:
    """A byte-level BPE tokenizer from the Hugging Face library, trained on our text."""
    hf = Tokenizer(models.BPE())
    hf.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    hf.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),   # all 256 bytes, like ours
        show_progress=False,
    )
    hf.train_from_iterator(text.splitlines(keepends=True), trainer=trainer)
    return hf


def timed(fn, repeats: int = 1) -> tuple[object, float]:
    start = time.perf_counter()
    for _ in range(repeats):
        result = fn()
    return result, (time.perf_counter() - start) / repeats * 1000      # milliseconds


def main() -> list[str]:
    notes = DATA_FILE.read_text(encoding="utf-8")
    out = ["Ep 4: our BPE tokenizer vs the Hugging Face tokenizers library", ""]

    ours = BPETokenizer()
    _, ours_train_ms = timed(lambda: ours.train(notes, vocab_size=VOCAB_SIZE))
    hf, hf_train_ms = timed(lambda: train_hf(notes))
    out.append(f"Both trained on data/office_notes.txt with a vocabulary of {VOCAB_SIZE}")
    out.append(f"   ours: vocabulary {ours.vocab_size}, HF: vocabulary {hf.get_vocab_size()}")
    out.append("")

    out.append("1. Same sentences, both tokenizers (HF shows a space as 'Ġ')")
    for text in TEST_TEXTS:
        hf_enc = hf.encode(text)
        out.append(f"   {text!r}")
        out.append(f"      ours: {len(ours.encode(text)):>2} tokens  {ours.pieces(text)[:10]}")
        out.append(f"      HF  : {len(hf_enc.ids):>2} tokens  {hf_enc.tokens[:10]}")
    out.append("")

    out.append("2. Speed (milliseconds)")
    _, ours_enc_ms = timed(lambda: ours.encode(notes), repeats=5)
    _, hf_enc_ms = timed(lambda: hf.encode(notes), repeats=5)
    out.append(f"   training        : ours {ours_train_ms:8.1f}   HF {hf_train_ms:8.1f}")
    out.append(f"   encode the notes: ours {ours_enc_ms:8.1f}   HF {hf_enc_ms:8.1f}")
    out.append(f"   tokens for the notes: ours {len(ours.encode(notes)):,}   HF {len(hf.encode(notes).ids):,}")
    out.append("")

    out.append("3. Round trip")
    out.append(f"   ours: decode(encode(notes)) == notes: {ours.decode(ours.encode(notes)) == notes}")
    out.append(f"   HF  : decode(encode(notes)) == notes: {hf.decode(hf.encode(notes).ids) == notes}")
    out.append("")
    out.append("Same idea, same kind of result. The library is faster because it is written in Rust,")
    out.append("and it is what we use with open-weight models in Project 2.")

    text = "\n".join(out)
    print(text)
    (HERE / "outputs").mkdir(exist_ok=True)
    (HERE / "outputs" / "compare_hf.txt").write_text(text + "\n", encoding="utf-8")
    print("Saved outputs/compare_hf.txt")
    return out


if __name__ == "__main__":
    main()
