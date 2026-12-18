"""
Ep 4: build, train, save and test our BPE tokenizer, part 2 of the code.

Run it from VS Code, PyCharm or a terminal:
    python train_tokenizer.py

In the order of the video:
  1. BPE by hand on a tiny text, one merge at a time
  2. Train on our office notes with a vocabulary of 512 tokens
  3. Save the tokenizer to a file and load it back
  4. Encode and decode, and measure how much shorter the text gets
  5. Words it never saw, Hindi and emoji: no unknown tokens (and one common mistake)
  6. Special tokens and the context length

Results are printed and also saved in outputs/: training_report.txt,
office_bpe.json (the trained tokenizer) and merges.txt (every merge it learned).
"""

from __future__ import annotations

import time
from pathlib import Path

from tokenizer import BPETokenizer

HERE = Path(__file__).resolve().parent
DATA_FILE = HERE / "data" / "office_notes.txt"
OUT_DIR = HERE / "outputs"
VOCAB_SIZE = 512            # 256 bytes + 253 merges + 3 special tokens
CONTEXT_LENGTH = 16         # tiny on purpose, so we can see padding and cutting

TOY_TEXT = "deploy deploys deployed redeploy deploying"
SENTENCE = "The nightly build failed, so Priya reran the deployment."
# Two texts the tokenizer never saw in training, written for this demo:
# one in the style of our office notes, one about something completely different.
UNSEEN_TEXT = ("Sprint planning for next month. The team will add search to the customer "
               "portal and fix the slow invoice report before the next release.")
EVERYDAY_TEXT = ("My grandmother grows tomatoes, chillies and mint on her balcony, "
                 "and every summer she makes pickles for the whole family.")


def toy_walkthrough(out: list[str]) -> None:
    out.append("1. BPE by hand on a tiny text")
    out.append(f"   text: {TOY_TEXT!r}")
    toy = BPETokenizer(special_tokens=[])
    chunks = toy.split_regex.findall(TOY_TEXT)
    out.append(f"   chunks: {chunks}")
    out.append(f"   start: {len(TOY_TEXT.encode('utf-8'))} tokens, one per byte")
    history = toy.train(TOY_TEXT, vocab_size=256 + 6)
    for line in history:
        out.append("   " + line)
    for chunk in chunks:
        out.append(f"   {chunk!r:>13} -> {toy.pieces(chunk)}")
    out.append(f"   end: {len(toy.encode(TOY_TEXT))} tokens")
    out.append("")


def main() -> list[str]:
    notes = DATA_FILE.read_text(encoding="utf-8")
    out = ["Ep 4: train our own BPE tokenizer", ""]
    toy_walkthrough(out)

    # 2. Train on the office notes ----------------------------------------
    tok = BPETokenizer()
    start = time.perf_counter()
    history = tok.train(notes, vocab_size=VOCAB_SIZE)
    seconds = time.perf_counter() - start
    out.append("2. Train on data/office_notes.txt")
    out.append(f"   {len(notes.encode('utf-8')):,} bytes of text, vocabulary size {tok.vocab_size}")
    out.append(f"   learned {len(tok.merges)} merges in {seconds:.1f} seconds")
    out.append("   first 10 merges:")
    out.extend("   " + line for line in history[:10])
    out.append("   last 3 merges:")
    out.extend("   " + line for line in history[-3:])
    longest = sorted(tok.merges.values(), key=lambda i: (-len(tok.vocab[i]), i))[:8]
    out.append(f"   longest tokens: {[tok.piece(i) for i in longest]}")
    out.append("")

    # 3. Save and load -----------------------------------------------------
    OUT_DIR.mkdir(exist_ok=True)
    path = OUT_DIR / "office_bpe.json"
    tok.save(path)
    (OUT_DIR / "merges.txt").write_text("\n".join(history) + "\n", encoding="utf-8")
    loaded = BPETokenizer.load(path)
    out.append("3. Save and load")
    out.append(f"   saved outputs/office_bpe.json ({path.stat().st_size / 1024:.1f} KB)")
    out.append(f"   loaded copy gives the same IDs: {loaded.encode(notes) == tok.encode(notes)}")
    out.append("")

    # 4. Encode and decode ----------------------------------------------------
    ids = loaded.encode(SENTENCE)
    out.append("4. Encode and decode")
    out.append(f"   text  : {SENTENCE}")
    out.append(f"   pieces: {loaded.pieces(SENTENCE)}")
    out.append(f"   IDs   : {ids}")
    out.append(f"   decode(encode(text)) == text: {loaded.decode(ids) == SENTENCE}")
    for name, text in [("training text      ", notes), ("unseen office text ", UNSEEN_TEXT),
                       ("unseen garden text ", EVERYDAY_TEXT)]:
        n_bytes, n_tokens = len(text.encode("utf-8")), len(loaded.encode(text))
        out.append(f"   {name}: {n_bytes:,} bytes -> {n_tokens:,} tokens "
                   f"({n_bytes / n_tokens:.2f} bytes per token)")
    out.append(f"   whole notes round trip: {loaded.decode(loaded.encode(notes)) == notes}")
    out.append("")

    # 5. Never an unknown token ---------------------------------------------
    out.append("5. Words it never saw, Hindi and emoji")
    for text in ["Kubernetes", "redeployed", "नमस्ते", "Build passed 👍"]:
        ids = loaded.encode(text)
        out.append(f"   {text!r}: {len(ids)} tokens {loaded.pieces(text)}")
        out.append(f"      round trip: {loaded.decode(ids) == text}")
    # The common mistake: cutting tokens in the middle of a character, then decoding strictly.
    first_two = loaded.encode("नमस्ते")[:2]
    raw = b"".join(loaded.vocab[i] for i in first_two)
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError as err:
        out.append(f"   first 2 tokens, strict decode -> UnicodeDecodeError: {err.reason}")
    out.append(f"   our decode() with errors='replace' -> {loaded.decode(first_two)!r}")
    out.append("")

    # 6. Special tokens and the context length --------------------------------
    out.append("6. Special tokens and the context length")
    out.append(f"   special tokens: {loaded.special_tokens}")
    message = "<|start|>Release notes<|end|>"
    out.append(f"   {message!r} -> {loaded.encode(message)}")
    short = loaded.encode("<|start|>Build passed<|end|>")
    out.append(f"   context length {CONTEXT_LENGTH}, short text ({len(short)} tokens), padded:")
    out.append(f"   {loaded.fit_to_context(short, CONTEXT_LENGTH)}")
    long_ids = loaded.encode(SENTENCE + " " + UNSEEN_TEXT)
    cut = loaded.fit_to_context(long_ids, CONTEXT_LENGTH)
    out.append(f"   long text ({len(long_ids)} tokens) is cut to {len(cut)}:")
    out.append(f"   {loaded.decode(cut)!r}")

    text = "\n".join(out)
    print(text)
    (OUT_DIR / "training_report.txt").write_text(text + "\n", encoding="utf-8")
    print("Saved outputs/training_report.txt, outputs/office_bpe.json and outputs/merges.txt")
    return out


if __name__ == "__main__":
    main()
