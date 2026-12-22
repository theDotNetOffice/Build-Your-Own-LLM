"""
Q2. Why do LLMs use tokenization, and why does it affect cost?

Demo: our Ep 4 BPE tokenizer (trained on the team log) counts the tokens in four kinds of text, then
we turn the counts into a bill and into how much of the context window each one fills.

Run it:  python interview_demos/q02_tokenization_and_cost.py
The report is printed and saved in outputs/q02_tokenization_and_cost.txt.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kit.common import CONTEXT_LENGTH, Report, get_tokenizer, show  # noqa: E402

QUESTION = "Why do LLMs use tokenization, and why does it affect cost?"
ANSWER = ("A model can only work with numbers, and a fixed list of them. Tokenization cuts text into "
          "pieces from a fixed vocabulary, usually subwords learned with BPE: common words become one "
          "token, rare words become several, and any text can still be written from bytes. APIs bill per "
          "token, the context window is counted in tokens, and every token is one more step of work, so "
          "text the tokenizer splits into many pieces costs more, is slower and fills the context sooner.")
ONE_LINE = ("Models read tokens, not words: you pay, wait and run out of context per token, and text unlike "
            "the tokenizer's training data, such as code or another language, needs more tokens for the same "
            "meaning.")

SAMPLES = {
    "English team note": "Monday stand-up. Priya fixed the login service. The search tests passed.",
    "C# code": "var total = orders.Where(o => o.IsPaid).Sum(o => o.Amount);",
    "Hindi sentence": "सोमवार की बैठक में प्रिया ने लॉगिन सेवा ठीक की।",
    "New tech words": "Kubernetes autoscaling with Prometheus alerts",
}
# An EXAMPLE price, only to show the sum. Real prices differ by provider and change often:
# look them up on your provider's price page on the day you plan.
EXAMPLE_PRICE_PER_MILLION = 2.00     # dollars per million tokens
CHATS = 100_000
SAMPLE_REPEATS = 20                  # imagine each chat sends this sample 20 times (about a page)


def run(log=print) -> dict:
    tok = get_tokenizer()
    log(f"   tokenizer: our BPE from Ep 4, {tok.vocab_size} tokens, trained only on the team log")
    log("")
    rows = {}
    for name, text in SAMPLES.items():
        ids = tok.encode(text)
        words = len(text.split())
        rows[name] = {"chars": len(text), "words": words, "tokens": len(ids),
                      "per_word": len(ids) / words}
        pieces = " ".join(show(tok, i) for i in ids[:14]) + (" ..." if len(ids) > 14 else "")
        log(f"   {name}: {text!r}")
        log(f"      {len(text)} characters, {words} words -> {len(ids)} tokens "
            f"({len(ids) / words:.1f} tokens per word)")
        log(f"      {pieces}")
    log("   (a piece like <E0> is a single byte: Hindi letters take 3 bytes each in UTF-8, and our")
    log("    tokenizer never saw Hindi, so it has no merges for it and falls back to bytes)")
    log("")

    log(f"   What it costs: {CHATS:,} chats that each send the sample {SAMPLE_REPEATS} times,")
    log(f"   at an example price of ${EXAMPLE_PRICE_PER_MILLION:.2f} per million tokens")
    base = rows["English team note"]["tokens"]
    for name, r in rows.items():
        tokens = r["tokens"] * SAMPLE_REPEATS * CHATS
        r["bill"] = tokens / 1e6 * EXAMPLE_PRICE_PER_MILLION
        log(f"      {name:<18} {tokens:>12,} tokens  ${r['bill']:>8,.2f}   ({r['tokens'] / base:.1f} x the English bill)")
    log("")

    log(f"   How much fits in our {CONTEXT_LENGTH}-token context window")
    for name, r in rows.items():
        r["words_that_fit"] = int(CONTEXT_LENGTH / r["per_word"])
        log(f"      {name:<18} about {r['words_that_fit']:>3} words")
    log("   real models have far bigger windows and vocabularies, but the rule is the same:")
    log("   text the tokenizer splits finely costs more, runs slower and leaves less room in the context")
    return rows


def main() -> None:
    report = Report("q02_tokenization_and_cost", 2, QUESTION, ANSWER)
    run(report.log)
    report.finish(ONE_LINE)


if __name__ == "__main__":
    main()
