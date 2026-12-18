"""
Ep 10: makes data/sample/assistant-train.txt and assistant-valid.txt, a tiny instruction
dataset invented for this course. lora_from_scratch.py uses it to fine-tune the story model
from Ep 9 into a (very small) question-answering assistant.

Every example is one short chat turn: a user message with a fact and a question, and the
answer the assistant should give. Examples are separated by a line that says <|endoftext|>,
the same file format as the stories.

    User: Mia has a red kite. What does Mia have?
    Assistant: Mia has a red kite.

The names, places and things are the ones the story model already knows from the sample
stories, so fine-tuning only has to teach the new FORMAT: read the question, answer it, stop.
The test prompts in lora_from_scratch.py also use names the model has never seen.

You do not need to run this file: the two text files are already in data/sample.
    python data/make_assistant_sample.py
"""
from __future__ import annotations

import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "sample"
SEPARATOR = "<|endoftext|>"
SEED = 2010

KIDS = ["Mia", "Ravi", "Zara", "Leo", "Anu", "Tom", "Isha", "Ben"]
FRIENDS = ["Bolt", "Pixel", "Byte", "Kiwi", "Hop"]
PLACES = ["the park", "the garden", "the library", "the beach", "the school yard", "the kitchen"]
THINGS = ["a red kite", "a blue ball", "an old map", "a shiny key", "a paper boat", "a toy train"]
FEELINGS = ["happy", "excited", "curious", "brave", "proud", "sad", "worried", "scared", "upset"]

# (fact, question, answer). Each question has one right answer, found in the fact.
TEMPLATES = [
    ("{kid} has {thing}.", "What does {kid} have?", "{kid} has {thing}."),
    ("{kid} went to {place}.", "Where did {kid} go?", "{kid} went to {place}."),
    ("{kid} went to {place} with {friend}.", "Who went with {kid}?", "{friend} went with {kid}."),
    ("{kid} felt {feeling}.", "How did {kid} feel?", "{kid} felt {feeling}."),
    ("{friend} found {thing} in {place}.", "What did {friend} find?", "{friend} found {thing}."),
    ("{friend} found {thing} in {place}.", "Where was it?", "It was in {place}."),
]


def example(rng: random.Random) -> str:
    fact, question, answer = rng.choice(TEMPLATES)
    words = dict(kid=rng.choice(KIDS), friend=rng.choice(FRIENDS), place=rng.choice(PLACES),
                 thing=rng.choice(THINGS), feeling=rng.choice(FEELINGS))
    return (f"User: {fact.format(**words)} {question.format(**words)}\n"
            f"Assistant: {answer.format(**words)}")


def make_files(seed: int = SEED) -> tuple[str, str]:
    rng = random.Random(seed)
    seen: set[str] = set()

    def unique(n: int) -> list[str]:
        """n new examples: no example appears twice, in either file."""
        out = []
        while len(out) < n:
            ex = example(rng)
            if ex not in seen:
                out.append(ex)
                seen.add(ex)
        return out
    train = unique(400)
    valid = unique(60)                     # validation examples never appear in training

    def join(examples: list[str]) -> str:
        return "".join(e + "\n" + SEPARATOR + "\n" for e in examples)
    return join(train), join(valid)


def main() -> None:
    train_text, valid_text = make_files()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "assistant-train.txt").write_text(train_text, encoding="utf-8", newline="\n")
    (OUT_DIR / "assistant-valid.txt").write_text(valid_text, encoding="utf-8", newline="\n")
    print(f"wrote {OUT_DIR / 'assistant-train.txt'} and {OUT_DIR / 'assistant-valid.txt'}")


if __name__ == "__main__":
    main()
