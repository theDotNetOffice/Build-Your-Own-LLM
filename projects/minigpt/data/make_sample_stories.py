"""
Makes data/sample/stories-train.txt and stories-valid.txt: a few hundred short stories
invented for this course, in the same file format as TinyStories (each story ends with
a line that says <|endoftext|>).

They exist so the whole pipeline can be tested on any laptop in seconds, with no download.
The real training data is TinyStories (see prepare_data.py).

On purpose, the files also contain the kinds of problems real data has, so the cleaning
step has something to do: curly quotes and long dashes, extra spaces, empty and very short
entries, a few stories with broken characters, exact and near-exact duplicates, and a few
validation stories that are copies of training stories.

You do not need to run this file: the two text files are already in data/sample.
    python data/make_sample_stories.py
"""
from __future__ import annotations

import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "sample"
SEPARATOR = "<|endoftext|>"
SEED = 2026

KIDS = ["Mia", "Ravi", "Zara", "Leo", "Anu", "Tom", "Isha", "Ben"]
FRIENDS = ["a small robot named Bolt", "a cat named Pixel", "a puppy named Byte",
           "a little bird named Kiwi", "a frog named Hop"]
PLACES = ["the park", "the garden", "the library", "the beach", "the school yard", "the kitchen"]
THINGS = ["a red kite", "a blue ball", "an old map", "a shiny key", "a paper boat", "a toy train"]
FEELINGS = ["happy", "excited", "curious", "brave", "proud"]
SAD = ["sad", "worried", "scared", "upset"]
WEATHER = ["sunny", "windy", "rainy", "cold", "bright"]
PROBLEMS = [
    ("the {thing} got stuck in a tall tree", "{friend_short} climbed up and pulled it down"),
    ("the {thing} fell into the pond", "they used a long stick to bring it back"),
    ("the {thing} was lost", "they looked under every bench until they found it"),
    ("the {thing} broke into two pieces", "{kid}'s mom helped them fix it with tape"),
    ("a big dog ran away with the {thing}", "they ran after the dog and asked it nicely to drop it"),
]
LESSONS = [
    "{kid} learned that friends help each other.",
    "{kid} learned that it is good to ask for help.",
    "{kid} learned to be careful with special things.",
    "{kid} learned that sharing makes play more fun.",
    "From that day, {kid} and {friend_short} were best friends.",
]


def short(friend: str) -> str:
    """'a small robot named Bolt' -> 'Bolt'"""
    return friend.rsplit(" ", 1)[-1]


def story(rng: random.Random) -> str:
    kid = rng.choice(KIDS)
    friend = rng.choice(FRIENDS)
    fs = short(friend)
    thing = rng.choice(THINGS)
    thing_word = thing.split(" ", 1)[1]
    place = rng.choice(PLACES)
    problem, fix = rng.choice(PROBLEMS)
    lines = [
        f"Once upon a time, there was a kid named {kid}. {kid} had {thing}.",
        f"One {rng.choice(WEATHER)} day, {kid} went to {place} with {friend}.",
        f"{kid} felt {rng.choice(FEELINGS)} and wanted to play with the {thing_word}.",
        f"But then {problem.format(thing=thing_word)}. {kid} was {rng.choice(SAD)}.",
    ]
    if rng.random() < 0.5:   # some stories have dialogue, written with curly quotes like many real texts
        lines.append(f"\u201cDon\u2019t worry,\u201d said {fs}. \u201cWe can fix this together.\u201d")
    lines.append(f"So {fix.format(friend_short=fs, kid=kid)}.")
    if rng.random() < 0.3:
        lines.append(f"{kid} smiled \u2014 the {thing_word} was safe again.")
    lines.append(rng.choice(LESSONS).format(kid=kid, friend_short=fs))
    # Most stories are one paragraph; some have the ending on a new line, like TinyStories.
    if rng.random() < 0.4:
        return " ".join(lines[:-1]) + "\n\n" + lines[-1]
    return " ".join(lines)


def messy_copy(text: str, rng: random.Random) -> str:
    """The same story with different spacing and capitals: a near-exact duplicate."""
    words = text.split(" ")
    i = rng.randrange(len(words))
    words[i] = words[i] + " "                       # a double space
    return "  " + " ".join(words).upper() if rng.random() < 0.3 else " ".join(words) + "   "


def make_files(seed: int = SEED) -> tuple[str, str]:
    rng = random.Random(seed)
    train = [story(rng) for _ in range(600)]
    valid = [story(rng) for _ in range(60)]

    # Problems that real data has, so the cleaning step has work to do.
    train += [rng.choice(train) for _ in range(24)]                 # exact duplicates
    train += [messy_copy(rng.choice(train), rng) for _ in range(10)]  # near-exact duplicates
    train += ["", "   ", "The end.", "Once upon a time.", "Mia had a ball. The end."]
    train += [
        "Once upon a time, a girl named Ana found a caf\u00c3\u00a9 by the sea. "
        "She was very happy and ate a cake with her mom. They went home and slept well.",
        "Once upon a time, there was a cat. \ufffd\ufffd The cat liked to sleep in the sun "
        "and play with a ball of string all day long. It was a good day.",
        "Leo went to the park with his dad and saw a big \u0bb5\u0bbe\u0ba9\u0bae\u0bcd in the sky. "
        "It was blue and very bright. Leo wanted to fly up to it one day.",
    ]
    valid += [rng.choice(train[:600]) for _ in range(4)]            # copies of training stories
    valid += [valid[0], valid[1]]                                    # duplicates inside validation
    rng.shuffle(train)
    rng.shuffle(valid)

    def join(stories: list[str]) -> str:
        return "".join(s + "\n" + SEPARATOR + "\n" for s in stories)
    return join(train), join(valid)


def main() -> None:
    train_text, valid_text = make_files()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "stories-train.txt").write_text(train_text, encoding="utf-8", newline="\n")
    (OUT_DIR / "stories-valid.txt").write_text(valid_text, encoding="utf-8", newline="\n")
    for name, text in [("stories-train.txt", train_text), ("stories-valid.txt", valid_text)]:
        print(f"Wrote {text.count(SEPARATOR)} stories, {len(text.split()):,} words to data/sample/{name}")


if __name__ == "__main__":
    main()
