"""
Makes data/team_log.txt: the made-up training text used from Ep 5 on.

The text is invented for this course (no real company's data). It is a log of
daily stand-up notes from a small .NET team, written from simple sentence
patterns with a fixed random seed, so it comes out the same every time.
You do not need to run this file: team_log.txt is already in the folder.
It is here so you can see exactly how the text was made.

    python data/make_team_log.py
"""
from pathlib import Path
import random

HERE = Path(__file__).resolve().parent
WEEKS = 40

NAMES = ["Priya", "Ravi", "Anita", "Karthik", "Meera", "Arjun"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
SERVICES = ["invoice", "payment", "login", "billing", "search", "order"]
DONE = ["fixed", "deployed", "tested", "reviewed", "updated", "restarted"]
TODO = ["fix", "deploy", "test", "review", "update", "restart"]
COUNTS = ["two", "three", "four", "five"]
RESULTS = ["passed", "failed"]


def sentence(rng: random.Random, day: str) -> str:
    name, other = rng.sample(NAMES, 2)
    svc = rng.choice(SERVICES)
    pattern = rng.randrange(7)
    if pattern == 0:
        return f"{name} {rng.choice(DONE)} the {svc} service."
    if pattern == 1:
        return f"The {svc} build {rng.choice(RESULTS)}."
    if pattern == 2:
        return f"The {svc} tests {rng.choice(RESULTS)}."
    if pattern == 3:
        return f"{name} wrote {rng.choice(COUNTS)} unit tests for the {svc} service."
    if pattern == 4:
        later = DAYS[(DAYS.index(day) + 1) % len(DAYS)]
        return f"{name} will {rng.choice(TODO)} the {svc} service on {later}."
    if pattern == 5:
        return f"{name} asked {other} to review the {svc} pull request."
    return f"The {svc} service was slow, so {name} added a cache."


def make_text(seed: int = 2026) -> str:
    rng = random.Random(seed)
    days = []
    for _ in range(WEEKS):
        for day in DAYS:
            lines = [f"{day} stand-up."] + [sentence(rng, day) for _ in range(rng.randint(4, 6))]
            days.append(" ".join(lines))
    return "\n".join(days) + "\n"


def main() -> None:
    text = make_text()
    (HERE / "team_log.txt").write_text(text, encoding="utf-8")
    print(f"Wrote {len(text.splitlines())} days, {len(text.split()):,} words to data/team_log.txt")


if __name__ == "__main__":
    main()
