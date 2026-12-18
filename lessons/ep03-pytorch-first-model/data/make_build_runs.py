"""
Makes data/build_runs.csv: 600 made-up CI build records for Ep 3.

The records are invented for this course (no real company's data). Each row is
one build of a .NET project, and the label says whether the build passed.
You do not need to run this file: build_runs.csv is already in the folder.
It is here so you can see exactly how the data was made.

    python data/make_build_runs.py
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROWS = 600


def make_rows(seed: int = 2026) -> np.ndarray:
    rng = np.random.default_rng(seed)
    files_changed = rng.integers(1, 41, ROWS)           # 1 to 40 files
    tests_added = rng.integers(0, 11, ROWS)             # 0 to 10 new tests
    dependency_updates = rng.integers(0, 4, ROWS)       # 0 to 3 NuGet package updates
    hours_since_green = rng.integers(0, 73, ROWS)       # 0 to 72 hours since the last passing build

    # A hidden rule decides how likely a build is to pass. The model never sees it;
    # it has to learn it from the examples. Big changes with package updates are riskier.
    score = (3.0
             - 0.09 * files_changed
             + 0.30 * tests_added
             - 0.80 * dependency_updates
             - 0.035 * hours_since_green
             - 0.03 * files_changed * (dependency_updates > 0))
    chance_to_pass = 1.0 / (1.0 + np.exp(-score))
    passed = (rng.random(ROWS) < chance_to_pass).astype(int)

    return np.column_stack([files_changed, tests_added, dependency_updates,
                            hours_since_green, passed])


def main() -> None:
    rows = make_rows()
    header = "files_changed,tests_added,dependency_updates,hours_since_green,passed"
    np.savetxt(HERE / "build_runs.csv", rows, fmt="%d", delimiter=",", header=header, comments="")
    print(f"Wrote {len(rows)} rows to data/build_runs.csv ({rows[:, -1].mean():.0%} passed)")


if __name__ == "__main__":
    main()
