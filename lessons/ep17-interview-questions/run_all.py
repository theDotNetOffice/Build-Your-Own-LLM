"""
Ep 17: run all 15 interview demos in order (about 5 minutes on a laptop CPU, most of it Q5, Q6 and Q8).

    python run_all.py            all 15
    python run_all.py 3 12 14    only these questions

Each demo also runs on its own (python interview_demos/q07_temperature_and_top_p.py) and writes its
report to outputs/. This script adds outputs/ep17_summary.txt: every question with its one-line answer.
"""

from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEMOS = sorted((HERE / "interview_demos").glob("q[0-9][0-9]_*.py"))


def load(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(picked: list[int]) -> None:
    summary = ["Ep 17: LLM interview questions, answered live with code", ""]
    started = time.perf_counter()
    for path in DEMOS:
        number = int(path.stem[1:3])
        if picked and number not in picked:
            continue
        module = load(path)
        print("=" * 100)
        module.main()
        summary += [f"Q{number}. {module.QUESTION}", f"   {module.ONE_LINE}", ""]
    summary.append(f"(all done in {time.perf_counter() - started:.0f} s)")
    out = HERE / "outputs" / "ep17_summary.txt"
    out.write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("=" * 100)
    print("\n".join(summary))
    print(f"saved outputs/{out.name}")


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]])
