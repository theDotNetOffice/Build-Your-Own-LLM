# Ep 1: What We Build and How LLMs Really Work

**Hardware tag: CPU.** Any laptop works. No GPU memory needed. About 10 GB of free disk is needed for the whole course (Ep 1 itself uses under 10 MB once the packages are installed). Running the check takes a few seconds; no training in this lesson.

## What this lesson's code does

`check_env.py` checks that your computer is ready for the course:

1. Python version (3.12 or newer)
2. Each course package against the pinned version in `requirements.txt`
3. PyTorch and the device it will use: NVIDIA GPU (CUDA), Apple GPU (MPS) or CPU
4. A small maths test on that device: a matrix multiply that must match the CPU answer, and one gradient that must be exactly right
5. Free disk space

It then says which hardware tags (CPU, Colab, GPU16) your machine is ready for, prints a report and saves it to `outputs/env_report.txt` and `outputs/env_report.json`.

## How to run it

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
python check_env.py
pytest
```

In VS Code or PyCharm, open the folder, select the `.venv` interpreter and run `check_env.py`.

Result meanings:

- **READY**: everything matches.
- **READY WITH WARNINGS**: Python, PyTorch and the maths test passed, but a package version is different or missing, or disk space is low. Run `pip install -r requirements.txt` again.
- **NOT READY** (exit code 1): Python is too old, PyTorch is missing or the maths test failed.

See `expected-output.md` for real output.

## Files

| File | What it is |
|---|---|
| `check_env.py` | The environment check |
| `tests/test_ep01_check_env.py` | Tests for it (run `pytest`) |
| `expected-output.md` | Real output from a run |
| `quiz.md`, `quiz-answers.md` | Lesson quiz and answer key |
