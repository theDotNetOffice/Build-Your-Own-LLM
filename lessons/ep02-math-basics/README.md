# Ep 2: The Maths Behind LLMs (Only What You Need)

**Hardware tag: CPU.** Any laptop works. No GPU memory needed. Disk: under 1 MB for this lesson once the course packages are installed. Run time: about one second; no real training in this lesson.

## What this lesson's code does

`math_basics.py` runs seven small demos, in the same order as the video:

1. **Dot product** as a similarity score between hand-made word vectors (`compile`, `build`, `deploy`, `lunch`), plus cosine similarity
2. **Matrix multiply** as many dot products at once, written with loops and then with `@`, and checked to give the same table
3. **Shapes**: the `(2, 4) @ (2, 4)` error and the fix with a transpose
4. **Softmax**: next-token scores for "The build failed because the" turned into probabilities, and why we subtract the largest score first
5. **Cross-entropy loss** for each possible correct token
6. **The gradient as a slope**, checked against a measured slope, then five steps of **gradient descent by hand** (one report: 4 pages, 12 minutes)
7. **Gradient descent in NumPy** on six reports (it finds the same line as the exact least-squares answer, and blows up with a learning rate that is too big), then a **tiny next-token model** trained with softmax, cross-entropy and gradient descent

Only NumPy and Matplotlib are used. No random numbers are used, so every run prints exactly the same numbers.

The results are printed and also saved next to the script:

- `outputs/math_basics_report.txt`: the printed report
- `outputs/math_basics_results.json`: every number, for other scripts and tests
- `outputs/loss_curves.png`: the two loss curves from step 7

## How to run it

From the course folder, with the course virtual environment active (see Ep 1):

```bash
pip install -r requirements.txt
python math_basics.py
pytest
```

In VS Code or PyCharm, open the folder, select the `.venv` interpreter and run `math_basics.py`.

See `expected-output.md` for real output.

## Files

| File | What it is |
|---|---|
| `math_basics.py` | The seven demos |
| `tests/test_ep02_math_basics.py` | Tests for it (run `pytest`) |
| `expected-output.md` | Real output from a run |
| `quiz.md`, `quiz-answers.md` | Lesson quiz and answer key |
