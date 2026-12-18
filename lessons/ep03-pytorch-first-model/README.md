# Ep 3: PyTorch and Neural Networks: Train Your First Model

**Hardware tag: CPU.** Any laptop works; a GPU is used automatically if you have one, but it is not needed. GPU memory: none needed. Disk: under 1 MB for this lesson once the course packages are installed (PyTorch itself is the big install from Ep 1). Run time: about 2 seconds for `tiny_net.py` and about 5 seconds for `train_tiny_net.py` on a laptop CPU.

## What this lesson's code does

We train our first real neural network with PyTorch. The task: given four numbers about a CI build of a .NET project, predict whether the build will pass.

`tiny_net.py` holds the building blocks, and running it shows each one:

1. **Tensors, shapes and the device**: one build as a tensor of shape (4,), three builds as (3, 4), and how PyTorch picks CPU or GPU
2. **Autograd**: PyTorch finds the same gradient (-64) that we worked out by hand in Ep 2, and why gradients must be zeroed
3. **One neuron**: weights, bias, and the ReLU and sigmoid activations
4. **`TinyNet`**: a small network written as an `nn.Module` (4 inputs, 16 hidden neurons, 1 output, 97 parameters)
5. **`BuildRunsDataset`**: the CSV file served one example at a time
6. **The most common shape error** with `BCEWithLogitsLoss`, and the fix

`train_tiny_net.py` trains it:

1. Splits the 600 builds into train, validation and test sets (420 / 90 / 90)
2. Scales the features using the training set only
3. Trains with a `DataLoader`, `BCEWithLogitsLoss` and `AdamW`, and keeps the weights from the epoch with the lowest validation loss
4. Overfits on purpose: a big network trained on only 40 builds
5. Checks the test set once, at the end
6. Saves the model, loads it into a fresh `TinyNet` and predicts two new builds

## The data

`data/build_runs.csv` has 600 made-up CI build records, invented for this course (no real company's data). Each row is one build: `files_changed`, `tests_added`, `dependency_updates` (package updates), `hours_since_green` (hours since the last passing build) and `passed` (1 or 0). `data/make_build_runs.py` shows exactly how the file was made; you do not need to run it.

## How to run it

From this folder, with the course virtual environment active (see Ep 1):

```bash
pip install -r requirements.txt
python tiny_net.py
python train_tiny_net.py
pytest
```

In VS Code or PyCharm, open the folder, select the `.venv` interpreter and run `tiny_net.py`, then `train_tiny_net.py`.

Results are printed and also saved in `outputs/`: `tiny_net_basics.txt`, `training_report.txt`, `training_results.json`, `loss_curves.png` and `tiny_net.pt`. See `expected-output.md` for real output.

## Files

| File | What it is |
|---|---|
| `tiny_net.py` | Tensors, autograd, one neuron, `TinyNet`, `BuildRunsDataset` and their demos |
| `train_tiny_net.py` | Split, scale, training loop, overfitting demo, test, save and load |
| `data/build_runs.csv` | 600 made-up build records |
| `data/make_build_runs.py` | How the CSV was made |
| `tests/test_ep03_tiny_net.py` | Tests (run `pytest`) |
| `expected-output.md` | Real output from a run |
| `quiz.md`, `quiz-answers.md` | Lesson quiz and answer key |
