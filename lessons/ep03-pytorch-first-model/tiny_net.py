"""
Ep 3: PyTorch and neural networks, part 1 of the code.

Run it from VS Code, PyCharm or a terminal:
    python tiny_net.py

This file holds the building blocks that train_tiny_net.py uses, and when you
run it, it shows them one at a time, in the order of the video:
  1. Tensors, shapes and the device (CPU or GPU)
  2. Autograd: PyTorch works out the gradient for us
  3. One neuron: weights, bias and an activation
  4. TinyNet: a small network written as an nn.Module
  5. BuildRunsDataset: our CSV file served one example at a time
  6. The most common shape error, and its fix

Everything is printed and also saved to outputs/tiny_net_basics.txt next to this file.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.utils.data import Dataset

HERE = Path(__file__).resolve().parent
DATA_FILE = HERE / "data" / "build_runs.csv"
FEATURES = ["files_changed", "tests_added", "dependency_updates", "hours_since_green"]


def pick_device() -> torch.device:
    """Use an NVIDIA GPU if there is one, then an Apple GPU, otherwise the CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# 4. TinyNet: our first neural network
# ---------------------------------------------------------------------------
class TinyNet(nn.Module):
    """Four numbers about a build in, one score out (a high score means "will pass")."""

    def __init__(self, n_features: int = 4, hidden: int = 16):
        super().__init__()
        self.hidden = nn.Linear(n_features, hidden)   # 16 neurons, each sees all 4 inputs
        self.activation = nn.ReLU()                   # keeps positives, turns negatives into 0
        self.output = nn.Linear(hidden, 1)            # one neuron that combines the 16

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x has shape (batch, 4). The result has shape (batch,): one score per build.
        h = self.activation(self.hidden(x))
        return self.output(h).squeeze(-1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------------------
# 5. Dataset: how PyTorch reads our examples
# ---------------------------------------------------------------------------
def load_build_runs(path: Path = DATA_FILE) -> tuple[torch.Tensor, torch.Tensor]:
    """Read the CSV into two tensors: features (600, 4) and labels (600,)."""
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    rows = [[float(v) for v in line.split(",")] for line in lines[1:]]   # skip the header
    table = torch.tensor(rows)
    return table[:, :4], table[:, 4]


class BuildRunsDataset(Dataset):
    """Gives one (features, label) pair at a time. The DataLoader asks for them in batches."""

    def __init__(self, features: torch.Tensor, labels: torch.Tensor):
        self.features = features
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.features[index], self.labels[index]


# ---------------------------------------------------------------------------
# The demos, shown in the video
# ---------------------------------------------------------------------------
def tensor_demo(out: list[str]) -> None:
    out.append("1. Tensors, shapes and the device")
    build = torch.tensor([12.0, 3.0, 1.0, 20.0])      # one build: 4 numbers
    out.append(f"   one build: {build.tolist()}  shape {tuple(build.shape)}")
    builds = torch.tensor([[12.0, 3.0, 1.0, 20.0],
                           [30.0, 0.0, 2.0, 60.0],
                           [4.0, 6.0, 0.0, 2.0]])     # three builds: a table
    out.append(f"   three builds: shape {tuple(builds.shape)}, dtype {builds.dtype}")
    out.append(f"   column means: {[round(v, 2) for v in builds.mean(dim=0).tolist()]}")
    weights = torch.tensor([[-0.1], [0.3], [-0.8], [-0.03]])
    out.append(f"   (3, 4) @ (4, 1) -> {tuple((builds @ weights).shape)}")
    device = pick_device()
    out.append(f"   device: {device}  (tensors and models must be on the same device)")
    out.append("")


def autograd_demo(out: list[str]) -> None:
    out.append("2. Autograd: PyTorch finds the slope for us")
    # The one-review example from Ep 2: 4 pages took 12 minutes, the model says w * pages.
    w = torch.tensor(1.0, requires_grad=True)
    loss = (w * 4.0 - 12.0) ** 2
    loss.backward()
    out.append(f"   w = 1.0, loss = {loss.item():.1f}, gradient = {w.grad.item():.1f}  (Ep 2 by hand: -64)")
    loss = (w * 4.0 - 12.0) ** 2
    loss.backward()
    out.append(f"   backward() again without zeroing: gradient = {w.grad.item():.1f}  (added up!)")
    w.grad.zero_()
    out.append(f"   after w.grad.zero_(): gradient = {w.grad.item():.1f}")
    out.append("")


def neuron_demo(out: list[str]) -> None:
    out.append("3. One neuron: weights, bias, activation")
    x = torch.tensor([4.0, 5.0, 0.0, 6.0])            # files, tests, package updates, hours
    weights = torch.tensor([-0.1, 0.3, -0.8, -0.03])  # chosen by hand for this demo
    bias = torch.tensor(1.5)
    z = (x * weights).sum() + bias
    out.append(f"   z = weights . x + bias = {z.item():.2f}")
    out.append(f"   ReLU(z) = {torch.relu(z).item():.2f}   sigmoid(z) = {torch.sigmoid(z).item():.4f}")
    out.append(f"   ReLU(-2.0) = {torch.relu(torch.tensor(-2.0)).item():.1f}")
    out.append("")


def model_demo(out: list[str]) -> None:
    out.append("4. TinyNet as an nn.Module")
    torch.manual_seed(0)
    model = TinyNet()
    for name, p in model.named_parameters():
        n = p.numel()
        out.append(f"   {name:<14} shape {str(tuple(p.shape)):<8} {n:>2} learnable value{'s' if n != 1 else ''}")
    out.append(f"   total parameters: {count_parameters(model)}")
    scores = model(torch.tensor([[12.0, 3.0, 1.0, 20.0], [30.0, 0.0, 2.0, 60.0]]))
    out.append(f"   untrained scores for 2 builds: shape {tuple(scores.shape)}")
    out.append("")


def dataset_demo(out: list[str]) -> None:
    out.append("5. Dataset")
    features, labels = load_build_runs()
    ds = BuildRunsDataset(features, labels)
    x, y = ds[0]
    out.append(f"   {len(ds)} builds, features {tuple(features.shape)}, labels {tuple(labels.shape)}")
    out.append(f"   first build: {x.tolist()} -> passed = {int(y.item())}")
    out.append(f"   share that passed: {labels.mean().item():.0%}")
    out.append("")


def shape_error_demo(out: list[str]) -> None:
    out.append("6. The most common shape error")
    loss_fn = nn.BCEWithLogitsLoss()
    scores = torch.zeros(4, 1)                 # forgot .squeeze(-1): shape (4, 1)
    labels = torch.tensor([1.0, 0.0, 1.0, 1.0])
    try:
        loss_fn(scores, labels)
    except ValueError as error:
        out.append(f"   ValueError: {error}")
    fixed = loss_fn(scores.squeeze(-1), labels)
    out.append(f"   fixed with .squeeze(-1): loss = {fixed.item():.4f}")
    out.append("")


def main() -> list[str]:
    out = ["Ep 3: PyTorch building blocks", f"PyTorch {torch.__version__}", ""]
    tensor_demo(out)
    autograd_demo(out)
    neuron_demo(out)
    model_demo(out)
    dataset_demo(out)
    shape_error_demo(out)
    text = "\n".join(out)
    print(text)
    (HERE / "outputs").mkdir(exist_ok=True)
    (HERE / "outputs" / "tiny_net_basics.txt").write_text(text + "\n", encoding="utf-8")
    print("Saved outputs/tiny_net_basics.txt")
    return out


if __name__ == "__main__":
    main()
