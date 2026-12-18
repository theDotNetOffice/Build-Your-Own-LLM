"""
Ep 3: train your first model with PyTorch.

Run it from VS Code, PyCharm or a terminal (takes a few seconds on any laptop):
    python train_tiny_net.py

What it does, in the order of the video:
  1. Loads 600 made-up CI build records (data/build_runs.csv)
  2. Splits them into train, validation and test sets (420 / 90 / 90)
  3. Scales the features using the training set only
  4. Trains TinyNet with a DataLoader, BCEWithLogitsLoss and AdamW,
     and keeps the weights from the epoch with the lowest validation loss
  5. Shows overfitting on purpose: a big network on only 40 builds
  6. Checks the test set once, at the very end
  7. Saves the model, loads it back and predicts two new builds

Results are printed and also saved next to this file:
  outputs/training_report.txt, outputs/training_results.json,
  outputs/loss_curves.png and outputs/tiny_net.pt (the saved model)
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from tiny_net import FEATURES, BuildRunsDataset, TinyNet, count_parameters, load_build_runs, pick_device

HERE = Path(__file__).resolve().parent
OUTPUTS = HERE / "outputs"
SEED = 7

# Two builds the model has never seen: a small careful change, and a big risky one.
NEW_BUILDS = [[3.0, 4.0, 0.0, 2.0],      # 3 files, 4 new tests, no package updates, 2 h since green
              [35.0, 0.0, 2.0, 48.0]]    # 35 files, no tests, 2 package updates, 48 h since green


def split_data(features: torch.Tensor, labels: torch.Tensor, seed: int = SEED):
    """Shuffle once with a fixed seed, then cut into 70% train, 15% validation, 15% test."""
    order = torch.randperm(len(labels), generator=torch.Generator().manual_seed(seed))
    n_train, n_val = int(0.70 * len(order)), int(0.15 * len(order))
    parts = {"train": order[:n_train],
             "val": order[n_train:n_train + n_val],
             "test": order[n_train + n_val:]}
    return {name: (features[idx], labels[idx]) for name, idx in parts.items()}


def evaluate(model: nn.Module, features: torch.Tensor, labels: torch.Tensor, device) -> tuple[float, float]:
    """Loss and accuracy on a whole set, with no gradients and no training."""
    model.eval()
    with torch.no_grad():
        scores = model(features.to(device))
        loss = nn.functional.binary_cross_entropy_with_logits(scores, labels.to(device))
        accuracy = ((scores > 0).float() == labels.to(device)).float().mean()
    return loss.item(), accuracy.item()


def train(model: nn.Module, train_set, val_set, epochs: int, lr: float, device,
          weight_decay: float = 0.01, batch_size: int = 32):
    """The training loop. Returns the loss history and the best weights (lowest validation loss)."""
    loader = DataLoader(BuildRunsDataset(*train_set), batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED))
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    model.to(device)
    history = {"train_loss": [], "val_loss": []}
    best = {"val_loss": float("inf"), "epoch": 0, "state": None}

    for epoch in range(1, epochs + 1):
        model.train()
        total, count = 0.0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            scores = model(x)               # 1. forward: make a guess
            loss = loss_fn(scores, y)       # 2. measure how wrong it is
            optimizer.zero_grad()           # 3. clear old gradients
            loss.backward()                 # 4. autograd finds every gradient
            optimizer.step()                # 5. AdamW nudges every weight
            total += loss.item() * len(y)
            count += len(y)
        val_loss, _ = evaluate(model, *val_set, device)
        history["train_loss"].append(total / count)
        history["val_loss"].append(val_loss)
        if val_loss < best["val_loss"]:
            best = {"val_loss": val_loss, "epoch": epoch, "state": copy.deepcopy(model.state_dict())}
    return history, best


def save_model(model: TinyNet, mean: torch.Tensor, std: torch.Tensor, path: Path) -> None:
    """Save the weights plus everything needed to use them later (the scaling numbers)."""
    torch.save({"model_state": model.state_dict(), "hidden": model.hidden.out_features,
                "mean": mean, "std": std, "features": FEATURES}, path)


def load_model(path: Path) -> tuple[TinyNet, torch.Tensor, torch.Tensor]:
    checkpoint = torch.load(path, map_location="cpu")
    model = TinyNet(hidden=checkpoint["hidden"])
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint["mean"], checkpoint["std"]


def plot_curves(main_history: dict, best_epoch: int, overfit_history: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, history, title in [(axes[0], main_history, "TinyNet, 420 builds (good fit)"),
                               (axes[1], overfit_history, "Big network, 40 builds (overfitting)")]:
        epochs = range(1, len(history["train_loss"]) + 1)
        ax.plot(epochs, history["train_loss"], label="train loss")
        ax.plot(epochs, history["val_loss"], label="validation loss")
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss")
        ax.legend()
    axes[0].axvline(best_epoch, color="gray", linestyle="--", linewidth=1)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run(epochs: int = 60, overfit_epochs: int = 400, save_files: bool = True) -> tuple[dict, list[str]]:
    torch.manual_seed(SEED)
    device = pick_device()
    out = [f"Ep 3: train TinyNet   (PyTorch {torch.__version__}, device: {device})", ""]

    # 1-2. Load and split
    features, labels = load_build_runs()
    sets = split_data(features, labels)
    out.append("1. Data")
    for name, (x, y) in sets.items():
        out.append(f"   {name:<5} {len(y):>3} builds, {y.mean().item():.0%} passed")
    out.append("")

    # 3. Scale with the training set's numbers only, so no test information leaks in
    mean, std = sets["train"][0].mean(dim=0), sets["train"][0].std(dim=0)
    scaled = {name: ((x - mean) / std, y) for name, (x, y) in sets.items()}
    out.append("2. Scaling (from the training set only)")
    out.append(f"   mean {[round(v, 2) for v in mean.tolist()]}")
    out.append(f"   std  {[round(v, 2) for v in std.tolist()]}")
    out.append("")

    # 4. Train TinyNet
    model = TinyNet(hidden=16)
    history, best = train(model, scaled["train"], scaled["val"], epochs=epochs, lr=0.003, device=device)
    out.append(f"3. Training TinyNet ({count_parameters(model)} parameters, AdamW, lr 0.003, batch 32)")
    for epoch in sorted({1, 5, 10, 20, 40, epochs}):
        if epoch <= epochs:
            out.append(f"   epoch {epoch:>3}: train loss {history['train_loss'][epoch - 1]:.4f}"
                       f"   val loss {history['val_loss'][epoch - 1]:.4f}")
    out.append(f"   best validation loss {best['val_loss']:.4f} at epoch {best['epoch']} -> keep those weights")
    model.load_state_dict(best["state"])
    out.append("")

    # 5. Overfitting on purpose: a big network, only 40 training builds, no weight decay
    torch.manual_seed(SEED)
    big = TinyNet(hidden=256)
    small_train = (scaled["train"][0][:40], scaled["train"][1][:40])
    over_history, over_best = train(big, small_train, scaled["val"], epochs=overfit_epochs,
                                    lr=0.01, device=device, weight_decay=0.0, batch_size=8)
    out.append(f"4. Overfitting on purpose ({count_parameters(big)} parameters, only 40 builds)")
    for epoch in sorted({1, over_best["epoch"], 50, 100, 200, overfit_epochs}):
        if epoch <= overfit_epochs:
            out.append(f"   epoch {epoch:>3}: train loss {over_history['train_loss'][epoch - 1]:.4f}"
                       f"   val loss {over_history['val_loss'][epoch - 1]:.4f}")
    over_train_acc = evaluate(big, *small_train, device)[1]
    over_val_acc = evaluate(big, *scaled["val"], device)[1]
    out.append(f"   lowest val loss at epoch {over_best['epoch']}; after that, train loss keeps falling"
               " while val loss climbs")
    out.append(f"   after epoch {overfit_epochs}: train accuracy {over_train_acc:.1%},"
               f" validation accuracy {over_val_acc:.1%} (it memorised the 40 builds)")
    out.append("")

    # 6. The test set, used once
    test_loss, test_acc = evaluate(model, *scaled["test"], device)
    always_fail = 1.0 - scaled["test"][1].mean().item()
    out.append("5. Test set (used once, at the end)")
    out.append(f"   TinyNet: loss {test_loss:.4f}, accuracy {test_acc:.1%}")
    out.append(f"   always guessing \"fail\": accuracy {always_fail:.1%}")
    out.append("")

    # 7. Save, load into a fresh model, predict new builds
    OUTPUTS.mkdir(exist_ok=True)
    model_path = OUTPUTS / "tiny_net.pt"
    model.to("cpu")
    save_model(model, mean, std, model_path)
    loaded, loaded_mean, loaded_std = load_model(model_path)
    new = (torch.tensor(NEW_BUILDS) - loaded_mean) / loaded_std
    with torch.no_grad():
        chances = torch.sigmoid(loaded(new))
        same = torch.equal(loaded(new), model(new))
    out.append(f"6. Saved to outputs/tiny_net.pt ({model_path.stat().st_size / 1024:.1f} KB), loaded back,"
               f" same answers: {same}")
    for build, chance in zip(NEW_BUILDS, chances.tolist()):
        out.append(f"   {build} -> {chance:.0%} chance to pass")

    results = {
        "device": str(device),
        "split_sizes": {name: len(y) for name, (_, y) in sets.items()},
        "train_mean": mean.tolist(), "train_std": std.tolist(),
        "tinynet_parameters": count_parameters(model),
        "history": history, "best_epoch": best["epoch"], "best_val_loss": best["val_loss"],
        "overfit_parameters": count_parameters(big),
        "overfit_history": over_history, "overfit_best_epoch": over_best["epoch"],
        "overfit_train_accuracy": over_train_acc, "overfit_val_accuracy": over_val_acc,
        "test_loss": test_loss, "test_accuracy": test_acc, "always_fail_accuracy": always_fail,
        "new_builds": NEW_BUILDS, "new_build_pass_chance": chances.tolist(), "reload_matches": same,
    }

    if save_files:
        text = "\n".join(out)
        (OUTPUTS / "training_report.txt").write_text(text + "\n", encoding="utf-8")
        (OUTPUTS / "training_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        plot_curves(history, best["epoch"], over_history, OUTPUTS / "loss_curves.png")
        out.append("")
        out.append("Saved outputs/training_report.txt, outputs/training_results.json, outputs/loss_curves.png")
    return results, out


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TinyNet on the build records")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--overfit-epochs", type=int, default=400)
    args = parser.parse_args()
    _, out = run(epochs=args.epochs, overfit_epochs=args.overfit_epochs)
    print("\n".join(out))


if __name__ == "__main__":
    main()
