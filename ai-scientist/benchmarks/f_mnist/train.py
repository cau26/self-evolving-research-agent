"""Reduced Fashion-MNIST baseline.

A small CNN trains for one epoch on a fixed subset so the run stays under
two minutes on CPU. It always writes:

- metrics.json
- loss_curve.png
- predictions.png
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


def _find_project_root() -> Path:
    """Find the repo root even after this file is copied into runs/.

    ``parents[2]`` is correct only for ``benchmarks/f_mnist/train.py``.
    A sandbox copy lives under ``runs/.../train.py``, so walk upward until
    the Fashion-MNIST package is visible.
    """
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "benchmarks" / "f_mnist" / "data_dir.py").is_file():
            return parent
    if len(here.parents) > 2:
        return here.parents[2]
    return here.parent


PROJECT_ROOT = _find_project_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmarks.f_mnist.data_dir import resolve_data_dir
from benchmarks.output_contract import write_run_output

BENCHMARK = "f_mnist"
BASELINE_NAME = "small_cnn_1epoch"
PRIMARY_METRIC = "test_accuracy"
PRIMARY_GOAL = "maximize"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "baseline_out"
# Shared cache. Do not point this at the directory of a copied script:
# SandboxRunner sets FMNIST_DATA_DIR so each iteration reuses one download.
DATA_DIR = resolve_data_dir(Path(__file__))
CLASS_NAMES = [
    "T-shirt",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


class SmallCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def subset_indices(n_total: int, n_keep: int, seed: int) -> list[int]:
    generator = torch.Generator()
    generator.manual_seed(seed)
    perm = torch.randperm(n_total, generator=generator)[:n_keep]
    return perm.tolist()


def save_loss_curve(path: Path, batch_loss: list[float]) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ax.plot(range(1, len(batch_loss) + 1), batch_loss, color="#1f4e79", linewidth=1.4)
    ax.set_xlabel("Training batch")
    ax.set_ylabel("Cross-entropy")
    ax.set_title("Fashion-MNIST — baseline train loss")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_predictions(
    path: Path,
    images: torch.Tensor,
    labels: torch.Tensor,
    preds: torch.Tensor,
) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(8.0, 4.4))
    for ax, image, label, pred in zip(axes.ravel(), images, labels, preds):
        ax.imshow(image.squeeze().numpy(), cmap="gray")
        ok = int(label) == int(pred)
        color = "#1f4e79" if ok else "#c45911"
        ax.set_title(
            f"true {CLASS_NAMES[int(label)]}\npred {CLASS_NAMES[int(pred)]}",
            fontsize=8,
            color=color,
        )
        ax.axis("off")
    fig.suptitle("Fashion-MNIST — baseline predictions")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


@torch.no_grad()
def evaluate(model: SmallCNN, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        loss = F.cross_entropy(logits, labels, reduction="sum")
        total_loss += float(loss)
        correct += int((logits.argmax(dim=1) == labels).sum())
        total += int(labels.shape[0])
    model.train()
    return total_loss / total, correct / total


def train(output_dir: Path, seed: int) -> Path:
    started = time.perf_counter()
    set_seed(seed)
    device = torch.device("cpu")
    torch.set_num_threads(4)

    n_train = 2000
    n_test = 500
    batch_size = 64
    epochs = 1
    lr = 1e-3

    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))]
    )
    train_full = datasets.FashionMNIST(DATA_DIR, train=True, download=True, transform=transform)
    test_full = datasets.FashionMNIST(DATA_DIR, train=False, download=True, transform=transform)
    train_set = Subset(train_full, subset_indices(len(train_full), n_train, seed))
    test_set = Subset(test_full, subset_indices(len(test_full), n_test, seed + 1))
    loader_gen = torch.Generator()
    loader_gen.manual_seed(seed)
    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, generator=loader_gen
    )
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

    model = SmallCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    batch_loss: list[float] = []
    running_sum = 0.0
    seen = 0

    model.train()
    for _ in range(epochs):
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = F.cross_entropy(logits, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            batch_loss.append(float(loss.detach()))
            running_sum += float(loss.detach()) * int(labels.shape[0])
            seen += int(labels.shape[0])

    train_loss = running_sum / seen
    test_loss, test_accuracy = evaluate(model, test_loader, device)

    preview_images, preview_labels = next(iter(DataLoader(test_set, batch_size=8, shuffle=False)))
    model.eval()
    with torch.no_grad():
        preview_preds = model(preview_images.to(device)).argmax(dim=1).cpu()
    # Undo Normalize(0.5, 0.5) for display.
    preview_show = preview_images * 0.5 + 0.5

    output_dir.mkdir(parents=True, exist_ok=True)
    save_loss_curve(output_dir / "loss_curve.png", batch_loss)
    save_predictions(
        output_dir / "predictions.png",
        preview_show,
        preview_labels,
        preview_preds,
    )
    elapsed = time.perf_counter() - started

    config = {
        "seed": seed,
        "device": "cpu",
        "dataset": "FashionMNIST",
        "n_train": n_train,
        "n_test": n_test,
        "batch_size": batch_size,
        "epochs": epochs,
        "lr": lr,
        "normalization": "mean=0.5,std=0.5",
    }
    metrics = {
        "train_loss": train_loss,
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
    }
    return write_run_output(
        output_dir,
        benchmark=BENCHMARK,
        baseline_name=BASELINE_NAME,
        seed=seed,
        primary_metric=PRIMARY_METRIC,
        primary_goal=PRIMARY_GOAL,
        metrics=metrics,
        elapsed_seconds=elapsed,
        config=config,
        artifacts=["loss_curve.png", "predictions.png"],
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the reduced Fashion-MNIST baseline")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Directory for metrics.json and chart images",
    )
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    path = train(args.output_dir, args.seed)
    import json

    data = json.loads(path.read_text(encoding="utf-8"))
    print(f"benchmark={BENCHMARK}")
    print(f"primary_metric={PRIMARY_METRIC}")
    print(f"primary_value={float(data['primary_value']):.6f}")
    print(f"elapsed_seconds={float(data['elapsed_seconds']):.2f}")
    print(f"metrics_json={path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
