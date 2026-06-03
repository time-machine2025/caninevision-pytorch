from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from .utils import load_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot training metrics for README or reports.")
    parser.add_argument("--metrics-json", type=Path, default=Path("outputs/resnet50/metrics.json"))
    parser.add_argument("--output-png", type=Path, default=Path("docs/assets/training_curves.png"))
    parser.add_argument("--title", type=str, default="Training Curves")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = load_json(args.metrics_json)
    history = metrics.get("history", [])
    if not history:
        raise ValueError(f"No history rows found in {args.metrics_json}")

    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    valid_loss = [row["valid_loss"] for row in history]
    train_top1 = [row["train_top1"] for row in history]
    valid_top1 = [row["valid_top1"] for row in history]

    args.output_png.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=160)
    fig.suptitle(args.title)

    axes[0].plot(epochs, train_loss, marker="o", label="train")
    axes[0].plot(epochs, valid_loss, marker="o", label="valid")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross entropy")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(epochs, train_top1, marker="o", label="train")
    axes[1].plot(epochs, valid_top1, marker="o", label="valid")
    axes[1].set_title("Top-1 Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0, 1)
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(args.output_png, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote plot: {args.output_png}")


if __name__ == "__main__":
    main()
