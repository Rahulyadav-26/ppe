"""Extract real training history from weights/best.pt into docs/results.csv and docs/results.png."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ppe_detector.config import DEFAULT_WEIGHTS_PATH, PROJECT_ROOT


def main() -> None:
    ckpt = torch.load(str(DEFAULT_WEIGHTS_PATH), map_location="cpu", weights_only=False)
    train_results: dict = ckpt.get("train_results") or {}
    train_metrics: dict = ckpt.get("train_metrics") or {}
    train_args: dict = ckpt.get("train_args") or {}

    if not train_results:
        raise RuntimeError("No embedded train_results found inside weights/best.pt")

    docs_dir = PROJECT_ROOT / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)

    # 1. Write docs/results.csv
    keys = list(train_results.keys())
    n_epochs = len(train_results[keys[0]])
    csv_path = docs_dir / "results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(keys)
        for i in range(n_epochs):
            writer.writerow([train_results[k][i] for k in keys])

    # 2. Plot Ultralytics-style 2x5 training curves in docs/results.png
    plot_cols = [
        ("train/box_loss", "train/box_loss"),
        ("train/cls_loss", "train/cls_loss"),
        ("train/dfl_loss", "train/dfl_loss"),
        ("metrics/precision(B)", "metrics/precision(B)"),
        ("metrics/recall(B)", "metrics/recall(B)"),
        ("val/box_loss", "val/box_loss"),
        ("val/cls_loss", "val/cls_loss"),
        ("val/dfl_loss", "val/dfl_loss"),
        ("metrics/mAP50(B)", "metrics/mAP50(B)"),
        ("metrics/mAP50-95(B)", "metrics/mAP50-95(B)"),
    ]
    epochs = train_results["epoch"]

    fig, axes = plt.subplots(2, 5, figsize=(16, 6.5), dpi=150)
    fig.patch.set_facecolor("#ffffff")
    for ax, (col, title) in zip(axes.flat, plot_cols):
        vals = train_results.get(col, [])
        ax.plot(epochs, vals, marker=".", linewidth=1.8, markersize=4, color="#2563eb", label="results")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.tick_params(labelsize=8)
        if col.startswith("metrics/"):
            ax.set_ylim(0.0, 1.0)

    best_map50 = train_metrics.get("metrics/mAP50(B)", 0.0)
    best_map95 = train_metrics.get("metrics/mAP50-95(B)", 0.0)
    fig.suptitle(
        f"YOLOv8n PPE Training Curves ({train_args.get('name', 'train_mask_colab3')} • "
        f"{n_epochs} epochs • Best mAP@50 = {best_map50:.3f}, mAP@50-95 = {best_map95:.3f})",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    png_path = docs_dir / "results.png"
    plt.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"Saved {csv_path} ({n_epochs} epochs) and {png_path}")


if __name__ == "__main__":
    main()
