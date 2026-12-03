"""Train YOLOv8n on a YOLO-format PPE dataset (local or Colab GPU)."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ultralytics import YOLO

from ppe_detector.config import DEFAULT_WEIGHTS_PATH, PROJECT_ROOT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv8n on a PPE dataset.")
    parser.add_argument(
        "--data",
        required=True,
        help="Path to Roboflow/YOLO data.yaml file.",
    )
    parser.add_argument("--epochs", type=int, default=40, help="Training epochs (30-50 recommended).")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size.")
    parser.add_argument("--device", default="0", help="Training device ('0' for Colab GPU, 'cpu' for CPU).")
    parser.add_argument("--project", default=str(PROJECT_ROOT / "runs" / "ppe"))
    parser.add_argument("--name", default="yolov8n_ppe")
    parser.add_argument(
        "--export-weights",
        default=str(DEFAULT_WEIGHTS_PATH),
        help="Copy best.pt here after training.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_yaml = Path(args.data)
    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")

    model = YOLO("yolov8n.pt")
    results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        exist_ok=True,
        patience=15,
    )

    save_dir = Path(results.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    if best_pt.exists():
        target = Path(args.export_weights)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_pt, target)
        print(f"Copied trained best.pt to: {target}")
    else:
        print(f"Training completed. Check weights under: {save_dir / 'weights'}")


if __name__ == "__main__":
    main()
