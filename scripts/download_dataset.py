"""Download a ready-made Roboflow Universe PPE dataset in YOLOv8 format and optionally cap to 800-1000 images."""

from __future__ import annotations

import argparse
import os
import random
import shutil
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml

from ppe_detector.config import PROJECT_ROOT


def _subset_split(
    src_split: Path,
    dst_split: Path,
    target_count: int,
    rng: random.Random,
) -> int:
    src_imgs = src_split / "images"
    src_lbls = src_split / "labels"
    if not src_imgs.exists():
        return 0

    all_images = sorted(
        p for p in src_imgs.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    if target_count > 0 and len(all_images) > target_count:
        selected = rng.sample(all_images, target_count)
    else:
        selected = all_images

    dst_imgs = dst_split / "images"
    dst_lbls = dst_split / "labels"
    dst_imgs.mkdir(parents=True, exist_ok=True)
    dst_lbls.mkdir(parents=True, exist_ok=True)

    for img_path in selected:
        shutil.copy2(img_path, dst_imgs / img_path.name)
        lbl_path = src_lbls / f"{img_path.stem}.txt"
        if lbl_path.exists():
            shutil.copy2(lbl_path, dst_lbls / lbl_path.name)

    return len(selected)


def create_balanced_subset(
    dataset_dir: Path,
    subset_dir: Path,
    max_images: int = 900,
    seed: int = 42,
) -> Path:
    """Create a smaller 800-1000 image YOLO dataset preserving split ratios and data.yaml."""
    data_yaml_path = dataset_dir / "data.yaml"
    if not data_yaml_path.exists():
        raise FileNotFoundError(f"Expected data.yaml at {data_yaml_path}")

    with data_yaml_path.open("r", encoding="utf-8") as f:
        meta = yaml.safe_load(f)

    if subset_dir.exists():
        shutil.rmtree(subset_dir)
    subset_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    split_ratios = {"train": 0.82, "valid": 0.11, "test": 0.07}
    counts: dict[str, int] = {}
    for split, ratio in split_ratios.items():
        src_split = dataset_dir / split
        if src_split.exists():
            target_n = max(1, int(round(max_images * ratio)))
            counts[split] = _subset_split(src_split, subset_dir / split, target_n, rng)

    updated_meta = {
        "path": str(subset_dir.resolve()),
        "train": "train/images",
        "val": "valid/images" if (subset_dir / "valid").exists() else "train/images",
        "test": "test/images" if (subset_dir / "test").exists() else "valid/images",
        "nc": meta.get("nc"),
        "names": meta.get("names"),
    }
    out_yaml = subset_dir / "data.yaml"
    with out_yaml.open("w", encoding="utf-8") as f:
        yaml.safe_dump(updated_meta, f, sort_keys=False)

    print(f"Created {sum(counts.values())}-image subset at {subset_dir}: {counts}")
    return out_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download Roboflow Universe Construction Site Safety PPE dataset (YOLOv8 format)."
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("ROBOFLOW_API_KEY", ""),
        help="Roboflow API key (or set ROBOFLOW_API_KEY env var).",
    )
    parser.add_argument("--workspace", default="roboflow-universe-projects")
    parser.add_argument("--project", default="construction-site-safety")
    parser.add_argument("--version", type=int, default=28)
    parser.add_argument(
        "--source-zip",
        default="",
        help="Optional local YOLOv8 zip exported manually from Roboflow Universe.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "datasets" / "ppe_roboflow"),
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=900,
        help="Subset dataset to N images (800-1000 recommended; 0 keeps full dataset).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    raw_dir = out_dir / "raw"

    if args.source_zip:
        zip_path = Path(args.source_zip)
        if not zip_path.exists():
            raise FileNotFoundError(f"Zip file not found: {zip_path}")
        if raw_dir.exists():
            shutil.rmtree(raw_dir)
        raw_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(raw_dir)
        print(f"Extracted {zip_path} to {raw_dir}")
    else:
        if not args.api_key:
            raise SystemExit(
                "Missing Roboflow API key.\n"
                "Get a free key from https://app.roboflow.com/settings/api and run:\n"
                "  ROBOFLOW_API_KEY=your_key python scripts/download_dataset.py\n"
                "Or download YOLOv8 zip from Roboflow Universe in your browser and pass --source-zip path/to/file.zip"
            )
        from roboflow import Roboflow

        rf = Roboflow(api_key=args.api_key)
        project = rf.workspace(args.workspace).project(args.project)
        dataset = project.version(args.version).download("yolov8", location=str(raw_dir))
        raw_dir = Path(dataset.location)
        print(f"Downloaded Roboflow dataset to {raw_dir}")

    if args.max_images > 0:
        subset_dir = out_dir / f"subset_{args.max_images}"
        yaml_path = create_balanced_subset(raw_dir, subset_dir, max_images=args.max_images)
    else:
        yaml_path = raw_dir / "data.yaml"

    print(f"Ready for training! Use --data {yaml_path}")


if __name__ == "__main__":
    main()
