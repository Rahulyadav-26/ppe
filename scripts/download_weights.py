"""Download open-source pretrained YOLOv8n PPE weights from Hugging Face Hub."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from huggingface_hub import hf_hub_download

from ppe_detector.config import (
    DEFAULT_HF_FILENAME,
    DEFAULT_HF_REPO_ID,
    DEFAULT_WEIGHTS_PATH,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download pretrained YOLOv8n PPE detection weights."
    )
    parser.add_argument("--repo-id", default=DEFAULT_HF_REPO_ID)
    parser.add_argument("--filename", default=DEFAULT_HF_FILENAME)
    parser.add_argument("--output", default=str(DEFAULT_WEIGHTS_PATH))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    out_path = Path(args.output)
    if out_path.exists() and not args.force:
        print(f"Weights already exist at {out_path} ({out_path.stat().st_size / 1e6:.2f} MB).")
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cached_path = hf_hub_download(repo_id=args.repo_id, filename=args.filename)
    shutil.copy2(cached_path, out_path)
    print(f"Saved YOLOv8n PPE weights to {out_path} ({out_path.stat().st_size / 1e6:.2f} MB).")


if __name__ == "__main__":
    main()
