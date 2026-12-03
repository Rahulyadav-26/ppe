"""CLI demo runner for YOLOv8n PPE detection on construction videos, images, or webcam."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from ppe_detector.config import DEFAULT_SAMPLE_VIDEO, DEFAULT_WEIGHTS_PATH, DetectorConfig
from ppe_detector.engine import PPEDetector
from ppe_detector.video import process_video_file, run_webcam_loop

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run YOLOv8n PPE detection (person, helmet, safety vest) with OpenCV."
    )
    parser.add_argument(
        "--source",
        default=str(DEFAULT_SAMPLE_VIDEO),
        help="Path to video/image file, or webcam index (e.g. '0').",
    )
    parser.add_argument(
        "--weights",
        default=str(DEFAULT_WEIGHTS_PATH),
        help="Path to trained YOLOv8n weights (.pt).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output path for annotated image/video (defaults to outputs/demo_output.mp4 for files; omitted for live webcam unless specified).",
    )
    parser.add_argument("--conf", type=float, default=0.30, help="Confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO input size.")
    parser.add_argument("--device", default="cpu", help="Inference device ('cpu', '0', etc.).")
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Process every N-th frame for faster video demo on CPU.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display annotated frames in an OpenCV window.",
    )
    parser.add_argument(
        "--no-vest-check",
        action="store_true",
        help="Only check helmet compliance (skip safety vest check).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = DetectorConfig(
        weights_path=Path(args.weights),
        conf_threshold=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        check_vest=not args.no_vest_check,
    )
    detector = PPEDetector(cfg)

    if args.source.isdigit():
        run_webcam_loop(detector, camera_index=int(args.source), output_path=args.output)
        return

    output_target = args.output or "outputs/demo_output.mp4"
    src = Path(args.source)
    if not src.exists():
        raise FileNotFoundError(f"Source file not found: {src}")

    if src.suffix.lower() in IMAGE_EXTENSIONS:
        img = cv2.imread(str(src))
        if img is None:
            raise ValueError(f"Could not decode image: {src}")
        annotated, analysis = detector.analyze_frame(img, annotate=True)
        out = Path(output_target)
        if out.suffix.lower() not in IMAGE_EXTENSIONS:
            out = out.with_suffix(".jpg")
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), annotated)
        print(json.dumps(detector.to_summary_dict(analysis), indent=2))
        print(f"Saved annotated image to: {out}")
        if args.show:
            cv2.imshow("PPE Detection - Image", annotated)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return

    summary = process_video_file(
        detector=detector,
        input_path=src,
        output_path=output_target,
        frame_stride=args.stride,
        show_window=args.show,
    )
    print(json.dumps(summary.to_dict(), indent=2))
    print(f"Saved annotated video to: {summary.output_path}")


if __name__ == "__main__":
    main()
