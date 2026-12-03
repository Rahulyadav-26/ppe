"""Benchmark YOLOv8n PPE model latency/FPS and optionally export ONNX."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from ppe_detector.config import DEFAULT_SAMPLE_VIDEO, DEFAULT_WEIGHTS_PATH, DetectorConfig
from ppe_detector.engine import PPEDetector


def benchmark_detector(
    weights: Path,
    imgsz: int,
    runs: int,
    device: str,
) -> dict:
    detector = PPEDetector(
        DetectorConfig(weights_path=weights, imgsz=imgsz, device=device)
    )
    frame = None
    if DEFAULT_SAMPLE_VIDEO.exists():
        cap = cv2.VideoCapture(str(DEFAULT_SAMPLE_VIDEO))
        ok, read_frame = cap.read()
        cap.release()
        if ok:
            frame = read_frame
    if frame is None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    # Warmup
    for _ in range(3):
        detector.analyze_frame(frame, annotate=False)

    latencies_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        detector.analyze_frame(frame, annotate=False)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(latencies_ms)
    mean_ms = float(np.mean(arr))
    return {
        "imgsz": imgsz,
        "device": device,
        "runs": runs,
        "mean_ms": round(mean_ms, 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "fps": round(1000.0 / max(1e-3, mean_ms), 1),
        "diagnostics": detector.get_model_diagnostics(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark YOLOv8n PPE model.")
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS_PATH))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--export-onnx", action="store_true")
    args = parser.parse_args()

    report = benchmark_detector(
        weights=Path(args.weights),
        imgsz=args.imgsz,
        runs=args.runs,
        device=args.device,
    )
    if args.export_onnx:
        from ultralytics import YOLO

        onnx_path = YOLO(args.weights).export(format="onnx", imgsz=args.imgsz)
        report["exported_onnx"] = str(onnx_path)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
