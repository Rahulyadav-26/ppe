"""Benchmark YOLOv8n PPE model latency/FPS and compare PyTorch (.pt) vs ONNX (.onnx)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from ppe_detector.config import (
    DEFAULT_ONNX_PATH,
    DEFAULT_SAMPLE_VIDEO,
    DEFAULT_WEIGHTS_PATH,
    DetectorConfig,
)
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
        "weights": str(weights),
        "format": "ONNX" if weights.suffix.lower() == ".onnx" else "PyTorch (.pt)",
        "size_mb": round(weights.stat().st_size / (1024 * 1024), 2),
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
    parser = argparse.ArgumentParser(description="Benchmark YOLOv8n PPE (.pt / .onnx) model.")
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS_PATH))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--export-onnx", action="store_true")
    parser.add_argument("--compare-onnx", action="store_true")
    args = parser.parse_args()

    weights_path = Path(args.weights)
    report: dict = {}

    if args.export_onnx or args.compare_onnx:
        from ultralytics import YOLO

        onnx_target = DEFAULT_ONNX_PATH if weights_path == DEFAULT_WEIGHTS_PATH else weights_path.with_suffix(".onnx")
        if args.export_onnx or not onnx_target.exists():
            exported = Path(YOLO(str(weights_path)).export(format="onnx", imgsz=args.imgsz))
            if exported.resolve() != onnx_target.resolve():
                onnx_target.write_bytes(exported.read_bytes())
        report["exported_onnx"] = str(onnx_target)

    pt_res = benchmark_detector(
        weights=weights_path,
        imgsz=args.imgsz,
        runs=args.runs,
        device=args.device,
    )
    if args.compare_onnx:
        onnx_target = Path(report["exported_onnx"])
        onnx_res = benchmark_detector(
            weights=onnx_target,
            imgsz=args.imgsz,
            runs=args.runs,
            device=args.device,
        )
        speedup = round(onnx_res["fps"] / max(0.1, pt_res["fps"]), 2)
        report["comparison"] = {
            "pytorch": pt_res,
            "onnx": onnx_res,
            "fps_speedup_x": speedup,
        }
    else:
        report.update(pt_res)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
