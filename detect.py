"""CLI runner for YOLOv8n PPE detection on RTSP CCTV streams, videos, images, or webcams."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from ppe_detector.alerts import AlertDispatcher
from ppe_detector.config import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_SAMPLE_VIDEO,
    DetectorConfig,
)
from ppe_detector.counting import PRESET_LINES, LineCounter
from ppe_detector.engine import PPEDetector
from ppe_detector.video import (
    is_network_stream,
    process_video_file,
    run_live_stream_loop,
)
from ppe_detector.zones import PRESET_ZONES

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run PPE Guard AI (YOLOv8n + ByteTrack + Zones + Line Counting) on CCTV/RTSP, video, image, or webcam."
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to central config.yaml.",
    )
    parser.add_argument(
        "--source",
        default=str(DEFAULT_SAMPLE_VIDEO),
        help="Path to video/image, webcam index (e.g. '0'), or RTSP URL ('rtsp://...').",
    )
    parser.add_argument("--weights", default=None, help="Override model weights (.pt or .onnx).")
    parser.add_argument("--output", default=None, help="Output path for annotated image/video.")
    parser.add_argument("--conf", type=float, default=None, help="Confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=None, help="YOLO input size.")
    parser.add_argument("--device", default=None, help="Inference device ('cpu', '0', etc.).")
    parser.add_argument(
        "--tracker",
        choices=["bytetrack", "custom_iou"],
        default=None,
        help="Tracking backend.",
    )
    parser.add_argument("--stride", type=int, default=1, help="Frame-skip stride (1 = all frames).")
    parser.add_argument(
        "--zone",
        choices=["none", "center", "left", "right"],
        default=None,
        help="Safety zone preset.",
    )
    parser.add_argument("--zone-only", action="store_true", help="Alert only inside Safety Zone.")
    parser.add_argument(
        "--loitering-sec",
        type=float,
        default=None,
        help="Seconds in zone before triggering LOITERING alert.",
    )
    parser.add_argument(
        "--count-line",
        choices=["none", "vertical_center", "horizontal_mid"],
        default=None,
        help="Enable virtual tripwire people counting line.",
    )
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after N frames.")
    parser.add_argument("--show", action="store_true", help="Display annotated OpenCV window.")
    parser.add_argument("--no-vest-check", action="store_true", help="Skip safety vest check.")
    parser.add_argument(
        "--notify",
        action="store_true",
        help="Send external alerts (Telegram/Webhook/Email) using .env credentials.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = DetectorConfig.from_yaml(args.config)
    if args.weights:
        cfg.weights_path = Path(args.weights)
    if args.conf is not None:
        cfg.conf_threshold = args.conf
    if args.imgsz is not None:
        cfg.imgsz = args.imgsz
    if args.device is not None:
        cfg.device = args.device
    if args.tracker is not None:
        cfg.tracking_backend = args.tracker
    if args.zone is not None:
        cfg.danger_zone_points = PRESET_ZONES.get(args.zone)
    if args.zone_only:
        cfg.danger_zone_only = True
    if args.loitering_sec is not None:
        cfg.loitering_threshold_sec = args.loitering_sec
    if args.count_line is not None:
        if args.count_line == "none":
            cfg.counting_enabled = False
        else:
            cfg.counting_enabled = True
            cfg.counting_line = PRESET_LINES[args.count_line]
    if args.no_vest_check:
        cfg.check_vest = False

    detector = PPEDetector(cfg)
    dispatcher = AlertDispatcher() if args.notify else None

    try:
        if args.source.isdigit() or is_network_stream(args.source):
            src_arg: int | str = int(args.source) if args.source.isdigit() else args.source
            run_live_stream_loop(
                detector,
                source=src_arg,
                output_path=args.output,
                frame_stride=args.stride,
                show_window=args.show or args.source.isdigit(),
                max_frames=args.max_frames,
                alert_dispatcher=dispatcher,
            )
            return

        output_target = args.output or "outputs/demo_output.mp4"
        src = Path(args.source)
        if not src.exists():
            raise FileNotFoundError(f"Source file not found: {src}")

        if src.suffix.lower() in IMAGE_EXTENSIONS:
            img = cv2.imread(str(src))
            if img is None:
                raise ValueError(f"Could not decode image: {src}")
            line_counter = (
                LineCounter(cfg.counting_line, cfg.counting_in_label, cfg.counting_out_label)
                if cfg.counting_enabled
                else None
            )
            annotated, analysis = detector.analyze_frame(
                img, annotate=True, line_counter=line_counter
            )
            out = Path(output_target)
            if out.suffix.lower() not in IMAGE_EXTENSIONS:
                out = out.with_suffix(".jpg")
            out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out), annotated)
            if dispatcher is not None and analysis.violation_count > 0:
                for p in analysis.persons:
                    if not p.is_compliant and p.alerts:
                        dispatcher.notify_violation(
                            source=src.name,
                            violations=" + ".join(p.alerts),
                            track_id=p.worker_index,
                            confidence=p.confidence,
                            in_danger_zone=p.in_danger_zone,
                            frame=annotated,
                            force=True,
                        )
            print(json.dumps(detector.to_summary_dict(analysis), indent=2))
            print(f"Saved annotated image to: {out}")
            if args.show:
                cv2.imshow("PPE Guard AI - Image", annotated)
                cv2.waitKey(0)
                cv2.destroyAllWindows()
            return

        summary = process_video_file(
            detector=detector,
            input_path=src,
            output_path=output_target,
            frame_stride=args.stride,
            max_frames=args.max_frames,
            show_window=args.show,
            alert_dispatcher=dispatcher,
        )
        print(json.dumps(summary.to_dict(), indent=2))
        print(f"Saved annotated video to: {summary.output_path}")
    finally:
        if dispatcher is not None:
            dispatcher.close()


if __name__ == "__main__":
    main()
