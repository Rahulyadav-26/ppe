"""Video file, RTSP/CCTV stream (auto-reconnect + frame-skip), webcam, and MJPEG utilities."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterator

import cv2
import numpy as np

from ppe_detector.alerts import AlertDispatcher
from ppe_detector.counting import LineCounter
from ppe_detector.engine import FrameAnalysis, PPEDetector
from ppe_detector.tracker import ZoneDwellTracker, create_tracker


def is_network_stream(source: int | str | Path) -> bool:
    """Return True if source is an RTSP/RTMP/HTTP live camera stream URL."""
    if isinstance(source, int):
        return False
    s = str(source).strip().lower()
    return s.startswith(("rtsp://", "rtsps://", "rtmp://", "http://", "https://"))


def open_video_capture(source: int | str | Path) -> cv2.VideoCapture:
    """Open VideoCapture with low-latency TCP settings for RTSP CCTV streams."""
    if is_network_stream(source):
        # Prefer TCP transport and minimal latency buffer for RTSP CCTV stability
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
        cap = cv2.VideoCapture(str(source), cv2.CAP_FFMPEG)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap
    cap_arg: int | str = source if isinstance(source, int) else str(source)
    cap = cv2.VideoCapture(cap_arg)
    if cap.isOpened() and isinstance(source, int):
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def _build_stream_helpers(detector: PPEDetector):
    cfg = detector.config
    tracker = (
        create_tracker(
            backend=cfg.tracking_backend,
            smoothing_window=cfg.smoothing_window,
            max_misses=cfg.max_misses,
        )
        if cfg.enable_tracking
        else None
    )
    line_counter = (
        LineCounter(
            line_points_norm=cfg.counting_line,
            in_label=cfg.counting_in_label,
            out_label=cfg.counting_out_label,
        )
        if cfg.counting_enabled
        else None
    )
    dwell_tracker = (
        ZoneDwellTracker(loitering_threshold_sec=cfg.loitering_threshold_sec)
        if cfg.danger_zone_points
        else None
    )
    return tracker, line_counter, dwell_tracker


def _dispatch_frame_alerts(
    dispatcher: AlertDispatcher | None,
    source_label: str,
    analysis: FrameAnalysis,
    annotated_frame: np.ndarray,
) -> None:
    if dispatcher is None or not dispatcher.has_any_channel:
        return
    for p in analysis.persons:
        if not p.is_compliant and p.alerts:
            dispatcher.notify_violation(
                source=source_label,
                violations=" + ".join(p.alerts),
                track_id=p.worker_index,
                confidence=p.confidence,
                in_danger_zone=p.in_danger_zone,
                frame=annotated_frame,
            )


@dataclass
class VideoProcessingSummary:
    """Aggregate PPE compliance, counting, intrusion, and loitering metrics over a video."""

    input_path: str
    output_path: str
    width: int
    height: int
    fps: float
    total_frames: int
    processed_frames: int
    frames_with_workers: int
    frames_with_violations: int
    frames_with_no_helmet: int
    frames_with_no_vest: int
    danger_zone_breach_frames: int
    intrusion_frames: int
    loitering_frames: int
    line_in_count: int
    line_out_count: int
    tracking_backend: str
    max_workers_in_frame: int
    unique_workers_tracked: int
    unique_violators_tracked: int
    avg_inference_ms: float
    compliance_rate_pct: float
    alerts_triggered: list[str]
    timeline: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def transcode_h264(src_path: Path, dst_path: Path) -> bool:
    """Re-encode video to H.264/yuv420p so HTML5 browsers and Streamlit play it natively."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return False

    cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(src_path),
        "-vf",
        "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "fast",
        "-crf",
        "23",
    ]
    ffmpeg_threads = os.environ.get("PPE_FFMPEG_THREADS", "").strip()
    if ffmpeg_threads.isdigit() and int(ffmpeg_threads) > 0:
        cmd.extend(["-threads", ffmpeg_threads])
    cmd.extend(["-movflags", "+faststart", str(dst_path)])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return proc.returncode == 0 and dst_path.exists() and dst_path.stat().st_size > 0


def process_video_file(
    detector: PPEDetector,
    input_path: str | Path,
    output_path: str | Path,
    frame_stride: int = 1,
    max_frames: int | None = None,
    show_window: bool = False,
    progress_callback: Callable[[int, int], None] | None = None,
    frame_callback: Callable[[np.ndarray, FrameAnalysis], None] | None = None,
    alert_dispatcher: AlertDispatcher | None = None,
    source_label: str | None = None,
) -> VideoProcessingSummary:
    """Run YOLOv8n PPE detection + tracking + counting on a video file and save annotated MP4."""
    src = Path(input_path)
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {src}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if src_fps <= 1.0 or src_fps > 120.0:
        src_fps = 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    stride = max(1, int(frame_stride))
    out_fps = max(1.0, src_fps / stride)

    temp_raw = dst.with_name(f"{dst.stem}_raw{dst.suffix}")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(temp_raw), fourcc, out_fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to initialize OpenCV VideoWriter at {temp_raw}")

    processed_frames = 0
    read_frames = 0
    frames_with_workers = 0
    frames_with_violations = 0
    frames_with_no_helmet = 0
    frames_with_no_vest = 0
    danger_zone_breach_frames = 0
    intrusion_frames = 0
    loitering_frames = 0
    max_workers = 0
    total_infer_ms = 0.0
    timeline: list[dict] = []

    tracker, line_counter, dwell_tracker = _build_stream_helpers(detector)
    last_analysis: FrameAnalysis | None = None
    src_name = source_label or src.name

    try:
        while True:
            if stride > 1 and read_frames > 0 and (read_frames % stride) != 0:
                if not cap.grab():
                    break
                read_frames += 1
                continue

            ok, frame = cap.read()
            if not ok:
                break
            read_frames += 1

            video_ts = read_frames / src_fps
            annotated, analysis = detector.analyze_frame(
                frame,
                annotate=True,
                tracker=tracker,
                line_counter=line_counter,
                dwell_tracker=dwell_tracker,
                timestamp_sec=video_ts,
            )
            last_analysis = analysis
            writer.write(annotated)

            if analysis.violation_count > 0:
                _dispatch_frame_alerts(alert_dispatcher, src_name, analysis, annotated)

            processed_frames += 1
            total_infer_ms += analysis.inference_ms
            if analysis.worker_count > 0:
                frames_with_workers += 1
            if analysis.violation_count > 0:
                frames_with_violations += 1
            if analysis.no_helmet_count > 0:
                frames_with_no_helmet += 1
            if analysis.no_vest_count > 0:
                frames_with_no_vest += 1
            if analysis.danger_zone_breaches > 0:
                danger_zone_breach_frames += 1
            if analysis.intrusion_count > 0:
                intrusion_frames += 1
            if analysis.loitering_count > 0:
                loitering_frames += 1
            max_workers = max(max_workers, analysis.worker_count)

            timeline.append(
                {
                    "frame": processed_frames,
                    "workers": analysis.worker_count,
                    "compliant": analysis.compliant_count,
                    "violations": analysis.violation_count,
                    "no_helmet": analysis.no_helmet_count,
                    "no_vest": analysis.no_vest_count,
                }
            )

            if progress_callback is not None:
                progress_callback(read_frames, total_frames)

            if frame_callback is not None:
                frame_callback(annotated, analysis)

            if show_window:
                cv2.imshow("PPE Guard AI (YOLOv8n)", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break

            if max_frames is not None and processed_frames >= max_frames:
                break
    finally:
        cap.release()
        writer.release()
        if show_window:
            cv2.destroyAllWindows()

    if processed_frames == 0:
        if temp_raw.exists():
            temp_raw.unlink()
        raise ValueError(f"No frames could be decoded from video: {src}")

    if not transcode_h264(temp_raw, dst):
        shutil.move(str(temp_raw), str(dst))
    elif temp_raw.exists():
        temp_raw.unlink()

    avg_ms = round(total_infer_ms / processed_frames, 2)
    if frames_with_workers > 0:
        compliant_frames = max(0, frames_with_workers - frames_with_violations)
        compliance_pct = round(100.0 * compliant_frames / frames_with_workers, 1)
    else:
        compliance_pct = 100.0

    alerts_triggered: list[str] = []
    if frames_with_no_helmet > 0:
        alerts_triggered.append(f"⚠️ NO HELMET ({frames_with_no_helmet} frames)")
    if frames_with_no_vest > 0:
        alerts_triggered.append(f"⚠️ NO VEST ({frames_with_no_vest} frames)")
    if intrusion_frames > 0:
        alerts_triggered.append(f"🚨 INTRUSION ({intrusion_frames} frames)")
    if loitering_frames > 0:
        alerts_triggered.append(f"⏱️ LOITERING ({loitering_frames} frames)")

    if len(timeline) > 150:
        step = len(timeline) / 150
        timeline = [timeline[int(i * step)] for i in range(150)]

    return VideoProcessingSummary(
        input_path=str(src),
        output_path=str(dst),
        width=width,
        height=height,
        fps=round(out_fps, 2),
        total_frames=total_frames or read_frames,
        processed_frames=processed_frames,
        frames_with_workers=frames_with_workers,
        frames_with_violations=frames_with_violations,
        frames_with_no_helmet=frames_with_no_helmet,
        frames_with_no_vest=frames_with_no_vest,
        danger_zone_breach_frames=danger_zone_breach_frames,
        intrusion_frames=intrusion_frames,
        loitering_frames=loitering_frames,
        line_in_count=line_counter.in_count if line_counter is not None else 0,
        line_out_count=line_counter.out_count if line_counter is not None else 0,
        tracking_backend=(
            last_analysis.tracking_backend
            if last_analysis is not None
            else (tracker.backend_name if tracker is not None else "none")
        ),
        max_workers_in_frame=max_workers,
        unique_workers_tracked=(
            len(tracker.unique_workers_seen) if tracker is not None else max_workers
        ),
        unique_violators_tracked=(
            len(tracker.unique_violators_seen)
            if tracker is not None
            else (1 if frames_with_violations > 0 else 0)
        ),
        avg_inference_ms=avg_ms,
        compliance_rate_pct=compliance_pct,
        alerts_triggered=alerts_triggered,
        timeline=timeline,
    )


def run_live_stream_loop(
    detector: PPEDetector,
    source: int | str = 0,
    output_path: str | Path | None = None,
    frame_stride: int = 1,
    show_window: bool = True,
    max_frames: int | None = None,
    alert_dispatcher: AlertDispatcher | None = None,
) -> None:
    """Run live PPE detection on webcam or RTSP CCTV stream with auto-reconnect and frame-skip."""
    is_live_net = is_network_stream(source)
    cap = open_video_capture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open live stream source: {source}")

    writer: cv2.VideoWriter | None = None
    if output_path is not None:
        dst = Path(output_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 20.0)
        if fps <= 1.0 or fps > 60.0:
            fps = 20.0
        writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    tracker, line_counter, dwell_tracker = _build_stream_helpers(detector)
    stride = max(1, int(frame_stride))
    reconnect_delay = max(0.5, detector.config.rtsp_reconnect_delay_sec)
    max_retries = detector.config.rtsp_max_retries
    retries = 0
    read_idx = 0
    emitted = 0

    print(f"Live PPE CCTV stream started on '{source}'. Press 'q' or ESC to stop.")
    try:
        while True:
            if stride > 1 and read_idx > 0 and (read_idx % stride) != 0:
                if cap.grab():
                    read_idx += 1
                    continue

            ok, frame = cap.read()
            if not ok:
                if is_live_net and (max_retries == 0 or retries < max_retries):
                    retries += 1
                    print(f"\nStream dropped, reconnecting ({retries})...", flush=True)
                    cap.release()
                    time.sleep(reconnect_delay)
                    cap = open_video_capture(source)
                    continue
                break

            retries = 0
            read_idx += 1
            annotated, analysis = detector.analyze_frame(
                frame,
                annotate=True,
                tracker=tracker,
                line_counter=line_counter,
                dwell_tracker=dwell_tracker,
            )
            if writer is not None:
                writer.write(annotated)
            if analysis.violation_count > 0:
                _dispatch_frame_alerts(alert_dispatcher, str(source), analysis, annotated)
            if analysis.alert_messages:
                print(" | ".join(analysis.alert_messages), end="\r", flush=True)

            emitted += 1
            if show_window:
                cv2.imshow("PPE Guard AI - Live CCTV (Press Q to quit)", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
            if max_frames is not None and emitted >= max_frames:
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show_window:
            cv2.destroyAllWindows()
        print()


def run_webcam_loop(
    detector: PPEDetector,
    camera_index: int = 0,
    output_path: str | Path | None = None,
) -> None:
    """Backwards-compatible wrapper for local webcam CLI mode."""
    run_live_stream_loop(detector, source=camera_index, output_path=output_path)


def iter_mjpeg_frames(
    detector: PPEDetector,
    source: int | str | Path,
    loop: bool = False,
    max_frames: int | None = None,
    jpeg_quality: int = 80,
    frame_stride: int = 1,
    alert_dispatcher: AlertDispatcher | None = None,
) -> Iterator[bytes]:
    """Yield multipart MJPEG chunks of live annotated frames from webcam, RTSP, or video."""
    cap = open_video_capture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video stream source: {source}")

    is_live = isinstance(source, int) or is_network_stream(source)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if fps <= 1.0 or fps > 60.0:
        fps = 25.0
    frame_interval = 0.0 if is_live else (1.0 / fps)
    stride = max(1, int(frame_stride))
    reconnect_delay = max(0.5, detector.config.rtsp_reconnect_delay_sec)
    max_retries = detector.config.rtsp_max_retries
    retries = 0
    read_idx = 0
    emitted = 0

    tracker, line_counter, dwell_tracker = _build_stream_helpers(detector)

    try:
        while True:
            t0 = time.perf_counter()
            if stride > 1 and read_idx > 0 and (read_idx % stride) != 0:
                if cap.grab():
                    read_idx += 1
                    continue

            ok, frame = cap.read()
            if not ok:
                if loop and not is_live:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    if tracker is not None:
                        tracker.reset()
                    if line_counter is not None:
                        line_counter.reset()
                    if dwell_tracker is not None:
                        dwell_tracker.reset()
                    read_idx = 0
                    continue
                if is_network_stream(source) and (max_retries == 0 or retries < max_retries):
                    retries += 1
                    cap.release()
                    time.sleep(reconnect_delay)
                    cap = open_video_capture(source)
                    continue
                break

            retries = 0
            read_idx += 1
            annotated, analysis = detector.analyze_frame(
                frame,
                annotate=True,
                tracker=tracker,
                line_counter=line_counter,
                dwell_tracker=dwell_tracker,
                timestamp_sec=(None if is_live else read_idx / fps),
            )
            if analysis.violation_count > 0:
                _dispatch_frame_alerts(alert_dispatcher, str(source), analysis, annotated)

            ok_enc, buf = cv2.imencode(
                ".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality]
            )
            if not ok_enc:
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
            )
            emitted += 1
            if max_frames is not None and emitted >= max_frames:
                break

            if frame_interval > 0.0:
                elapsed = time.perf_counter() - t0
                if elapsed < frame_interval:
                    time.sleep(frame_interval - elapsed)
    finally:
        cap.release()
