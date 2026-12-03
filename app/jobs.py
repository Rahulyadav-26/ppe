"""Background job manager for asynchronous video PPE processing."""

from __future__ import annotations

import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2

from ppe_detector.audit import IncidentStore
from ppe_detector.config import DetectorConfig
from ppe_detector.engine import FrameAnalysis, PPEDetector
from ppe_detector.video import VideoProcessingSummary, process_video_file

JobStatus = Literal["queued", "processing", "completed", "failed"]


@dataclass
class VideoJobRecord:
    job_id: str
    input_path: Path
    output_path: Path
    source_label: str = "upload"
    status: JobStatus = "queued"
    processed_frames: int = 0
    total_frames: int = 0
    progress_pct: float = 0.0
    latest_preview_jpeg: bytes | None = None
    summary: VideoProcessingSummary | None = None
    error: str | None = None


class VideoJobManager:
    """Thread-safe queue and status tracker for uploaded video jobs."""

    def __init__(
        self,
        detector: PPEDetector,
        work_dir: Path,
        incident_store: IncidentStore | None = None,
        max_workers: int = 1,
    ) -> None:
        self.detector = detector
        self.work_dir = work_dir
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.incident_store = incident_store
        self._executor = ThreadPoolExecutor(max_workers=max_workers)
        self._lock = threading.Lock()
        self._jobs: dict[str, VideoJobRecord] = {}

    def submit_video(
        self,
        input_path: Path,
        source_label: str = "upload",
        conf: float = 0.30,
        iou: float = 0.45,
        check_helmet: bool = True,
        check_vest: bool = True,
        frame_stride: int = 1,
        enable_tracking: bool = True,
        smoothing_window: int = 5,
        draw_trails: bool = True,
        danger_zone_points: list[tuple[float, float]] | None = None,
        danger_zone_name: str = "High-Risk Zone",
        danger_zone_only: bool = False,
    ) -> VideoJobRecord:
        """Create and enqueue a video processing job."""
        job_id = uuid.uuid4().hex[:12]
        output_path = self.work_dir / f"{job_id}_annotated.mp4"
        record = VideoJobRecord(
            job_id=job_id,
            input_path=input_path,
            output_path=output_path,
            source_label=source_label,
        )
        with self._lock:
            self._jobs[job_id] = record

        self._executor.submit(
            self._run_job,
            job_id,
            conf,
            iou,
            check_helmet,
            check_vest,
            frame_stride,
            enable_tracking,
            smoothing_window,
            draw_trails,
            danger_zone_points,
            danger_zone_name,
            danger_zone_only,
        )
        return record

    def _run_job(
        self,
        job_id: str,
        conf: float,
        iou: float,
        check_helmet: bool,
        check_vest: bool,
        frame_stride: int,
        enable_tracking: bool,
        smoothing_window: int,
        draw_trails: bool,
        danger_zone_points: list[tuple[float, float]] | None,
        danger_zone_name: str,
        danger_zone_only: bool,
    ) -> None:
        with self._lock:
            record = self._jobs[job_id]
            record.status = "processing"
            source_label = record.source_label

        job_detector = self.detector.clone_with_config(
            DetectorConfig(
                weights_path=self.detector.config.weights_path,
                conf_threshold=conf,
                iou_threshold=iou,
                imgsz=self.detector.config.imgsz,
                device=self.detector.config.device,
                check_helmet=check_helmet,
                check_vest=check_vest,
                strict_missing_ppe=self.detector.config.strict_missing_ppe,
                draw_ppe_boxes=self.detector.config.draw_ppe_boxes,
                enable_tracking=enable_tracking,
                smoothing_window=smoothing_window,
                draw_trails=draw_trails,
                danger_zone_points=danger_zone_points,
                danger_zone_name=danger_zone_name,
                danger_zone_only=danger_zone_only,
            )
        )

        def on_progress(done: int, total: int) -> None:
            pct = round(100.0 * done / total, 1) if total > 0 else 0.0
            with self._lock:
                rec = self._jobs[job_id]
                rec.processed_frames = done
                rec.total_frames = total
                rec.progress_pct = min(99.0, pct)

        frame_counter = 0

        def on_frame(annotated, analysis: FrameAnalysis) -> None:
            nonlocal frame_counter
            frame_counter += 1
            if frame_counter == 1 or frame_counter % 3 == 0:
                ok_enc, buf = cv2.imencode(
                    ".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 72]
                )
                if ok_enc:
                    with self._lock:
                        self._jobs[job_id].latest_preview_jpeg = buf.tobytes()

            if self.incident_store is not None and analysis.violation_count > 0:
                self.incident_store.record_analysis(
                    source=source_label,
                    analysis=analysis,
                    annotated_frame=annotated,
                )

        try:
            summary = process_video_file(
                detector=job_detector,
                input_path=record.input_path,
                output_path=record.output_path,
                frame_stride=frame_stride,
                progress_callback=on_progress,
                frame_callback=on_frame,
            )
            with self._lock:
                rec = self._jobs[job_id]
                rec.status = "completed"
                rec.processed_frames = summary.processed_frames
                rec.total_frames = summary.total_frames
                rec.progress_pct = 100.0
                rec.summary = summary
        except Exception as exc:
            with self._lock:
                rec = self._jobs[job_id]
                rec.status = "failed"
                rec.error = str(exc)

    def get_job(self, job_id: str) -> VideoJobRecord | None:
        with self._lock:
            return self._jobs.get(job_id)

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False)
