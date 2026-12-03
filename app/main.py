"""FastAPI server for YOLOv8n PPE detection (RTSP CCTV, Multi-Cam WebSocket/MJPEG, ByteTrack, Counting, Alerts)."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import shutil
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.jobs import VideoJobManager, VideoJobRecord
from app.schemas import (
    AlertStatusResponse,
    HealthResponse,
    ImageDetectionResponse,
    IncidentListResponse,
    IncidentResponse,
    SystemInfoResponse,
    TimelinePoint,
    VideoJobResponse,
    VideoSummarySchema,
)
from ppe_detector.alerts import AlertDispatcher
from ppe_detector.audit import IncidentStore
from ppe_detector.config import (
    DEFAULT_SAMPLE_VIDEO,
    PROJECT_ROOT,
    DetectorConfig,
    TrackingBackend,
    load_yaml_config,
)
from ppe_detector.counting import PRESET_LINES, LineCounter
from ppe_detector.engine import PPEDetector
from ppe_detector.tracker import ZoneDwellTracker, create_tracker
from ppe_detector.video import (
    is_network_stream,
    iter_mjpeg_frames,
    open_video_capture,
    process_video_file,
)
from ppe_detector.zones import PRESET_ZONES

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
STATIC_DIR = Path(__file__).resolve().parent / "static"
RUNTIME_DIR = PROJECT_ROOT / "outputs" / "api_jobs"
UPLOAD_DIR = PROJECT_ROOT / "uploads"


def _parse_zone_points(
    zone_preset: str | None = None,
    zone_points_json: str | None = None,
) -> list[tuple[float, float]] | None:
    if zone_points_json and zone_points_json.strip():
        try:
            raw = json.loads(zone_points_json)
            if isinstance(raw, list) and len(raw) >= 3:
                return [(float(p[0]), float(p[1])) for p in raw]
        except Exception:
            pass
    if zone_preset and zone_preset in PRESET_ZONES:
        return PRESET_ZONES[zone_preset]
    return None


def _parse_counting_line(
    counting_enabled: bool = False,
    counting_preset: str = "vertical_center",
) -> tuple[bool, list[tuple[float, float]] | None]:
    if not counting_enabled or counting_preset == "none":
        return False, None
    return True, PRESET_LINES.get(counting_preset, PRESET_LINES["vertical_center"])


def _normalize_backend(raw_backend: str | None) -> TrackingBackend:
    return "custom_iou" if (raw_backend or "").strip().lower() == "custom_iou" else "bytetrack"


def _build_detector_for_params(
    base: PPEDetector,
    conf: float = 0.30,
    iou: float = 0.45,
    check_helmet: bool = True,
    check_vest: bool = True,
    enable_tracking: bool = True,
    tracking_backend: str = "bytetrack",
    smoothing_window: int = 5,
    draw_trails: bool = True,
    zone_points: list[tuple[float, float]] | None = None,
    zone_name: str = "High-Risk Zone",
    danger_zone_only: bool = False,
    loitering_sec: float = 5.0,
    counting_enabled: bool = False,
    counting_line: list[tuple[float, float]] | None = None,
    imgsz: int | None = None,
) -> PPEDetector:
    return base.clone_with_config(
        DetectorConfig(
            weights_path=base.config.weights_path,
            conf_threshold=max(0.05, min(0.95, conf)),
            iou_threshold=max(0.10, min(0.90, iou)),
            imgsz=imgsz if imgsz is not None else base.config.imgsz,
            device=base.config.device,
            check_helmet=check_helmet,
            check_vest=check_vest,
            strict_missing_ppe=base.config.strict_missing_ppe,
            draw_ppe_boxes=base.config.draw_ppe_boxes,
            enable_tracking=enable_tracking,
            tracking_backend=_normalize_backend(tracking_backend),
            smoothing_window=max(1, min(15, smoothing_window)),
            draw_trails=draw_trails,
            danger_zone_points=zone_points,
            danger_zone_name=zone_name,
            danger_zone_only=danger_zone_only,
            loitering_threshold_sec=max(1.0, min(60.0, loitering_sec)),
            counting_enabled=counting_enabled,
            counting_line=counting_line,
            rtsp_reconnect_delay_sec=base.config.rtsp_reconnect_delay_sec,
            rtsp_max_retries=base.config.rtsp_max_retries,
        )
    )


def _to_job_response(rec: VideoJobRecord) -> VideoJobResponse:
    summary_schema = None
    if rec.summary is not None:
        summary_schema = VideoSummarySchema(
            width=rec.summary.width,
            height=rec.summary.height,
            fps=rec.summary.fps,
            total_frames=rec.summary.total_frames,
            processed_frames=rec.summary.processed_frames,
            frames_with_workers=rec.summary.frames_with_workers,
            frames_with_violations=rec.summary.frames_with_violations,
            frames_with_no_helmet=rec.summary.frames_with_no_helmet,
            frames_with_no_vest=rec.summary.frames_with_no_vest,
            danger_zone_breach_frames=rec.summary.danger_zone_breach_frames,
            intrusion_frames=rec.summary.intrusion_frames,
            loitering_frames=rec.summary.loitering_frames,
            line_in_count=rec.summary.line_in_count,
            line_out_count=rec.summary.line_out_count,
            tracking_backend=rec.summary.tracking_backend,
            max_workers_in_frame=rec.summary.max_workers_in_frame,
            unique_workers_tracked=rec.summary.unique_workers_tracked,
            unique_violators_tracked=rec.summary.unique_violators_tracked,
            avg_inference_ms=rec.summary.avg_inference_ms,
            compliance_rate_pct=rec.summary.compliance_rate_pct,
            alerts_triggered=rec.summary.alerts_triggered,
            timeline=[TimelinePoint(**pt) for pt in rec.summary.timeline],
        )
    return VideoJobResponse(
        job_id=rec.job_id,
        status=rec.status,
        progress_pct=rec.progress_pct,
        processed_frames=rec.processed_frames,
        total_frames=rec.total_frames,
        output_video_url=f"/api/jobs/{rec.job_id}/video" if rec.status == "completed" else None,
        summary=summary_schema,
        error=rec.error,
    )


@asynccontextmanager
async def lifespan(application: FastAPI):
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    base_cfg = DetectorConfig.from_yaml()
    env_weights = os.environ.get("PPE_WEIGHTS_PATH")
    if env_weights:
        base_cfg.weights_path = Path(env_weights)

    detector = PPEDetector(base_cfg)
    detector.analyze_frame(np.zeros((320, 320, 3), dtype=np.uint8), annotate=False)
    incident_store = IncidentStore()
    alert_dispatcher = AlertDispatcher()
    job_manager = VideoJobManager(
        detector=detector,
        work_dir=RUNTIME_DIR,
        incident_store=incident_store,
        alert_dispatcher=alert_dispatcher,
    )
    application.state.detector = detector
    application.state.incident_store = incident_store
    application.state.alert_dispatcher = alert_dispatcher
    application.state.job_manager = job_manager
    try:
        yield
    finally:
        job_manager.shutdown()
        alert_dispatcher.close()
        incident_store.close()


app = FastAPI(
    title="PPE Guard AI — Industrial CCTV Safety Vision API",
    description="YOLOv8n (PT/ONNX) + ByteTrack + RTSP + Line Counting + Intrusion/Loitering + Telegram/Webhook Alerts.",
    version="2.1.0",
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
def index_page() -> HTMLResponse:
    """Serve the interactive PPE Command Center web UI."""
    index_file = STATIC_DIR / "index.html"
    return HTMLResponse(index_file.read_text(encoding="utf-8"))


@app.get("/api/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    detector: PPEDetector = app.state.detector
    return HealthResponse(
        status="ok",
        weights_path=str(detector.config.weights_path),
        classes=detector.names,
    )


@app.get("/api/system/info", response_model=SystemInfoResponse)
def system_info() -> SystemInfoResponse:
    """Return YOLOv8n model architecture and runtime telemetry."""
    detector: PPEDetector = app.state.detector
    return SystemInfoResponse(**detector.get_model_diagnostics())


@app.get("/api/config")
def get_active_config() -> dict:
    """Return central config.yaml contents for UI inspection."""
    return load_yaml_config()


@app.get("/api/alerts/status", response_model=AlertStatusResponse)
def get_alerts_status() -> AlertStatusResponse:
    """Return external notification channel status and recent deliveries."""
    dispatcher: AlertDispatcher = app.state.alert_dispatcher
    return AlertStatusResponse(**dispatcher.get_status())


@app.post("/api/alerts/test")
def send_test_alert(source: str = Form("manual-test")) -> dict:
    """Dispatch a test alert with an annotated sample frame (if available) to configured channels."""
    dispatcher: AlertDispatcher = app.state.alert_dispatcher
    if not dispatcher.has_any_channel:
        return {
            "queued": False,
            "detail": "No external alert channel configured. Set TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_ID, PPE_WEBHOOK_URL, or SMTP_* in .env.",
            "status": dispatcher.get_status(),
        }
    sample_frame = None
    if DEFAULT_SAMPLE_VIDEO.exists():
        cap = cv2.VideoCapture(str(DEFAULT_SAMPLE_VIDEO))
        cap.set(cv2.CAP_PROP_POS_MSEC, 9000)
        ok, frame = cap.read()
        cap.release()
        if ok:
            sample_frame, _ = app.state.detector.analyze_frame(frame, annotate=True)
    queued = dispatcher.notify_violation(
        source=source,
        violations="NO HELMET + TEST ALERT",
        track_id=1,
        confidence=0.95,
        in_danger_zone=True,
        frame=sample_frame,
        force=True,
    )
    time.sleep(0.3)
    return {"queued": queued, "status": dispatcher.get_status()}


def _decode_uploaded_image(raw_bytes: bytes) -> np.ndarray:
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Could not decode image bytes.")
    return img


@app.post("/api/detect/image")
async def detect_image(
    file: UploadFile = File(...),
    conf: float = Form(0.30),
    iou: float = Form(0.45),
    check_helmet: bool = Form(True),
    check_vest: bool = Form(True),
    zone_preset: str = Form("none"),
    zone_points: str = Form(""),
    danger_zone_only: bool = Form(False),
    log_incident: bool = Form(True),
    notify_alerts: bool = Form(False),
    response_format: str = Query("json", pattern="^(json|image)$"),
):
    """Run PPE detection on an uploaded image and return JSON metrics or JPEG bytes."""
    ext = Path(file.filename or "").suffix.lower()
    if ext and ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported image extension: {ext}")

    raw_bytes = await file.read()
    img = _decode_uploaded_image(raw_bytes)
    zone_pts = _parse_zone_points(zone_preset, zone_points)
    detector = _build_detector_for_params(
        app.state.detector,
        conf=conf,
        iou=iou,
        check_helmet=check_helmet,
        check_vest=check_vest,
        enable_tracking=False,
        draw_trails=False,
        zone_points=zone_pts,
        danger_zone_only=danger_zone_only,
    )

    annotated, analysis = await run_in_threadpool(detector.analyze_frame, img, True)

    src_name = f"image:{file.filename or 'upload'}"
    if log_incident and analysis.violation_count > 0:
        store: IncidentStore = app.state.incident_store
        await run_in_threadpool(
            store.record_analysis,
            src_name,
            analysis,
            annotated,
            True,
        )
        if notify_alerts:
            dispatcher: AlertDispatcher = app.state.alert_dispatcher
            for p in analysis.persons:
                if not p.is_compliant and p.alerts:
                    dispatcher.notify_violation(
                        source=src_name,
                        violations=" + ".join(p.alerts),
                        track_id=p.worker_index,
                        confidence=p.confidence,
                        in_danger_zone=p.in_danger_zone,
                        frame=annotated,
                    )

    ok, encoded = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode output image.")

    if response_format == "image":
        return Response(content=encoded.tobytes(), media_type="image/jpeg")

    summary = detector.to_summary_dict(analysis)
    summary["annotated_image_base64"] = base64.b64encode(encoded.tobytes()).decode("ascii")
    return ImageDetectionResponse(**summary)


@app.post("/api/detect/frame", response_model=ImageDetectionResponse)
async def detect_webcam_frame(
    file: UploadFile = File(...),
    conf: float = Form(0.30),
    iou: float = Form(0.45),
    check_helmet: bool = Form(True),
    check_vest: bool = Form(True),
    zone_preset: str = Form("none"),
    zone_points: str = Form(""),
    danger_zone_only: bool = Form(False),
    imgsz: int = Form(416),
) -> ImageDetectionResponse:
    """Process a single webcam frame from browser getUserMedia."""
    raw_bytes = await file.read()
    img = _decode_uploaded_image(raw_bytes)
    zone_pts = _parse_zone_points(zone_preset, zone_points)
    detector = _build_detector_for_params(
        app.state.detector,
        conf=conf,
        iou=iou,
        check_helmet=check_helmet,
        check_vest=check_vest,
        enable_tracking=False,
        draw_trails=False,
        zone_points=zone_pts,
        danger_zone_only=danger_zone_only,
        imgsz=max(320, min(640, imgsz)),
    )
    annotated, analysis = await run_in_threadpool(detector.analyze_frame, img, True)
    if analysis.violation_count > 0:
        store: IncidentStore = app.state.incident_store
        await run_in_threadpool(
            store.record_analysis,
            "browser-webcam",
            analysis,
            annotated,
        )
        dispatcher: AlertDispatcher = app.state.alert_dispatcher
        for p in analysis.persons:
            if not p.is_compliant and p.alerts:
                dispatcher.notify_violation(
                    source="browser-webcam",
                    violations=" + ".join(p.alerts),
                    track_id=p.worker_index,
                    confidence=p.confidence,
                    in_danger_zone=p.in_danger_zone,
                    frame=annotated,
                )

    ok, encoded = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode frame.")

    summary = detector.to_summary_dict(analysis)
    summary["annotated_image_base64"] = base64.b64encode(encoded.tobytes()).decode("ascii")
    return ImageDetectionResponse(**summary)


def _save_upload_stream_to_disk(upload: UploadFile) -> Path:
    ext = Path(upload.filename or "upload.mp4").suffix.lower() or ".mp4"
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format '{ext}'. Allowed: {sorted(ALLOWED_VIDEO_EXTENSIONS)}",
        )
    dest = UPLOAD_DIR / f"{uuid.uuid4().hex[:12]}{ext}"
    upload.file.seek(0)
    with dest.open("wb") as out_f:
        shutil.copyfileobj(upload.file, out_f)
    if dest.stat().st_size == 0:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Uploaded video file is empty.")
    return dest


@app.post("/api/detect/video", response_model=VideoJobResponse, status_code=202)
def upload_video_async(
    file: UploadFile = File(...),
    conf: float = Form(0.30),
    iou: float = Form(0.45),
    check_helmet: bool = Form(True),
    check_vest: bool = Form(True),
    stride: int = Form(1),
    tracker: str = Form("bytetrack"),
    smoothing: int = Form(5),
    draw_trails: bool = Form(True),
    zone_preset: str = Form("none"),
    zone_points: str = Form(""),
    danger_zone_only: bool = Form(False),
    loitering_sec: float = Form(5.0),
    counting_enabled: bool = Form(False),
    counting_preset: str = Form("vertical_center"),
) -> VideoJobResponse:
    """Upload a video file and queue asynchronous YOLOv8n PPE processing."""
    saved_path = _save_upload_stream_to_disk(file)
    zone_pts = _parse_zone_points(zone_preset, zone_points)
    cnt_on, cnt_line = _parse_counting_line(counting_enabled, counting_preset)
    job_manager: VideoJobManager = app.state.job_manager
    rec = job_manager.submit_video(
        input_path=saved_path,
        source_label=f"video:{file.filename or 'upload.mp4'}",
        conf=max(0.05, min(0.95, conf)),
        iou=max(0.10, min(0.90, iou)),
        check_helmet=check_helmet,
        check_vest=check_vest,
        frame_stride=max(1, min(10, stride)),
        enable_tracking=True,
        tracking_backend=_normalize_backend(tracker),
        smoothing_window=max(1, min(15, smoothing)),
        draw_trails=draw_trails,
        danger_zone_points=zone_pts,
        danger_zone_only=danger_zone_only,
        loitering_threshold_sec=max(1.0, min(60.0, loitering_sec)),
        counting_enabled=cnt_on,
        counting_line=cnt_line,
    )
    return _to_job_response(rec)


@app.post("/api/detect/video/sync")
def upload_video_sync(
    file: UploadFile = File(...),
    conf: float = Form(0.30),
    iou: float = Form(0.45),
    check_helmet: bool = Form(True),
    check_vest: bool = Form(True),
    stride: int = Form(1),
    tracker: str = Form("bytetrack"),
    zone_preset: str = Form("none"),
    zone_points: str = Form(""),
    danger_zone_only: bool = Form(False),
    loitering_sec: float = Form(5.0),
    counting_enabled: bool = Form(False),
    counting_preset: str = Form("vertical_center"),
) -> FileResponse:
    """Upload a video and directly receive the annotated H.264 MP4 response."""
    saved_path = _save_upload_stream_to_disk(file)
    out_path = RUNTIME_DIR / f"sync_{uuid.uuid4().hex[:10]}.mp4"
    zone_pts = _parse_zone_points(zone_preset, zone_points)
    cnt_on, cnt_line = _parse_counting_line(counting_enabled, counting_preset)
    detector = _build_detector_for_params(
        app.state.detector,
        conf=conf,
        iou=iou,
        check_helmet=check_helmet,
        check_vest=check_vest,
        tracking_backend=tracker,
        zone_points=zone_pts,
        danger_zone_only=danger_zone_only,
        loitering_sec=loitering_sec,
        counting_enabled=cnt_on,
        counting_line=cnt_line,
    )
    summary = process_video_file(
        detector=detector,
        input_path=saved_path,
        output_path=out_path,
        frame_stride=max(1, min(10, stride)),
    )
    return FileResponse(
        path=out_path,
        media_type="video/mp4",
        filename="ppe_annotated.mp4",
        headers={
            "X-PPE-Frames": str(summary.processed_frames),
            "X-PPE-Violations": str(summary.frames_with_violations),
            "X-PPE-No-Helmet": str(summary.frames_with_no_helmet),
            "X-PPE-No-Vest": str(summary.frames_with_no_vest),
            "X-PPE-Compliance-Pct": str(summary.compliance_rate_pct),
        },
    )


@app.post("/api/demo/run", response_model=VideoJobResponse, status_code=202)
def run_sample_demo(
    conf: float = Form(0.30),
    iou: float = Form(0.45),
    check_helmet: bool = Form(True),
    check_vest: bool = Form(True),
    stride: int = Form(1),
    tracker: str = Form("bytetrack"),
    smoothing: int = Form(5),
    draw_trails: bool = Form(True),
    zone_preset: str = Form("none"),
    zone_points: str = Form(""),
    danger_zone_only: bool = Form(False),
    loitering_sec: float = Form(5.0),
    counting_enabled: bool = Form(False),
    counting_preset: str = Form("vertical_center"),
) -> VideoJobResponse:
    """Queue PPE detection on the bundled sample construction-site video."""
    if not DEFAULT_SAMPLE_VIDEO.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Sample video not found at {DEFAULT_SAMPLE_VIDEO}",
        )
    demo_copy = UPLOAD_DIR / f"sample_{uuid.uuid4().hex[:8]}.mp4"
    shutil.copy2(DEFAULT_SAMPLE_VIDEO, demo_copy)
    zone_pts = _parse_zone_points(zone_preset, zone_points)
    cnt_on, cnt_line = _parse_counting_line(counting_enabled, counting_preset)
    job_manager: VideoJobManager = app.state.job_manager
    rec = job_manager.submit_video(
        input_path=demo_copy,
        source_label="sample-demo",
        conf=max(0.05, min(0.95, conf)),
        iou=max(0.10, min(0.90, iou)),
        check_helmet=check_helmet,
        check_vest=check_vest,
        frame_stride=max(1, min(10, stride)),
        enable_tracking=True,
        tracking_backend=_normalize_backend(tracker),
        smoothing_window=max(1, min(15, smoothing)),
        draw_trails=draw_trails,
        danger_zone_points=zone_pts,
        danger_zone_only=danger_zone_only,
        loitering_threshold_sec=max(1.0, min(60.0, loitering_sec)),
        counting_enabled=cnt_on,
        counting_line=cnt_line,
    )
    return _to_job_response(rec)


@app.get("/api/jobs/{job_id}", response_model=VideoJobResponse)
def get_job_status(job_id: str) -> VideoJobResponse:
    """Return status, progress, and compliance metrics for a video job."""
    job_manager: VideoJobManager = app.state.job_manager
    rec = job_manager.get_job(job_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Unknown job_id: {job_id}")
    return _to_job_response(rec)


@app.get("/api/jobs/{job_id}/preview.jpg")
def get_job_live_preview(job_id: str) -> Response:
    """Return the latest annotated JPEG frame while a video job is processing."""
    job_manager: VideoJobManager = app.state.job_manager
    rec = job_manager.get_job(job_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Unknown job_id: {job_id}")
    if not rec.latest_preview_jpeg:
        return Response(status_code=204)
    return Response(
        content=rec.latest_preview_jpeg,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/jobs/{job_id}/video")
def get_job_video(job_id: str) -> FileResponse:
    """Stream or download the annotated output MP4 for a completed job."""
    job_manager: VideoJobManager = app.state.job_manager
    rec = job_manager.get_job(job_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Unknown job_id: {job_id}")
    if rec.status != "completed" or not rec.output_path.exists():
        raise HTTPException(status_code=409, detail=f"Video not ready (status={rec.status}).")
    return FileResponse(
        path=rec.output_path,
        media_type="video/mp4",
        filename=f"ppe_detected_{job_id}.mp4",
    )


@app.get("/api/stream/demo")
def stream_sample_demo(
    conf: float = Query(0.30, ge=0.05, le=0.95),
    check_helmet: bool = Query(True),
    check_vest: bool = Query(True),
    loop: bool = Query(True),
    max_frames: int | None = Query(None, ge=1),
    stride: int = Query(1, ge=1, le=10),
    tracker: str = Query("bytetrack"),
    zone_preset: str = Query("none"),
    counting_enabled: bool = Query(False),
    counting_preset: str = Query("vertical_center"),
) -> StreamingResponse:
    """Stream live annotated MJPEG frames from the sample construction video."""
    if not DEFAULT_SAMPLE_VIDEO.exists():
        raise HTTPException(status_code=404, detail="Sample video not found.")
    zone_pts = _parse_zone_points(zone_preset)
    cnt_on, cnt_line = _parse_counting_line(counting_enabled, counting_preset)
    detector = _build_detector_for_params(
        app.state.detector,
        conf=conf,
        check_helmet=check_helmet,
        check_vest=check_vest,
        tracking_backend=tracker,
        zone_points=zone_pts,
        counting_enabled=cnt_on,
        counting_line=cnt_line,
    )
    return StreamingResponse(
        iter_mjpeg_frames(
            detector=detector,
            source=DEFAULT_SAMPLE_VIDEO,
            loop=loop,
            max_frames=max_frames,
            frame_stride=stride,
        ),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/api/stream/webcam")
def stream_server_webcam(
    camera: int = Query(0, ge=0, le=10),
    conf: float = Query(0.30, ge=0.05, le=0.95),
    check_helmet: bool = Query(True),
    check_vest: bool = Query(True),
    max_frames: int | None = Query(None, ge=1),
    stride: int = Query(1, ge=1, le=10),
    tracker: str = Query("bytetrack"),
    zone_preset: str = Query("none"),
    counting_enabled: bool = Query(False),
    counting_preset: str = Query("vertical_center"),
) -> StreamingResponse:
    """Stream live annotated MJPEG frames directly from the local webcam."""
    probe = open_video_capture(camera)
    if not probe.isOpened():
        probe.release()
        raise HTTPException(
            status_code=503,
            detail=f"No local webcam available at camera index {camera}.",
        )
    probe.release()

    zone_pts = _parse_zone_points(zone_preset)
    cnt_on, cnt_line = _parse_counting_line(counting_enabled, counting_preset)
    detector = _build_detector_for_params(
        app.state.detector,
        conf=conf,
        check_helmet=check_helmet,
        check_vest=check_vest,
        tracking_backend=tracker,
        zone_points=zone_pts,
        counting_enabled=cnt_on,
        counting_line=cnt_line,
    )
    return StreamingResponse(
        iter_mjpeg_frames(
            detector=detector,
            source=camera,
            loop=False,
            max_frames=max_frames,
            frame_stride=stride,
            alert_dispatcher=app.state.alert_dispatcher,
        ),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/api/stream/rtsp")
def stream_rtsp_camera(
    url: str = Query(..., min_length=7),
    conf: float = Query(0.30, ge=0.05, le=0.95),
    check_helmet: bool = Query(True),
    check_vest: bool = Query(True),
    max_frames: int | None = Query(None, ge=1),
    stride: int = Query(2, ge=1, le=10),
    tracker: str = Query("bytetrack"),
    zone_preset: str = Query("none"),
    counting_enabled: bool = Query(False),
    counting_preset: str = Query("vertical_center"),
) -> StreamingResponse:
    """Stream live annotated MJPEG frames from an RTSP / HTTP CCTV camera."""
    if not is_network_stream(url):
        raise HTTPException(
            status_code=400,
            detail="Invalid stream URL. Expected rtsp://, rtsps://, rtmp://, http://, or https://",
        )
    probe = open_video_capture(url)
    if not probe.isOpened():
        probe.release()
        raise HTTPException(status_code=503, detail=f"Cannot connect to RTSP/CCTV stream: {url}")
    probe.release()

    zone_pts = _parse_zone_points(zone_preset)
    cnt_on, cnt_line = _parse_counting_line(counting_enabled, counting_preset)
    detector = _build_detector_for_params(
        app.state.detector,
        conf=conf,
        check_helmet=check_helmet,
        check_vest=check_vest,
        tracking_backend=tracker,
        zone_points=zone_pts,
        counting_enabled=cnt_on,
        counting_line=cnt_line,
    )
    return StreamingResponse(
        iter_mjpeg_frames(
            detector=detector,
            source=url,
            loop=False,
            max_frames=max_frames,
            frame_stride=stride,
            alert_dispatcher=app.state.alert_dispatcher,
        ),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.websocket("/ws/live")
async def websocket_live_stream(websocket: WebSocket) -> None:
    """Stream synchronized JPEG frames and live PPE compliance telemetry via WebSocket."""
    await websocket.accept()
    params = websocket.query_params
    try:
        source_kind = params.get("source", "demo")
        rtsp_url = params.get("rtsp_url", "").strip()
        camera_id = params.get("cam_id", source_kind)
        camera_idx = int(params.get("camera", "0"))
        conf = float(params.get("conf", "0.30"))
        iou = float(params.get("iou", "0.45"))
        check_helmet = params.get("check_helmet", "true").lower() == "true"
        check_vest = params.get("check_vest", "true").lower() == "true"
        tracker_name = params.get("tracker", "bytetrack")
        smoothing = int(params.get("smoothing", "5"))
        stride = max(1, min(10, int(params.get("stride", "1"))))
        draw_trails = params.get("draw_trails", "true").lower() == "true"
        zone_preset = params.get("zone_preset", "none")
        zone_points_raw = params.get("zone_points", "")
        danger_zone_only = params.get("danger_zone_only", "false").lower() == "true"
        loitering_sec = float(params.get("loitering_sec", "5.0"))
        counting_enabled = params.get("counting_enabled", "false").lower() == "true"
        counting_preset = params.get("counting_preset", "vertical_center")
        max_frames_param = params.get("max_frames")
        max_frames = int(max_frames_param) if max_frames_param else None
    except ValueError as exc:
        await websocket.send_json({"type": "error", "detail": f"Invalid stream parameter: {exc}"})
        await websocket.close(code=1008)
        return

    if source_kind == "rtsp" and not is_network_stream(rtsp_url):
        await websocket.send_json(
            {"type": "error", "detail": "Provide a valid rtsp:// or http:// stream URL."}
        )
        await websocket.close(code=1008)
        return

    zone_pts = _parse_zone_points(zone_preset, zone_points_raw)
    cnt_on, cnt_line = _parse_counting_line(counting_enabled, counting_preset)
    detector = _build_detector_for_params(
        app.state.detector,
        conf=conf,
        iou=iou,
        check_helmet=check_helmet,
        check_vest=check_vest,
        enable_tracking=True,
        tracking_backend=tracker_name,
        smoothing_window=smoothing,
        draw_trails=draw_trails,
        zone_points=zone_pts,
        danger_zone_only=danger_zone_only,
        loitering_sec=loitering_sec,
        counting_enabled=cnt_on,
        counting_line=cnt_line,
    )
    store: IncidentStore = app.state.incident_store
    dispatcher: AlertDispatcher = app.state.alert_dispatcher

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[dict | None] = asyncio.Queue(maxsize=2)
    stop_event = threading.Event()

    def _safe_push(pkt: dict | None) -> None:
        def _put() -> None:
            if queue.full():
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            queue.put_nowait(pkt)

        try:
            loop.call_soon_threadsafe(_put)
        except RuntimeError:
            pass

    def producer() -> None:
        if source_kind == "webcam":
            cap_source: int | str = camera_idx
            is_live = True
            source_tag = f"webcam-{camera_id}"
        elif source_kind == "rtsp":
            cap_source = rtsp_url
            is_live = True
            source_tag = f"rtsp-{camera_id}"
        else:
            cap_source = str(DEFAULT_SAMPLE_VIDEO)
            is_live = False
            source_tag = f"live-{camera_id}"

        cap = open_video_capture(cap_source)
        if not cap.isOpened():
            _safe_push({"type": "error", "detail": f"Cannot open live source: {source_kind}"})
            _safe_push(None)
            return

        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if src_fps <= 1.0 or src_fps > 60.0:
            src_fps = 25.0
        target_interval = 0.0 if is_live else (1.0 / (src_fps / stride))

        tracker = create_tracker(
            backend=detector.config.tracking_backend,
            smoothing_window=detector.config.smoothing_window,
            max_misses=detector.config.max_misses,
        )
        line_counter = (
            LineCounter(line_points_norm=detector.config.counting_line)
            if detector.config.counting_enabled
            else None
        )
        dwell_tracker = (
            ZoneDwellTracker(loitering_threshold_sec=detector.config.loitering_threshold_sec)
            if detector.config.danger_zone_points
            else None
        )

        emitted = 0
        read_idx = 0
        retries = 0
        max_retries = detector.config.rtsp_max_retries
        reconnect_delay = max(0.5, detector.config.rtsp_reconnect_delay_sec)
        last_tick = time.perf_counter()

        try:
            while not stop_event.is_set():
                t0 = time.perf_counter()
                if stride > 1 and read_idx > 0 and (read_idx % stride) != 0:
                    if cap.grab():
                        read_idx += 1
                        continue

                ok, frame = cap.read()
                if not ok:
                    if source_kind not in ("webcam", "rtsp"):
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        tracker.reset()
                        if line_counter is not None:
                            line_counter.reset()
                        if dwell_tracker is not None:
                            dwell_tracker.reset()
                        read_idx = 0
                        continue
                    if source_kind == "rtsp" and (max_retries == 0 or retries < max_retries):
                        retries += 1
                        cap.release()
                        time.sleep(reconnect_delay)
                        cap = open_video_capture(cap_source)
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
                    timestamp_sec=(None if is_live else read_idx / src_fps),
                )

                logged = []
                if analysis.violation_count > 0:
                    logged = [
                        rec.to_dict()
                        for rec in store.record_analysis(
                            source=source_tag,
                            analysis=analysis,
                            annotated_frame=annotated,
                        )
                    ]
                    for p in analysis.persons:
                        if not p.is_compliant and p.alerts:
                            dispatcher.notify_violation(
                                source=source_tag,
                                violations=" + ".join(p.alerts),
                                track_id=p.worker_index,
                                confidence=p.confidence,
                                in_danger_zone=p.in_danger_zone,
                                frame=annotated,
                            )

                ok_enc, buf = cv2.imencode(
                    ".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 76]
                )
                if not ok_enc:
                    continue

                now = time.perf_counter()
                fps_live = round(1.0 / max(1e-3, now - last_tick), 1)
                last_tick = now

                payload = detector.to_summary_dict(analysis)
                payload.update(
                    {
                        "type": "frame",
                        "cam_id": camera_id,
                        "fps": fps_live,
                        "frame_base64": base64.b64encode(buf.tobytes()).decode("ascii"),
                        "new_incidents": logged,
                    }
                )

                _safe_push(payload)
                emitted += 1
                if max_frames is not None and emitted >= max_frames:
                    break

                if target_interval > 0.0:
                    elapsed = time.perf_counter() - t0
                    if elapsed < target_interval:
                        time.sleep(target_interval - elapsed)
        finally:
            cap.release()
            _safe_push(None)

    thread = threading.Thread(target=producer, daemon=True)
    thread.start()

    try:
        while True:
            packet = await queue.get()
            if packet is None:
                break
            await websocket.send_json(packet)
            if packet.get("type") == "error":
                break
    except WebSocketDisconnect:
        pass
    finally:
        stop_event.set()
        thread.join(timeout=2.0)


# --- Violation Audit Log & Evidence Endpoints ---


@app.get("/api/incidents", response_model=IncidentListResponse)
def list_incidents(
    limit: int = Query(50, ge=1, le=500),
    violation_type: str | None = Query(None),
) -> IncidentListResponse:
    """Return logged PPE violation incidents with evidence snapshot URLs."""
    store: IncidentStore = app.state.incident_store
    items = [
        IncidentResponse(**rec.to_dict())
        for rec in store.list_incidents(limit=limit, violation_type=violation_type)
    ]
    return IncidentListResponse(stats=store.get_stats(), incidents=items)


@app.get("/api/incidents/export.csv")
def export_incidents_csv() -> Response:
    """Download all recorded PPE violation incidents as CSV."""
    store: IncidentStore = app.state.incident_store
    csv_text = store.export_csv()
    return Response(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=ppe_audit_report.csv"},
    )


@app.get("/api/incidents/{incident_id}/snapshot")
def get_incident_snapshot(incident_id: int) -> FileResponse:
    """Serve the JPEG snapshot captured at the time of a violation incident."""
    store: IncidentStore = app.state.incident_store
    rec = store.get_incident(incident_id)
    if rec is None or not rec.snapshot_filename:
        raise HTTPException(status_code=404, detail="Incident snapshot not found.")
    img_path = store.snapshots_dir / rec.snapshot_filename
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Snapshot file missing on disk.")
    return FileResponse(path=img_path, media_type="image/jpeg")


@app.delete("/api/incidents")
def clear_incidents() -> dict[str, str]:
    """Clear all logged violation incidents and snapshot files."""
    store: IncidentStore = app.state.incident_store
    store.clear()
    return {"status": "cleared"}
