"""FastAPI server for YOLOv8n PPE detection (video upload, live WebSocket/MJPEG, ROI zones, audit log)."""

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
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.jobs import VideoJobManager, VideoJobRecord
from app.schemas import (
    HealthResponse,
    ImageDetectionResponse,
    IncidentListResponse,
    IncidentResponse,
    SystemInfoResponse,
    TimelinePoint,
    VideoJobResponse,
    VideoSummarySchema,
)
from ppe_detector.audit import IncidentStore
from ppe_detector.config import (
    DEFAULT_SAMPLE_VIDEO,
    DEFAULT_WEIGHTS_PATH,
    PROJECT_ROOT,
    DetectorConfig,
)
from ppe_detector.engine import PPEDetector
from ppe_detector.tracker import WorkerTracker
from ppe_detector.video import iter_mjpeg_frames, process_video_file
from ppe_detector.zones import PRESET_ZONES

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
STATIC_DIR = Path(__file__).resolve().parent / "static"
RUNTIME_DIR = PROJECT_ROOT / "outputs" / "api_jobs"
UPLOAD_DIR = PROJECT_ROOT / "uploads"


def _get_weights_path() -> Path:
    env_path = os.environ.get("PPE_WEIGHTS_PATH")
    return Path(env_path) if env_path else DEFAULT_WEIGHTS_PATH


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


def _build_detector_for_params(
    base: PPEDetector,
    conf: float = 0.30,
    iou: float = 0.45,
    check_helmet: bool = True,
    check_vest: bool = True,
    enable_tracking: bool = True,
    smoothing_window: int = 5,
    draw_trails: bool = True,
    zone_points: list[tuple[float, float]] | None = None,
    zone_name: str = "High-Risk Zone",
    danger_zone_only: bool = False,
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
            smoothing_window=max(1, min(15, smoothing_window)),
            draw_trails=draw_trails,
            danger_zone_points=zone_points,
            danger_zone_name=zone_name,
            danger_zone_only=danger_zone_only,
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
    weights = _get_weights_path()
    detector = PPEDetector(DetectorConfig(weights_path=weights))
    detector.analyze_frame(np.zeros((320, 320, 3), dtype=np.uint8), annotate=False)
    incident_store = IncidentStore()
    job_manager = VideoJobManager(
        detector=detector,
        work_dir=RUNTIME_DIR,
        incident_store=incident_store,
    )
    application.state.detector = detector
    application.state.incident_store = incident_store
    application.state.job_manager = job_manager
    try:
        yield
    finally:
        job_manager.shutdown()
        incident_store.close()


app = FastAPI(
    title="PPE Guard AI — Industrial Safety Vision API",
    description="YOLOv8n + Multi-Object Tracker + Safety Zone ROI + Incident Audit Backend.",
    version="2.0.0",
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

    annotated, analysis = detector.analyze_frame(img, annotate=True)

    if log_incident and analysis.violation_count > 0:
        store: IncidentStore = app.state.incident_store
        store.record_analysis(
            source=f"image:{file.filename or 'upload'}",
            analysis=analysis,
            annotated_frame=annotated,
            bypass_cooldown=True,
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
    annotated, analysis = detector.analyze_frame(img, annotate=True)
    if analysis.violation_count > 0:
        store: IncidentStore = app.state.incident_store
        store.record_analysis(
            source="browser-webcam",
            analysis=analysis,
            annotated_frame=annotated,
        )

    ok, encoded = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode frame.")

    summary = detector.to_summary_dict(analysis)
    summary["annotated_image_base64"] = base64.b64encode(encoded.tobytes()).decode("ascii")
    return ImageDetectionResponse(**summary)


def _save_upload_to_disk(upload: UploadFile, content: bytes) -> Path:
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded video file is empty.")
    ext = Path(upload.filename or "upload.mp4").suffix.lower() or ".mp4"
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format '{ext}'. Allowed: {sorted(ALLOWED_VIDEO_EXTENSIONS)}",
        )
    dest = UPLOAD_DIR / f"{uuid.uuid4().hex[:12]}{ext}"
    dest.write_bytes(content)
    return dest


@app.post("/api/detect/video", response_model=VideoJobResponse, status_code=202)
async def upload_video_async(
    file: UploadFile = File(...),
    conf: float = Form(0.30),
    iou: float = Form(0.45),
    check_helmet: bool = Form(True),
    check_vest: bool = Form(True),
    stride: int = Form(1),
    smoothing: int = Form(5),
    draw_trails: bool = Form(True),
    zone_preset: str = Form("none"),
    zone_points: str = Form(""),
    danger_zone_only: bool = Form(False),
) -> VideoJobResponse:
    """Upload a video file and queue asynchronous YOLOv8n PPE processing."""
    content = await file.read()
    saved_path = _save_upload_to_disk(file, content)
    zone_pts = _parse_zone_points(zone_preset, zone_points)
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
        smoothing_window=max(1, min(15, smoothing)),
        draw_trails=draw_trails,
        danger_zone_points=zone_pts,
        danger_zone_only=danger_zone_only,
    )
    return _to_job_response(rec)


@app.post("/api/detect/video/sync")
async def upload_video_sync(
    file: UploadFile = File(...),
    conf: float = Form(0.30),
    iou: float = Form(0.45),
    check_helmet: bool = Form(True),
    check_vest: bool = Form(True),
    stride: int = Form(1),
    zone_preset: str = Form("none"),
    zone_points: str = Form(""),
    danger_zone_only: bool = Form(False),
) -> FileResponse:
    """Upload a video and directly receive the annotated H.264 MP4 response."""
    content = await file.read()
    saved_path = _save_upload_to_disk(file, content)
    out_path = RUNTIME_DIR / f"sync_{uuid.uuid4().hex[:10]}.mp4"
    zone_pts = _parse_zone_points(zone_preset, zone_points)
    detector = _build_detector_for_params(
        app.state.detector,
        conf=conf,
        iou=iou,
        check_helmet=check_helmet,
        check_vest=check_vest,
        zone_points=zone_pts,
        danger_zone_only=danger_zone_only,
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
    smoothing: int = Form(5),
    draw_trails: bool = Form(True),
    zone_preset: str = Form("none"),
    zone_points: str = Form(""),
    danger_zone_only: bool = Form(False),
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
        smoothing_window=max(1, min(15, smoothing)),
        draw_trails=draw_trails,
        danger_zone_points=zone_pts,
        danger_zone_only=danger_zone_only,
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
    zone_preset: str = Query("none"),
) -> StreamingResponse:
    """Stream live annotated MJPEG frames from the sample construction video."""
    if not DEFAULT_SAMPLE_VIDEO.exists():
        raise HTTPException(status_code=404, detail="Sample video not found.")
    zone_pts = _parse_zone_points(zone_preset)
    detector = _build_detector_for_params(
        app.state.detector,
        conf=conf,
        check_helmet=check_helmet,
        check_vest=check_vest,
        zone_points=zone_pts,
    )
    return StreamingResponse(
        iter_mjpeg_frames(
            detector=detector,
            source=DEFAULT_SAMPLE_VIDEO,
            loop=loop,
            max_frames=max_frames,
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
    zone_preset: str = Query("none"),
) -> StreamingResponse:
    """Stream live annotated MJPEG frames directly from the local webcam."""
    zone_pts = _parse_zone_points(zone_preset)
    detector = _build_detector_for_params(
        app.state.detector,
        conf=conf,
        check_helmet=check_helmet,
        check_vest=check_vest,
        zone_points=zone_pts,
    )
    return StreamingResponse(
        iter_mjpeg_frames(
            detector=detector,
            source=camera,
            loop=False,
            max_frames=max_frames,
        ),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.websocket("/ws/live")
async def websocket_live_stream(websocket: WebSocket) -> None:
    """Stream synchronized JPEG frames and live PPE compliance telemetry via WebSocket."""
    await websocket.accept()
    params = websocket.query_params
    source_kind = params.get("source", "demo")
    camera_idx = int(params.get("camera", "0"))
    conf = float(params.get("conf", "0.30"))
    iou = float(params.get("iou", "0.45"))
    check_helmet = params.get("check_helmet", "true").lower() == "true"
    check_vest = params.get("check_vest", "true").lower() == "true"
    smoothing = int(params.get("smoothing", "5"))
    draw_trails = params.get("draw_trails", "true").lower() == "true"
    zone_preset = params.get("zone_preset", "none")
    zone_points_raw = params.get("zone_points", "")
    danger_zone_only = params.get("danger_zone_only", "false").lower() == "true"
    max_frames_param = params.get("max_frames")
    max_frames = int(max_frames_param) if max_frames_param else None

    zone_pts = _parse_zone_points(zone_preset, zone_points_raw)
    detector = _build_detector_for_params(
        app.state.detector,
        conf=conf,
        iou=iou,
        check_helmet=check_helmet,
        check_vest=check_vest,
        enable_tracking=True,
        smoothing_window=smoothing,
        draw_trails=draw_trails,
        zone_points=zone_pts,
        danger_zone_only=danger_zone_only,
    )
    store: IncidentStore = app.state.incident_store

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[dict | None] = asyncio.Queue(maxsize=2)
    stop_event = threading.Event()

    def producer() -> None:
        cap_source: int | str = (
            camera_idx if source_kind == "webcam" else str(DEFAULT_SAMPLE_VIDEO)
        )
        cap = cv2.VideoCapture(cap_source)
        if not cap.isOpened():
            loop.call_soon_threadsafe(
                queue.put_nowait,
                {"type": "error", "detail": f"Cannot open live source: {source_kind}"},
            )
            loop.call_soon_threadsafe(queue.put_nowait, None)
            return

        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if src_fps <= 1.0 or src_fps > 60.0:
            src_fps = 25.0
        target_interval = 1.0 / src_fps if source_kind != "webcam" else 0.0
        tracker = WorkerTracker(smoothing_window=detector.config.smoothing_window)
        emitted = 0
        last_tick = time.perf_counter()

        def _push(pkt: dict | None) -> None:
            if queue.full():
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            queue.put_nowait(pkt)

        try:
            while not stop_event.is_set():
                t0 = time.perf_counter()
                ok, frame = cap.read()
                if not ok:
                    if source_kind != "webcam":
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        tracker.reset()
                        continue
                    break

                annotated, analysis = detector.analyze_frame(
                    frame, annotate=True, tracker=tracker
                )
                logged = []
                if analysis.violation_count > 0:
                    logged = [
                        rec.to_dict()
                        for rec in store.record_analysis(
                            source=f"live-{source_kind}",
                            analysis=analysis,
                            annotated_frame=annotated,
                        )
                    ]

                ok_enc, buf = cv2.imencode(
                    ".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 78]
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
                        "fps": fps_live,
                        "frame_base64": base64.b64encode(buf.tobytes()).decode("ascii"),
                        "new_incidents": logged,
                    }
                )

                loop.call_soon_threadsafe(_push, payload)
                emitted += 1
                if max_frames is not None and emitted >= max_frames:
                    break

                if target_interval > 0.0:
                    elapsed = time.perf_counter() - t0
                    if elapsed < target_interval:
                        time.sleep(target_interval - elapsed)
        finally:
            cap.release()
            loop.call_soon_threadsafe(_push, None)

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
