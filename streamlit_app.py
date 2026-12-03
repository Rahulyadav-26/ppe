"""Streamlit Control Center for YOLOv8n PPE Detection, ByteTrack, Multi-Cam RTSP, Counting, Zones & Audit."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import urllib.request
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import streamlit as st

try:
    import av
    from streamlit_webrtc import RTCConfiguration, WebRtcMode, webrtc_streamer

    WEBRTC_AVAILABLE = True
except ImportError:
    WEBRTC_AVAILABLE = False

from ppe_detector.alerts import AlertConfig, AlertDispatcher
from ppe_detector.audit import IncidentStore
from ppe_detector.config import (
    DEFAULT_ONNX_PATH,
    DEFAULT_SAMPLE_VIDEO,
    DEFAULT_WEIGHTS_PATH,
    PROJECT_ROOT,
    DetectorConfig,
    load_yaml_config,
)
from ppe_detector.counting import PRESET_LINES, LineCounter
from ppe_detector.engine import FrameAnalysis, PPEDetector
from ppe_detector.tracker import ZoneDwellTracker, create_tracker
from ppe_detector.video import open_video_capture, process_video_file
from ppe_detector.zones import PRESET_ZONES

st.set_page_config(
    page_title="PPE Guard AI — CCTV Safety Analytics",
    page_icon="🦺",
    layout="wide",
)

SECRET_ENV_KEYS = (
    "TELEGRAM_BOT_TOKEN",
    "TELEGRAM_CHAT_ID",
    "PPE_WEBHOOK_URL",
    "SMTP_HOST",
    "SMTP_PORT",
    "SMTP_USER",
    "SMTP_PASS",
    "ALERT_EMAIL_TO",
)


def sync_streamlit_secrets_to_env() -> None:
    """Copy alert credentials from st.secrets to os.environ when present."""
    try:
        secrets_obj = st.secrets
    except Exception:
        return
    for key in SECRET_ENV_KEYS:
        if os.environ.get(key):
            continue
        try:
            val = secrets_obj.get(key, "")
            if val:
                os.environ[key] = str(val)
        except Exception:
            continue


@st.cache_resource
def load_base_detector(weights_path: str) -> PPEDetector:
    det = PPEDetector(DetectorConfig(weights_path=Path(weights_path)))
    det.analyze_frame(np.zeros((320, 320, 3), dtype=np.uint8), annotate=False)
    return det


@st.cache_resource
def load_incident_store() -> IncidentStore:
    return IncidentStore()


@st.cache_resource
def load_alert_dispatcher() -> AlertDispatcher:
    sync_streamlit_secrets_to_env()
    return AlertDispatcher()


@st.cache_data(ttl=3600)
def get_ice_servers() -> list[dict]:
    """Build ICE server list safely (without crashing when st.secrets is absent)."""
    fallback_stun = [
        {"urls": ["stun:stun.l.google.com:19302"]},
        {"urls": ["stun:stun1.l.google.com:19302"]},
        {"urls": ["stun:stun.cloudflare.com:3478"]},
    ]
    try:
        metered_domain = st.secrets.get("METERED_DOMAIN", "")
        metered_key = st.secrets.get("METERED_API_KEY", "")
        turn_urls = st.secrets.get("TURN_URLS", "")
        turn_user = st.secrets.get("TURN_USERNAME", "")
        turn_pass = st.secrets.get("TURN_CREDENTIAL", "")
    except Exception:
        return fallback_stun

    if metered_domain and metered_key:
        try:
            url = f"https://{metered_domain}/api/v1/turn/credentials?apiKey={metered_key}"
            with urllib.request.urlopen(url, timeout=5) as resp:
                servers = json.loads(resp.read().decode("utf-8"))
                if isinstance(servers, list) and servers:
                    return servers
        except Exception:
            pass

    if turn_urls and turn_user and turn_pass:
        urls = [u.strip() for u in str(turn_urls).split(",") if u.strip()]
        return fallback_stun + [
            {"urls": urls, "username": str(turn_user), "credential": str(turn_pass)}
        ]

    return fallback_stun


def parse_custom_zone_json(raw_json: str) -> list[tuple[float, float]] | None:
    """Parse normalized polygon points [[x, y], ...] from JSON text."""
    if not raw_json or not raw_json.strip():
        return None
    try:
        parsed = json.loads(raw_json)
        if isinstance(parsed, list) and len(parsed) >= 3:
            pts: list[tuple[float, float]] = []
            for pt in parsed:
                if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                    pts.append(
                        (
                            max(0.0, min(1.0, float(pt[0]))),
                            max(0.0, min(1.0, float(pt[1]))),
                        )
                    )
            return pts if len(pts) >= 3 else None
    except Exception:
        return None
    return None


def dispatch_violation_alerts(
    dispatcher: AlertDispatcher | None,
    source: str,
    analysis: FrameAnalysis,
    annotated_frame: np.ndarray,
    enabled: bool = True,
    force: bool = False,
) -> None:
    """Dispatch external alerts for every non-compliant worker in an analyzed frame."""
    if not enabled or dispatcher is None or not dispatcher.has_any_channel:
        return
    if analysis.violation_count <= 0:
        return
    for p in analysis.persons:
        if not p.is_compliant and p.alerts:
            dispatcher.notify_violation(
                source=source,
                violations=" + ".join(p.alerts),
                track_id=p.worker_index,
                confidence=p.confidence,
                in_danger_zone=p.in_danger_zone,
                frame=annotated_frame,
                force=force,
            )


def extract_sample_frame(timestamp_sec: float = 9.0) -> np.ndarray | None:
    """Grab a single BGR frame from the bundled sample construction video."""
    if not DEFAULT_SAMPLE_VIDEO.exists():
        return None
    cap = cv2.VideoCapture(str(DEFAULT_SAMPLE_VIDEO))
    cap.set(cv2.CAP_PROP_POS_MSEC, timestamp_sec * 1000.0)
    ok, frame = cap.read()
    cap.release()
    return frame if ok and frame is not None else None


def run_quick_benchmark(weights_path: Path, imgsz: int = 640, runs: int = 10) -> dict[str, Any]:
    """Measure live CPU latency and FPS on a sample construction frame."""
    det = load_base_detector(str(weights_path))
    bench_det = det.clone_with_config(
        DetectorConfig(weights_path=weights_path, imgsz=imgsz, device="cpu")
    )
    frame = extract_sample_frame(1.5)
    if frame is None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    for _ in range(2):
        bench_det.analyze_frame(frame, annotate=False)

    latencies: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        bench_det.analyze_frame(frame, annotate=False)
        latencies.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(latencies, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "Runtime": "ONNX Runtime (.onnx)" if weights_path.suffix.lower() == ".onnx" else "PyTorch (.pt)",
        "Weights": weights_path.name,
        "Size (MB)": round(weights_path.stat().st_size / (1024 * 1024), 2),
        "Input Size": f"{imgsz}x{imgsz}",
        "Mean (ms)": round(mean_ms, 2),
        "p95 (ms)": round(float(np.percentile(arr, 95)), 2),
        "Measured FPS": round(1000.0 / max(1e-3, mean_ms), 1),
    }


class WebRTCInferenceManager:
    """Decoupled background YOLOv8n worker so WebRTC video stays smooth without queue lag."""

    def __init__(
        self,
        detector: PPEDetector,
        incident_store: IncidentStore,
        alert_dispatcher: AlertDispatcher,
        smoothing: int,
        backend: str,
        enable_alerts: bool = True,
    ) -> None:
        self.lock = threading.Lock()
        self.detector = detector
        self.incident_store = incident_store
        self.alert_dispatcher = alert_dispatcher
        self.smoothing = smoothing
        self.backend = backend
        self.enable_alerts = enable_alerts
        self._counting_line = (
            list(detector.config.counting_line) if detector.config.counting_line else None
        )
        self._counting_enabled = detector.config.counting_enabled
        self._danger_zone = (
            list(detector.config.danger_zone_points)
            if detector.config.danger_zone_points
            else None
        )
        self.tracker = create_tracker(
            backend=backend,
            smoothing_window=smoothing,
            max_misses=detector.config.max_misses,
        )
        self.line_counter = (
            LineCounter(
                detector.config.counting_line,
                in_label=detector.config.counting_in_label,
                out_label=detector.config.counting_out_label,
            )
            if detector.config.counting_enabled
            else None
        )
        self.dwell_tracker = (
            ZoneDwellTracker(detector.config.loitering_threshold_sec)
            if detector.config.danger_zone_points
            else None
        )
        self.latest_input: np.ndarray | None = None
        self.latest_analysis: FrameAnalysis | None = None
        self.latest_shape: tuple[int, int] | None = None
        self.new_frame_event = threading.Event()
        self._stop = False
        self._thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._thread.start()

    def update_config(
        self,
        detector: PPEDetector,
        smoothing: int,
        backend: str,
        enable_alerts: bool = True,
    ) -> None:
        with self.lock:
            self.detector = detector
            self.enable_alerts = enable_alerts
            if self.smoothing != smoothing or self.backend != backend:
                self.tracker = create_tracker(
                    backend=backend,
                    smoothing_window=smoothing,
                    max_misses=detector.config.max_misses,
                )
                self.smoothing = smoothing
                self.backend = backend

            new_line = (
                list(detector.config.counting_line) if detector.config.counting_line else None
            )
            if not detector.config.counting_enabled:
                self.line_counter = None
                self._counting_enabled = False
                self._counting_line = None
            elif (
                not self._counting_enabled
                or self.line_counter is None
                or new_line != self._counting_line
            ):
                self.line_counter = LineCounter(
                    detector.config.counting_line,
                    in_label=detector.config.counting_in_label,
                    out_label=detector.config.counting_out_label,
                )
                self._counting_enabled = True
                self._counting_line = new_line

            new_zone = (
                list(detector.config.danger_zone_points)
                if detector.config.danger_zone_points
                else None
            )
            if new_zone is None:
                self.dwell_tracker = None
                self._danger_zone = None
            elif self.dwell_tracker is None or new_zone != self._danger_zone:
                self.dwell_tracker = ZoneDwellTracker(detector.config.loitering_threshold_sec)
                self._danger_zone = new_zone
            else:
                self.dwell_tracker.loitering_threshold_sec = (
                    detector.config.loitering_threshold_sec
                )

    def clear_overlay(self) -> None:
        with self.lock:
            self.latest_analysis = None
            self.latest_shape = None
            self.latest_input = None

    def stop(self) -> None:
        self._stop = True
        self.new_frame_event.set()

    def __del__(self) -> None:
        self.stop()

    def _worker_loop(self) -> None:
        while not self._stop:
            if not self.new_frame_event.wait(timeout=1.0):
                continue
            self.new_frame_event.clear()
            with self.lock:
                frame = self.latest_input
                det = self.detector
                trk = self.tracker
                lc = self.line_counter
                dt = self.dwell_tracker
                alerts_on = self.enable_alerts
            if frame is None:
                continue
            try:
                _, analysis = det.analyze_frame(
                    frame,
                    annotate=False,
                    tracker=trk,
                    line_counter=lc,
                    dwell_tracker=dt,
                )
                if analysis.violation_count > 0:
                    snap = det.draw_annotations(frame, analysis)
                    self.incident_store.record_analysis(
                        source="browser-webrtc",
                        analysis=analysis,
                        annotated_frame=snap,
                    )
                    dispatch_violation_alerts(
                        self.alert_dispatcher,
                        "browser-webrtc",
                        analysis,
                        snap,
                        enabled=alerts_on,
                    )
                with self.lock:
                    self.latest_analysis = analysis
                    self.latest_shape = frame.shape[:2]
            except Exception:
                time.sleep(0.05)

    def submit_and_overlay(self, bgr: np.ndarray) -> np.ndarray:
        with self.lock:
            self.latest_input = bgr
            det = self.detector
            analysis = self.latest_analysis
            shape = self.latest_shape
        self.new_frame_event.set()
        if analysis is not None and shape == bgr.shape[:2]:
            return det.draw_annotations(bgr, analysis)
        return bgr


st.title("🦺 PPE Guard AI — CCTV Safety Compliance, Counting & Intrusion")
st.caption(
    "YOLOv8n (.pt / ONNX) + ByteTrack + Multi-Cam RTSP Wall + People Counting + Intrusion/Loitering + Telegram/Webhook Alerts"
)

default_cfg = DetectorConfig.from_yaml()

with st.sidebar:
    st.header("Detection & Tracker Settings")
    runtime_options = ["PyTorch (.pt — Fast & 320px WebRTC)"]
    if DEFAULT_ONNX_PATH.exists():
        runtime_options.append("ONNX Runtime (.onnx — 640px CPU)")
    runtime_options.append("Custom Weights Path")
    runtime_choice = st.selectbox("Model Runtime", options=runtime_options, index=0)

    if runtime_choice.startswith("PyTorch"):
        weights = str(DEFAULT_WEIGHTS_PATH)
    elif runtime_choice.startswith("ONNX"):
        weights = str(DEFAULT_ONNX_PATH)
    else:
        weights = st.text_input("Weights Path (.pt or .onnx)", value=str(default_cfg.weights_path))

    tracker_choice = st.selectbox(
        "Tracker Backend",
        options=["bytetrack", "custom_iou"],
        index=0 if default_cfg.tracking_backend == "bytetrack" else 1,
    )
    conf = st.slider("Confidence Threshold", 0.15, 0.75, float(default_cfg.conf_threshold), 0.05)
    iou = st.slider("NMS IoU Threshold", 0.25, 0.75, float(default_cfg.iou_threshold), 0.05)
    smoothing = st.slider("Temporal Smoothing (frames)", 1, 11, int(default_cfg.smoothing_window), 2)
    stride = st.selectbox("Video Frame Stride", options=[1, 2, 3], index=0)
    check_helmet = st.checkbox("Check Helmet", value=default_cfg.check_helmet)
    check_vest = st.checkbox("Check Safety Vest", value=default_cfg.check_vest)
    draw_trails = st.checkbox("Draw Worker Motion Trails", value=default_cfg.draw_trails)

    st.divider()
    st.subheader("Danger Zone & Loitering")
    zone_choice = st.selectbox(
        "Zone Preset",
        options=["none", "center", "left", "right", "custom"],
        index=0,
    )
    custom_zone_pts: list[tuple[float, float]] | None = None
    if zone_choice == "custom":
        custom_zone_raw = st.text_input(
            "Custom Polygon JSON (normalized 0–1)",
            value="[[0.20, 0.20], [0.80, 0.20], [0.80, 0.92], [0.20, 0.92]]",
        )
        custom_zone_pts = parse_custom_zone_json(custom_zone_raw)
        if custom_zone_pts is None:
            st.warning("Provide >=3 valid [x, y] normalized points.")
    active_zone_points = (
        custom_zone_pts if zone_choice == "custom" else PRESET_ZONES.get(zone_choice)
    )
    zone_only = st.checkbox("Alert only inside Danger Zone", value=default_cfg.danger_zone_only)
    loitering_sec = st.slider(
        "Loitering Alert (seconds)", 2, 20, int(default_cfg.loitering_threshold_sec), 1
    )

    st.divider()
    st.subheader("People Counting (Line)")
    counting_choice = st.selectbox(
        "Counting Tripwire",
        options=["none", "vertical_center", "horizontal_mid"],
        index=0,
    )

    st.divider()
    enable_external_alerts = st.checkbox(
        "Dispatch External Alerts (when configured)", value=True
    )

try:
    base_detector = load_base_detector(weights)
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

incident_store = load_incident_store()
alert_dispatcher = load_alert_dispatcher()
counting_enabled = counting_choice != "none"
counting_line = PRESET_LINES.get(counting_choice) if counting_enabled else None

detector = base_detector.clone_with_config(
    DetectorConfig(
        weights_path=Path(weights),
        conf_threshold=conf,
        iou_threshold=iou,
        imgsz=default_cfg.imgsz,
        device=default_cfg.device,
        check_helmet=check_helmet,
        check_vest=check_vest,
        strict_missing_ppe=default_cfg.strict_missing_ppe,
        draw_ppe_boxes=default_cfg.draw_ppe_boxes,
        tracking_backend=tracker_choice,
        smoothing_window=smoothing,
        draw_trails=draw_trails,
        max_misses=default_cfg.max_misses,
        danger_zone_points=active_zone_points,
        danger_zone_name=default_cfg.danger_zone_name,
        danger_zone_only=zone_only,
        loitering_threshold_sec=float(loitering_sec),
        counting_enabled=counting_enabled,
        counting_line=counting_line,
        counting_in_label=default_cfg.counting_in_label,
        counting_out_label=default_cfg.counting_out_label,
        rtsp_reconnect_delay_sec=default_cfg.rtsp_reconnect_delay_sec,
        rtsp_max_retries=default_cfg.rtsp_max_retries,
    )
)

with st.sidebar:
    ch_side = alert_dispatcher.get_status()["channels"]
    active_ch = [name.upper() for name, on in ch_side.items() if on]
    st.caption(
        f"Alert Channels: **{', '.join(active_ch) if active_ch else 'None (configure in Audit tab)'}**"
    )

(
    tab_video,
    tab_cam,
    tab_multicam,
    tab_image,
    tab_audit,
    tab_model,
) = st.tabs(
    [
        "🎬 Video Analytics",
        "🔴 Live Camera / RTSP",
        "📡 Multi-Cam Wall (4-Ch)",
        "🖼️ Image Inspector",
        "🚨 Incident Audit Log",
        "📊 Model & Benchmarks",
    ]
)

with tab_video:
    uploaded_video = st.file_uploader(
        "Upload a construction-site / CCTV video", type=["mp4", "mov", "avi", "mkv", "webm"]
    )
    show_live_preview = st.checkbox("Show live annotated frames while processing", value=True)
    c_btn1, c_btn2 = st.columns(2)
    run_uploaded = c_btn1.button(
        "▶ Process Uploaded Video",
        disabled=uploaded_video is None,
        type="primary",
    )
    use_sample = c_btn2.button("▶ Run Bundled Sample Construction Video")

    source_video_path: Path | None = None
    source_label = "streamlit-sample"
    if run_uploaded and uploaded_video is not None:
        tmp_dir = Path(tempfile.mkdtemp())
        tmp_in = tmp_dir / uploaded_video.name
        tmp_in.write_bytes(uploaded_video.read())
        source_video_path = tmp_in
        source_label = f"streamlit:{uploaded_video.name}"
    elif use_sample and DEFAULT_SAMPLE_VIDEO.exists():
        source_video_path = DEFAULT_SAMPLE_VIDEO

    if source_video_path is not None:
        out_path = Path(tempfile.mkdtemp()) / "ppe_output.mp4"
        bar = st.progress(0.0, text="Running YOLOv8n + ByteTrack PPE analytics...")
        live_slot = st.empty()
        frame_counter = {"n": 0}

        def on_progress(done: int, total: int) -> None:
            if total > 0:
                bar.progress(min(1.0, done / total), text=f"Processed {done}/{total} frames")

        def on_frame(annotated: np.ndarray, analysis: FrameAnalysis) -> None:
            if analysis.violation_count > 0:
                incident_store.record_analysis(
                    source=source_label,
                    analysis=analysis,
                    annotated_frame=annotated,
                )
            if not show_live_preview:
                return
            frame_counter["n"] += 1
            if frame_counter["n"] == 1 or frame_counter["n"] % 3 == 0:
                live_slot.image(
                    cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                    caption="Live Processing Preview",
                    width="stretch",
                )

        summary = process_video_file(
            detector=detector,
            input_path=source_video_path,
            output_path=out_path,
            frame_stride=int(stride),
            progress_callback=on_progress,
            frame_callback=on_frame,
            alert_dispatcher=alert_dispatcher if enable_external_alerts else None,
            source_label=source_label,
        )
        bar.empty()
        live_slot.empty()
        st.session_state["last_video_summary"] = summary
        st.session_state["last_video_bytes"] = out_path.read_bytes()

    if "last_video_summary" in st.session_state and "last_video_bytes" in st.session_state:
        summary = st.session_state["last_video_summary"]
        video_bytes = st.session_state["last_video_bytes"]

        if summary.frames_with_violations > 0:
            st.error("⚠️ VIOLATIONS DETECTED: " + " | ".join(summary.alerts_triggered))
        else:
            st.success("✅ All tracked workers remained PPE compliant.")

        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("Unique Workers", summary.unique_workers_tracked)
        c2.metric("Unique Violators", summary.unique_violators_tracked)
        c3.metric("No-Helmet Frames", summary.frames_with_no_helmet)
        c4.metric("No-Vest Frames", summary.frames_with_no_vest)
        c5.metric("Line IN / OUT", f"{summary.line_in_count} / {summary.line_out_count}")
        c6.metric("Compliance Rate", f"{summary.compliance_rate_pct}%")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Zone Intrusion Frames", summary.intrusion_frames)
        m2.metric("Loitering Frames", summary.loitering_frames)
        m3.metric("Avg Inference", f"{summary.avg_inference_ms} ms")
        m4.metric("Tracker Backend", summary.tracking_backend)

        st.video(video_bytes)

        if summary.timeline:
            st.subheader("Frame-by-Frame Compliance Timeline")
            df_tl = pd.DataFrame(summary.timeline).set_index("frame")[["workers", "violations"]]
            st.area_chart(df_tl)

        dl1, dl2 = st.columns(2)
        dl1.download_button(
            "⬇ Download Annotated Video (.mp4)",
            data=video_bytes,
            file_name="ppe_annotated.mp4",
            mime="video/mp4",
        )
        dl2.download_button(
            "⬇ Export Video JSON Report",
            data=json.dumps(asdict(summary), indent=2),
            file_name="ppe_video_report.json",
            mime="application/json",
        )

with tab_cam:
    cam_mode = st.radio(
        "Camera Source",
        options=[
            "🌐 Browser Live Webcam (Cloud & Local)",
            "📡 RTSP CCTV Stream",
            "📸 Browser Snapshot (Single Frame)",
            "💻 Local Server Camera (/dev/video0)",
        ],
        horizontal=True,
    )

    if cam_mode.startswith("🌐"):
        if not WEBRTC_AVAILABLE:
            st.error(
                "WebRTC live streaming requires `streamlit-webrtc` and `av`. "
                "Install them or use Browser Snapshot mode."
            )
        else:
            speed_choice = st.selectbox(
                "Live Camera Speed / Accuracy",
                options=[
                    "⚡ Fast (320px — Smooth on Cloud)",
                    "⚖️ Balanced (416px)",
                    "🎯 High Detail (640px — Best on Local CPU/GPU)",
                ],
                index=0,
            )
            cam_imgsz = 320 if "320" in speed_choice else (416 if "416" in speed_choice else 640)
            cam_detector = base_detector.clone_with_config(
                DetectorConfig(
                    weights_path=Path(weights),
                    conf_threshold=conf,
                    iou_threshold=iou,
                    imgsz=cam_imgsz,
                    check_helmet=check_helmet,
                    check_vest=check_vest,
                    tracking_backend=tracker_choice,
                    smoothing_window=smoothing,
                    draw_trails=draw_trails,
                    max_misses=default_cfg.max_misses,
                    danger_zone_points=active_zone_points,
                    danger_zone_name=default_cfg.danger_zone_name,
                    danger_zone_only=zone_only,
                    loitering_threshold_sec=float(loitering_sec),
                    counting_enabled=counting_enabled,
                    counting_line=counting_line,
                    counting_in_label=default_cfg.counting_in_label,
                    counting_out_label=default_cfg.counting_out_label,
                )
            )
            if "webrtc_mgr" not in st.session_state:
                st.session_state["webrtc_mgr"] = WebRTCInferenceManager(
                    detector=cam_detector,
                    incident_store=incident_store,
                    alert_dispatcher=alert_dispatcher,
                    smoothing=smoothing,
                    backend=tracker_choice,
                    enable_alerts=enable_external_alerts,
                )
            mgr: WebRTCInferenceManager = st.session_state["webrtc_mgr"]
            mgr.update_config(
                cam_detector,
                smoothing,
                tracker_choice,
                enable_alerts=enable_external_alerts,
            )

            def webrtc_video_callback(frame: "av.VideoFrame") -> "av.VideoFrame":
                bgr = frame.to_ndarray(format="bgr24")
                annotated = mgr.submit_and_overlay(bgr)
                return av.VideoFrame.from_ndarray(annotated, format="bgr24")

            rtc_config = RTCConfiguration({"iceServers": get_ice_servers()})
            webrtc_streamer(
                key="ppe-live-webrtc",
                mode=WebRtcMode.SENDRECV,
                rtc_configuration=rtc_config,
                video_frame_callback=webrtc_video_callback,
                on_video_ended=mgr.clear_overlay,
                media_stream_constraints={
                    "video": {
                        "width": {"ideal": 480, "max": 640},
                        "height": {"ideal": 360, "max": 480},
                        "frameRate": {"ideal": 15, "max": 20},
                    },
                    "audio": False,
                },
                video_html_attrs={
                    "autoPlay": True,
                    "controls": False,
                    "muted": True,
                    "playsInline": True,
                    "style": {"width": "100%"},
                },
                async_processing=False,
                sendback_audio=False,
            )

    elif cam_mode.startswith("📡"):
        rtsp_url = st.text_input(
            "RTSP / CCTV Stream URL",
            placeholder="rtsp://user:pass@camera-ip:554/stream1",
        )
        run_rtsp = st.toggle("▶ Connect & Monitor RTSP Stream")
        rtsp_alert_slot = st.empty()
        rtsp_slot = st.empty()
        if run_rtsp and rtsp_url.strip():
            cap = open_video_capture(rtsp_url.strip())
            if not cap.isOpened():
                st.error(f"Cannot connect to RTSP stream: {rtsp_url}")
            else:
                tracker = create_tracker(
                    backend=tracker_choice,
                    smoothing_window=smoothing,
                    max_misses=default_cfg.max_misses,
                )
                lc = (
                    LineCounter(
                        counting_line,
                        in_label=default_cfg.counting_in_label,
                        out_label=default_cfg.counting_out_label,
                    )
                    if counting_enabled
                    else None
                )
                dt = (
                    ZoneDwellTracker(float(loitering_sec))
                    if active_zone_points
                    else None
                )
                idx = 0
                try:
                    while run_rtsp:
                        if int(stride) > 1 and idx > 0 and (idx % int(stride)) != 0:
                            if cap.grab():
                                idx += 1
                                continue
                        ok, frame = cap.read()
                        if not ok:
                            rtsp_alert_slot.warning("RTSP dropped, reconnecting...")
                            cap.release()
                            time.sleep(max(0.5, default_cfg.rtsp_reconnect_delay_sec))
                            cap = open_video_capture(rtsp_url.strip())
                            continue
                        idx += 1
                        annotated, analysis = detector.analyze_frame(
                            frame,
                            annotate=True,
                            tracker=tracker,
                            line_counter=lc,
                            dwell_tracker=dt,
                        )
                        if analysis.violation_count > 0:
                            incident_store.record_analysis(
                                source="streamlit-rtsp",
                                analysis=analysis,
                                annotated_frame=annotated,
                            )
                            dispatch_violation_alerts(
                                alert_dispatcher,
                                "streamlit-rtsp",
                                analysis,
                                annotated,
                                enabled=enable_external_alerts,
                            )
                            rtsp_alert_slot.error(" | ".join(analysis.alert_messages))
                        else:
                            rtsp_alert_slot.success(
                                f"✅ Workers: {analysis.worker_count} | IN: {analysis.line_in_count} OUT: {analysis.line_out_count}"
                            )
                        rtsp_slot.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), width="stretch")
                finally:
                    cap.release()

    elif cam_mode.startswith("📸"):
        cam_img = st.camera_input("Capture webcam frame")
        if cam_img is not None:
            sig = (cam_img.name, cam_img.size)
            arr = np.frombuffer(cam_img.read(), dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            annotated, analysis = detector.analyze_frame(frame, annotate=True)
            if st.session_state.get("last_snap_logged") != sig:
                st.session_state["last_snap_logged"] = sig
                if analysis.violation_count > 0:
                    incident_store.record_analysis(
                        source="browser-snapshot",
                        analysis=analysis,
                        annotated_frame=annotated,
                        bypass_cooldown=True,
                    )
                    dispatch_violation_alerts(
                        alert_dispatcher,
                        "browser-snapshot",
                        analysis,
                        annotated,
                        enabled=enable_external_alerts,
                    )
            if analysis.violation_count > 0:
                st.error(" | ".join(analysis.alert_messages))
            else:
                st.success(f"✅ {analysis.worker_count} workers detected, all compliant.")
            st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), width="stretch")

    else:
        cam_index = st.number_input("Webcam Device Index", min_value=0, max_value=5, value=0, step=1)
        run_live_cam = st.toggle("🔴 Start Local OpenCV Webcam")
        live_alert_slot = st.empty()
        live_cam_slot = st.empty()

        if run_live_cam:
            cap = open_video_capture(int(cam_index))
            if not cap.isOpened():
                st.warning(
                    f"No physical camera found on the server at index {int(cam_index)}. "
                    "Use **🌐 Browser Live Webcam**, **📡 RTSP CCTV Stream**, or **📸 Browser Snapshot** instead."
                )
            else:
                tracker = create_tracker(
                    backend=tracker_choice,
                    smoothing_window=smoothing,
                    max_misses=default_cfg.max_misses,
                )
                lc = (
                    LineCounter(
                        counting_line,
                        in_label=default_cfg.counting_in_label,
                        out_label=default_cfg.counting_out_label,
                    )
                    if counting_enabled
                    else None
                )
                dt = ZoneDwellTracker(float(loitering_sec)) if active_zone_points else None
                try:
                    while run_live_cam:
                        ok, frame = cap.read()
                        if not ok:
                            st.warning("Lost webcam frame stream.")
                            break
                        annotated, analysis = detector.analyze_frame(
                            frame,
                            annotate=True,
                            tracker=tracker,
                            line_counter=lc,
                            dwell_tracker=dt,
                        )
                        if analysis.violation_count > 0:
                            incident_store.record_analysis(
                                source="streamlit-webcam",
                                analysis=analysis,
                                annotated_frame=annotated,
                            )
                            dispatch_violation_alerts(
                                alert_dispatcher,
                                "streamlit-webcam",
                                analysis,
                                annotated,
                                enabled=enable_external_alerts,
                            )
                            live_alert_slot.error(" | ".join(analysis.alert_messages))
                        elif analysis.worker_count > 0:
                            live_alert_slot.success(f"✅ Workers: {analysis.worker_count} | SAFE")
                        else:
                            live_alert_slot.info("Scanning for workers...")
                        live_cam_slot.image(
                            cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                            width="stretch",
                        )
                finally:
                    cap.release()

with tab_multicam:
    st.subheader("📡 Multi-Camera CCTV Command Wall (Up to 4 Concurrent Channels)")
    st.caption(
        "Each active camera runs an isolated ByteTrack tracker, Danger Zone ROI, Loitering timer, and Line Counter."
    )

    mc_ctrl1, mc_ctrl2 = st.columns([2, 1])
    mc_speed = mc_ctrl1.selectbox(
        "Multi-Cam Inference Resolution",
        options=["⚡ Fast (320px — Recommended for 2–4 Cams on CPU)", "🎯 Detailed (640px)"],
        index=0,
    )
    mc_max_ticks = mc_ctrl2.number_input(
        "Max Ticks (0 = Continuous until stopped)",
        min_value=0,
        max_value=2000,
        value=120,
        step=30,
    )

    cam_configs: list[dict[str, Any]] = []
    cfg_cols = st.columns(4)
    for cam_idx, col in enumerate(cfg_cols, start=1):
        with col:
            st.markdown(f"**CAM {cam_idx}**")
            default_src = 1 if cam_idx <= 2 else 0
            src_type = st.selectbox(
                "Source",
                options=["Off", "Bundled Sample Loop", "RTSP / HTTP URL"],
                index=default_src,
                key=f"mc_src_{cam_idx}",
            )
            rtsp_val = ""
            if src_type == "RTSP / HTTP URL":
                rtsp_val = st.text_input(
                    "Stream URL",
                    placeholder="rtsp://user:pass@ip:554/stream",
                    key=f"mc_url_{cam_idx}",
                )
            cam_zone = st.selectbox(
                "Zone",
                options=["none", "center", "left", "right"],
                index=1 if cam_idx == 1 else 0,
                key=f"mc_zone_{cam_idx}",
            )
            cam_line = st.selectbox(
                "Line Count",
                options=["none", "vertical_center", "horizontal_mid"],
                index=1 if cam_idx == 1 else 0,
                key=f"mc_line_{cam_idx}",
            )
            cam_configs.append(
                {
                    "cam_id": f"CAM-{cam_idx}",
                    "src_type": src_type,
                    "rtsp_url": rtsp_val.strip(),
                    "zone": cam_zone,
                    "line": cam_line,
                }
            )

    run_multicam = st.toggle("▶ Start 4-Ch CCTV Wall", value=False)
    mc_status_slot = st.empty()

    grid_r1 = st.columns(2)
    grid_r2 = st.columns(2)
    tile_slots = []
    for idx_tile, tile_col in enumerate(grid_r1 + grid_r2, start=1):
        with tile_col:
            head_slot = st.empty()
            img_slot = st.empty()
            foot_slot = st.empty()
            head_slot.markdown(f"**CAM-{idx_tile}** — Idle")
            tile_slots.append((head_slot, img_slot, foot_slot))

    if run_multicam:
        active_specs = [
            (i, c)
            for i, c in enumerate(cam_configs)
            if c["src_type"] == "Bundled Sample Loop"
            or (c["src_type"] == "RTSP / HTTP URL" and c["rtsp_url"])
        ]
        if not active_specs:
            mc_status_slot.warning("Enable at least one channel (Sample Loop or valid RTSP URL).")
        else:
            mc_imgsz = 320 if "320" in mc_speed else 640
            states: list[dict[str, Any]] = []
            try:
                for slot_idx, c in active_specs:
                    src_arg: str = (
                        str(DEFAULT_SAMPLE_VIDEO)
                        if c["src_type"] == "Bundled Sample Loop"
                        else c["rtsp_url"]
                    )
                    cap = open_video_capture(src_arg)
                    if not cap.isOpened():
                        tile_slots[slot_idx][0].error(f"{c['cam_id']} — Failed to open stream")
                        continue
                    # Offset sample video start slightly per channel so tiles show distinct scenes
                    if c["src_type"] == "Bundled Sample Loop":
                        cap.set(cv2.CAP_PROP_POS_MSEC, (slot_idx * 3200.0) % 10000.0)
                    zone_pts = PRESET_ZONES.get(c["zone"])
                    cnt_on = c["line"] != "none"
                    cnt_pts = PRESET_LINES.get(c["line"]) if cnt_on else None
                    cam_det = base_detector.clone_with_config(
                        DetectorConfig(
                            weights_path=Path(weights),
                            conf_threshold=conf,
                            iou_threshold=iou,
                            imgsz=mc_imgsz,
                            check_helmet=check_helmet,
                            check_vest=check_vest,
                            tracking_backend=tracker_choice,
                            smoothing_window=smoothing,
                            draw_trails=draw_trails,
                            max_misses=default_cfg.max_misses,
                            danger_zone_points=zone_pts,
                            danger_zone_only=zone_only,
                            loitering_threshold_sec=float(loitering_sec),
                            counting_enabled=cnt_on,
                            counting_line=cnt_pts,
                        )
                    )
                    states.append(
                        {
                            "slot_idx": slot_idx,
                            "cfg": c,
                            "src_arg": src_arg,
                            "is_sample": c["src_type"] == "Bundled Sample Loop",
                            "cap": cap,
                            "detector": cam_det,
                            "tracker": create_tracker(
                                backend=tracker_choice,
                                smoothing_window=smoothing,
                                max_misses=default_cfg.max_misses,
                            ),
                            "line_counter": LineCounter(cnt_pts) if cnt_on else None,
                            "dwell_tracker": (
                                ZoneDwellTracker(float(loitering_sec)) if zone_pts else None
                            ),
                            "frame_idx": 0,
                        }
                    )

                if states:
                    mc_status_slot.info(
                        f"Streaming {len(states)} active CCTV channel(s) — toggle off above to stop."
                    )
                    tick = 0
                    while run_multicam and (mc_max_ticks == 0 or tick < int(mc_max_ticks)):
                        tick += 1
                        for st_cam in states:
                            cap = st_cam["cap"]
                            if int(stride) > 1:
                                for _ in range(int(stride) - 1):
                                    cap.grab()
                            ok, frame = cap.read()
                            if not ok:
                                if st_cam["is_sample"]:
                                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                                    st_cam["tracker"].reset()
                                    if st_cam["line_counter"] is not None:
                                        st_cam["line_counter"].reset()
                                    if st_cam["dwell_tracker"] is not None:
                                        st_cam["dwell_tracker"].reset()
                                    ok, frame = cap.read()
                                else:
                                    cap.release()
                                    time.sleep(0.3)
                                    st_cam["cap"] = open_video_capture(st_cam["src_arg"])
                                    ok, frame = st_cam["cap"].read()
                            if not ok or frame is None:
                                continue

                            st_cam["frame_idx"] += 1
                            annotated, analysis = st_cam["detector"].analyze_frame(
                                frame,
                                annotate=True,
                                tracker=st_cam["tracker"],
                                line_counter=st_cam["line_counter"],
                                dwell_tracker=st_cam["dwell_tracker"],
                            )
                            cam_id = st_cam["cfg"]["cam_id"]
                            if analysis.violation_count > 0:
                                incident_store.record_analysis(
                                    source=f"multicam-{cam_id}",
                                    analysis=analysis,
                                    annotated_frame=annotated,
                                )
                                dispatch_violation_alerts(
                                    alert_dispatcher,
                                    f"multicam-{cam_id}",
                                    analysis,
                                    annotated,
                                    enabled=enable_external_alerts,
                                )

                            head_s, img_s, foot_s = tile_slots[st_cam["slot_idx"]]
                            badge = (
                                f"🚨 {cam_id} — {' | '.join(analysis.alert_messages)}"
                                if analysis.violation_count > 0
                                else f"✅ {cam_id} — SAFE ({analysis.worker_count} workers)"
                            )
                            head_s.markdown(f"**{badge}**")
                            img_s.image(
                                cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), width="stretch"
                            )
                            foot_s.caption(
                                f"Tracker: `{analysis.tracking_backend}` | Unique: `{analysis.unique_workers_tracked}` | "
                                f"Line IN/OUT: `{analysis.line_in_count}/{analysis.line_out_count}` | "
                                f"Infer: `{analysis.inference_ms} ms`"
                            )
                    if mc_max_ticks > 0 and tick >= int(mc_max_ticks):
                        mc_status_slot.success(
                            f"Completed {tick} Multi-Cam ticks. Toggle off and on again to restart."
                        )
            finally:
                for st_cam in states:
                    try:
                        st_cam["cap"].release()
                    except Exception:
                        pass

with tab_image:
    img_col1, img_col2 = st.columns([3, 1])
    uploaded_img = img_col1.file_uploader(
        "Upload an image", type=["jpg", "jpeg", "png", "webp"]
    )
    use_sample_frame = img_col2.button("🧪 Inspect Sample Violation Scene")
    if use_sample_frame:
        st.session_state["inspect_sample_img"] = True
    elif uploaded_img is not None:
        st.session_state["inspect_sample_img"] = False

    target_frame: np.ndarray | None = None
    target_name = "sample_violation_9s.jpg"
    target_sig: Any = None

    if uploaded_img is not None and not st.session_state.get("inspect_sample_img", False):
        target_name = uploaded_img.name
        target_sig = (
            uploaded_img.name,
            uploaded_img.size,
            weights,
            conf,
            iou,
            check_helmet,
            check_vest,
            zone_choice,
            zone_only,
        )
        arr = np.frombuffer(uploaded_img.read(), dtype=np.uint8)
        target_frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    elif st.session_state.get("inspect_sample_img", False):
        target_frame = extract_sample_frame(9.0)
        target_sig = (
            "sample_9s",
            weights,
            conf,
            iou,
            check_helmet,
            check_vest,
            zone_choice,
            zone_only,
        )

    if target_frame is not None:
        annotated, analysis = detector.analyze_frame(target_frame, annotate=True)
        if st.session_state.get("last_img_logged") != target_sig:
            st.session_state["last_img_logged"] = target_sig
            if analysis.violation_count > 0:
                incident_store.record_analysis(
                    source=f"streamlit-image:{target_name}",
                    analysis=analysis,
                    annotated_frame=annotated,
                    bypass_cooldown=True,
                )
                dispatch_violation_alerts(
                    alert_dispatcher,
                    f"streamlit-image:{target_name}",
                    analysis,
                    annotated,
                    enabled=enable_external_alerts,
                )
        if analysis.violation_count > 0:
            st.error(" | ".join(analysis.alert_messages))
        else:
            st.success(f"✅ {analysis.worker_count} workers detected, all compliant.")

        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), width="stretch")

        im1, im2, im3, im4 = st.columns(4)
        im1.metric("Workers Detected", analysis.worker_count)
        im2.metric("Compliant", analysis.compliant_count)
        im3.metric("Violations", analysis.violation_count)
        im4.metric("Inference Latency", f"{analysis.inference_ms} ms")

        if analysis.persons:
            worker_rows = [
                {
                    "Worker ID": f"#{p.worker_index}",
                    "Status": "SAFE" if p.is_compliant else "VIOLATION",
                    "Helmet": "OK" if p.has_helmet else ("MISSING" if p.missing_helmet else "Skipped"),
                    "Vest": "OK" if p.has_vest else ("MISSING" if p.missing_vest else "Skipped"),
                    "In Danger Zone": "YES" if p.in_danger_zone else "NO",
                    "Confidence": round(p.confidence, 3),
                    "Alerts": ", ".join(p.alerts) if p.alerts else "None",
                }
                for p in analysis.persons
            ]
            st.dataframe(pd.DataFrame(worker_rows), width="stretch", hide_index=True)

with tab_audit:
    stats = incident_store.get_stats()
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Total Incidents", stats["total_incidents"])
    s2.metric("No Helmet", stats["no_helmet_incidents"])
    s3.metric("No Vest", stats["no_vest_incidents"])
    s4.metric("Danger Zone Breaches", stats["danger_zone_incidents"])

    alert_stat = alert_dispatcher.get_status()
    ch = alert_stat["channels"]
    ac1, ac2 = st.columns([3, 1])
    ac1.caption(
        f"External Alert Channels — Telegram: **{'ON' if ch['telegram'] else 'OFF'}** | "
        f"Webhook: **{'ON' if ch['webhook'] else 'OFF'}** | "
        f"Email: **{'ON' if ch['email'] else 'OFF'}**"
    )
    if ac2.button("🔔 Send Test Alert"):
        if not alert_dispatcher.has_any_channel:
            st.warning(
                "No external alert channel active. Set secrets or configure Telegram/Webhook below."
            )
        else:
            test_frame = extract_sample_frame(9.0)
            if test_frame is not None:
                test_frame, _ = detector.analyze_frame(test_frame, annotate=True)
            queued = alert_dispatcher.notify_violation(
                source="streamlit-manual-test",
                violations="NO HELMET + TEST ALERT",
                track_id=1,
                confidence=0.95,
                in_danger_zone=True,
                frame=test_frame,
                force=True,
            )
            time.sleep(0.35)
            st.success("Test alert dispatched!" if queued else "Alert queue busy.")
            alert_stat = alert_dispatcher.get_status()

    with st.expander("⚙️ Configure Session Alert Channels (Telegram / Webhook / Email)"):
        with st.form("alert_cfg_form"):
            f1, f2 = st.columns(2)
            tg_token_in = f1.text_input(
                "Telegram Bot Token",
                value=alert_dispatcher.config.telegram_bot_token,
                type="password",
            )
            tg_chat_in = f2.text_input(
                "Telegram Chat ID",
                value=alert_dispatcher.config.telegram_chat_id,
            )
            wh_url_in = st.text_input(
                "Webhook URL (Slack / Discord / n8n)",
                value=alert_dispatcher.config.webhook_url,
                type="password",
            )
            e1, e2, e3, e4 = st.columns(4)
            smtp_host_in = e1.text_input("SMTP Host", value=alert_dispatcher.config.smtp_host or "smtp.gmail.com")
            smtp_port_in = e2.number_input("SMTP Port", value=int(alert_dispatcher.config.smtp_port or 587), step=1)
            smtp_user_in = e3.text_input("SMTP User", value=alert_dispatcher.config.smtp_user)
            smtp_pass_in = e4.text_input("SMTP Pass", value=alert_dispatcher.config.smtp_pass, type="password")
            email_to_in = st.text_input("Alert Recipient Email", value=alert_dispatcher.config.email_to)
            apply_alert_btn = st.form_submit_button("Save Session Alert Channels")
            if apply_alert_btn:
                new_cfg = AlertConfig(
                    cooldown_seconds=alert_dispatcher.config.cooldown_seconds,
                    telegram_enabled=bool(tg_token_in.strip() and tg_chat_in.strip()),
                    telegram_bot_token=tg_token_in.strip(),
                    telegram_chat_id=tg_chat_in.strip(),
                    webhook_enabled=bool(wh_url_in.strip()),
                    webhook_url=wh_url_in.strip(),
                    email_enabled=bool(
                        smtp_host_in.strip()
                        and smtp_user_in.strip()
                        and smtp_pass_in.strip()
                        and email_to_in.strip()
                    ),
                    smtp_host=smtp_host_in.strip(),
                    smtp_port=int(smtp_port_in),
                    smtp_user=smtp_user_in.strip(),
                    smtp_pass=smtp_pass_in.strip(),
                    email_to=email_to_in.strip(),
                )
                alert_dispatcher.update_config(new_cfg)
                st.success("Session alert configuration updated.")
                st.rerun()

    if alert_stat["recent_deliveries"]:
        with st.expander("📬 Recent External Alert Deliveries", expanded=False):
            st.dataframe(pd.DataFrame(alert_stat["recent_deliveries"]), width="stretch", hide_index=True)

    f_col, dl_col, clr_col = st.columns([2, 1, 1])
    violation_filter = f_col.selectbox(
        "Filter by Violation Type",
        options=["All Violations", "NO HELMET", "NO VEST", "INTRUSION", "LOITERING"],
        index=0,
    )
    dl_col.download_button(
        "⬇ Export CSV Report",
        data=incident_store.export_csv(),
        file_name="ppe_audit_report.csv",
        mime="text/csv",
    )
    if clr_col.button("Clear Audit Log"):
        incident_store.clear()
        st.rerun()

    filter_arg = None if violation_filter == "All Violations" else violation_filter
    records = incident_store.list_incidents(limit=40, violation_type=filter_arg)
    if not records:
        st.info("No matching violation incidents logged yet.")
    else:
        for rec in records[:15]:
            cols = st.columns([1, 3])
            snap_file = (
                incident_store.snapshots_dir / rec.snapshot_filename
                if rec.snapshot_filename
                else None
            )
            if snap_file and snap_file.exists():
                cols[0].image(str(snap_file), width="stretch")
            zone_badge = " | **[DANGER ZONE]**" if rec.in_danger_zone else ""
            cols[1].markdown(
                f"**{rec.violations}** — `ID #{rec.track_id}` (`{rec.source}`){zone_badge}  \n"
                f"Time: `{rec.created_at}` | Confidence: `{rec.confidence}`"
            )

with tab_model:
    st.subheader("📊 YOLOv8n Model Diagnostics & Live Benchmark")
    diag = detector.get_model_diagnostics()
    d1, d2, d3, d4, d5 = st.columns(5)
    d1.metric("Architecture", diag["architecture"])
    d2.metric("Weights Size", f"{diag['weights_size_mb']} MB")
    d3.metric("Parameters", f"{diag['parameters']:,}" if diag["parameters"] else "ONNX Graph")
    d4.metric("Input Size", f"{diag['input_size']}px")
    d5.metric("OpenCV / Torch", f"{diag['opencv_version']} / {diag['torch_version'].split('+')[0]}")

    st.caption(f"Active Classes: `{', '.join(diag['classes'].values())}`")

    bench_col1, bench_col2 = st.columns([1, 3])
    bench_imgsz = bench_col1.selectbox("Benchmark Image Size", options=[320, 640], index=1)
    if bench_col2.button("⚡ Run Live CPU Benchmark (.pt vs .onnx, 10 runs)"):
        with st.spinner("Running warmup and measuring PyTorch vs ONNX latency..."):
            bench_rows = []
            if DEFAULT_WEIGHTS_PATH.exists():
                bench_rows.append(run_quick_benchmark(DEFAULT_WEIGHTS_PATH, imgsz=int(bench_imgsz), runs=10))
            if DEFAULT_ONNX_PATH.exists():
                bench_rows.append(run_quick_benchmark(DEFAULT_ONNX_PATH, imgsz=int(bench_imgsz), runs=10))
            st.session_state["live_benchmark_rows"] = bench_rows

    if "live_benchmark_rows" in st.session_state and st.session_state["live_benchmark_rows"]:
        st.dataframe(
            pd.DataFrame(st.session_state["live_benchmark_rows"]),
            width="stretch",
            hide_index=True,
        )

    arch_img = PROJECT_ROOT / "docs" / "architecture.png"
    results_img = PROJECT_ROOT / "docs" / "results.png"
    results_csv = PROJECT_ROOT / "docs" / "results.csv"

    if arch_img.exists():
        with st.expander("🏗️ System Architecture Pipeline", expanded=True):
            st.image(str(arch_img), caption="PPE Guard AI End-to-End Pipeline", width="stretch")

    if results_img.exists() or results_csv.exists():
        with st.expander("📈 Training Curves & Epoch Metrics (train_mask_colab3 — 30 epochs)", expanded=False):
            if results_img.exists():
                st.image(str(results_img), caption="YOLOv8n Training & Validation Curves", width="stretch")
            if results_csv.exists():
                st.dataframe(pd.read_csv(results_csv), width="stretch", hide_index=True)

    failures_dir = PROJECT_ROOT / "docs" / "failures"
    failures_md = PROJECT_ROOT / "docs" / "failures.md"
    if failures_dir.exists():
        with st.expander("🔬 Empirical Failure Mode Analysis (Low Light, Scale, Blur, Occlusion)", expanded=False):
            case_files = sorted(failures_dir.glob("*.jpg"))
            if case_files:
                f_cols = st.columns(min(3, len(case_files)))
                for idx_f, fpath in enumerate(case_files):
                    f_cols[idx_f % len(f_cols)].image(str(fpath), caption=fpath.stem, width="stretch")
            if failures_md.exists():
                st.markdown(failures_md.read_text(encoding="utf-8"))

    with st.expander("📝 Active Central Configuration (config.yaml)", expanded=False):
        st.json(load_yaml_config())
