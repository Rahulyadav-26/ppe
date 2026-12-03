"""Streamlit Control Center for YOLOv8n PPE Detection, Tracking, Safety Zones & Audit."""

from __future__ import annotations

import json
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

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

from ppe_detector.audit import IncidentStore
from ppe_detector.config import DEFAULT_SAMPLE_VIDEO, DEFAULT_WEIGHTS_PATH, DetectorConfig
from ppe_detector.engine import FrameAnalysis, PPEDetector
from ppe_detector.tracker import WorkerTracker
from ppe_detector.video import process_video_file
from ppe_detector.zones import PRESET_ZONES

st.set_page_config(
    page_title="PPE Guard AI — YOLOv8n Safety Detection",
    page_icon="🦺",
    layout="wide",
)


@st.cache_resource
def load_base_detector(weights_path: str) -> PPEDetector:
    det = PPEDetector(DetectorConfig(weights_path=Path(weights_path)))
    det.analyze_frame(np.zeros((320, 320, 3), dtype=np.uint8), annotate=False)
    return det


@st.cache_resource
def load_incident_store() -> IncidentStore:
    return IncidentStore()


@st.cache_data(ttl=3600)
def get_ice_servers() -> list[dict]:
    """Build ICE server list (reads optional Metered/custom TURN creds from st.secrets)."""
    fallback_stun = [
        {"urls": ["stun:stun.l.google.com:19302"]},
        {"urls": ["stun:stun1.l.google.com:19302"]},
        {"urls": ["stun:stun.cloudflare.com:3478"]},
    ]
    try:
        secrets = st.secrets
    except Exception:
        return fallback_stun

    # 1. Dynamic Metered.ca TURN API (free 20 GB/mo account)
    metered_domain = secrets.get("METERED_DOMAIN", "")
    metered_key = secrets.get("METERED_API_KEY", "")
    if metered_domain and metered_key:
        try:
            url = f"https://{metered_domain}/api/v1/turn/credentials?apiKey={metered_key}"
            with urllib.request.urlopen(url, timeout=5) as resp:
                servers = json.loads(resp.read().decode("utf-8"))
                if isinstance(servers, list) and servers:
                    return servers
        except Exception:
            pass

    # 2. Static TURN credentials in Streamlit Secrets
    turn_urls = secrets.get("TURN_URLS", "")
    turn_user = secrets.get("TURN_USERNAME", "")
    turn_pass = secrets.get("TURN_CREDENTIAL", "")
    if turn_urls and turn_user and turn_pass:
        urls = [u.strip() for u in str(turn_urls).split(",") if u.strip()]
        return fallback_stun + [
            {"urls": urls, "username": str(turn_user), "credential": str(turn_pass)}
        ]

    return fallback_stun


class WebRTCInferenceManager:
    """Decoupled background YOLOv8n worker so WebRTC video stays smooth without queue lag."""

    def __init__(
        self,
        detector: PPEDetector,
        incident_store: IncidentStore,
        smoothing: int,
    ) -> None:
        self.lock = threading.Lock()
        self.detector = detector
        self.incident_store = incident_store
        self.smoothing = smoothing
        self.tracker = WorkerTracker(smoothing_window=smoothing)
        self.latest_input: np.ndarray | None = None
        self.latest_analysis: FrameAnalysis | None = None
        self.latest_shape: tuple[int, int] | None = None
        self.new_frame_event = threading.Event()
        self._stop = False
        self._thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._thread.start()

    def update_config(self, detector: PPEDetector, smoothing: int) -> None:
        with self.lock:
            self.detector = detector
            if self.smoothing != smoothing:
                self.tracker = WorkerTracker(smoothing_window=smoothing)
                self.smoothing = smoothing

    def clear_overlay(self) -> None:
        with self.lock:
            self.latest_analysis = None
            self.latest_shape = None
            self.latest_input = None

    def _worker_loop(self) -> None:
        while not self._stop:
            if not self.new_frame_event.wait(timeout=1.0):
                continue
            self.new_frame_event.clear()
            with self.lock:
                frame = self.latest_input
                det = self.detector
                trk = self.tracker
            if frame is None:
                continue
            try:
                _, analysis = det.analyze_frame(frame, annotate=False, tracker=trk)
                if analysis.violation_count > 0:
                    snap = det.draw_annotations(frame, analysis)
                    self.incident_store.record_analysis(
                        source="browser-webrtc",
                        analysis=analysis,
                        annotated_frame=snap,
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


st.title("🦺 PPE Guard AI — Safety Compliance & Tracking")
st.caption(
    "YOLOv8n + Multi-Object Worker Tracker + Danger Zone ROI + Automated Incident Audit"
)

with st.sidebar:
    st.header("Detection & Tracker Settings")
    weights = st.text_input("Model Weights (.pt)", value=str(DEFAULT_WEIGHTS_PATH))
    conf = st.slider("Confidence Threshold", 0.15, 0.75, 0.30, 0.05)
    iou = st.slider("NMS IoU Threshold", 0.25, 0.75, 0.45, 0.05)
    smoothing = st.slider("Temporal Smoothing (frames)", 1, 11, 5, 2)
    stride = st.selectbox("Video Frame Stride", options=[1, 2, 3], index=0)
    check_helmet = st.checkbox("Check Helmet", value=True)
    check_vest = st.checkbox("Check Safety Vest", value=True)
    draw_trails = st.checkbox("Draw Worker Motion Trails", value=True)

    st.divider()
    st.subheader("Danger Zone (ROI)")
    zone_choice = st.selectbox("Zone Preset", options=["none", "center", "left", "right"], index=0)
    zone_only = st.checkbox("Alert only inside Danger Zone", value=False)

base_detector = load_base_detector(weights)
incident_store = load_incident_store()
detector = base_detector.clone_with_config(
    DetectorConfig(
        weights_path=Path(weights),
        conf_threshold=conf,
        iou_threshold=iou,
        check_helmet=check_helmet,
        check_vest=check_vest,
        smoothing_window=smoothing,
        draw_trails=draw_trails,
        danger_zone_points=PRESET_ZONES.get(zone_choice),
        danger_zone_only=zone_only,
    )
)

tab_video, tab_cam, tab_image, tab_audit = st.tabs(
    ["🎬 Video Analytics", "🔴 Live Webcam", "🖼️ Image Inspector", "🚨 Incident Audit Log"]
)

with tab_video:
    uploaded_video = st.file_uploader(
        "Upload a construction-site video", type=["mp4", "mov", "avi", "mkv", "webm"]
    )
    show_live_preview = st.checkbox("Show live annotated frames while processing", value=True)
    use_sample = st.button("▶ Run Bundled Sample Construction Video")

    source_video_path: Path | None = None
    source_label = "streamlit-sample"
    if uploaded_video is not None:
        tmp_in = Path(tempfile.mkdtemp()) / uploaded_video.name
        tmp_in.write_bytes(uploaded_video.read())
        source_video_path = tmp_in
        source_label = f"streamlit:{uploaded_video.name}"
    elif use_sample and DEFAULT_SAMPLE_VIDEO.exists():
        source_video_path = DEFAULT_SAMPLE_VIDEO

    if source_video_path is not None:
        out_path = Path(tempfile.mkdtemp()) / "ppe_output.mp4"
        bar = st.progress(0.0, text="Running YOLOv8n PPE detection + tracking...")
        live_slot = st.empty()
        frame_counter = {"n": 0}

        def on_progress(done: int, total: int) -> None:
            if total > 0:
                bar.progress(min(1.0, done / total), text=f"Processed {done}/{total} frames")

        def on_frame(annotated: np.ndarray, analysis) -> None:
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
                    use_container_width=True,
                )

        summary = process_video_file(
            detector=detector,
            input_path=source_video_path,
            output_path=out_path,
            frame_stride=int(stride),
            progress_callback=on_progress,
            frame_callback=on_frame,
        )
        bar.empty()
        live_slot.empty()

        if summary.frames_with_violations > 0:
            st.error("⚠️ PPE VIOLATIONS DETECTED: " + " | ".join(summary.alerts_triggered))
        else:
            st.success("✅ All tracked workers remained PPE compliant.")

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Unique Workers", summary.unique_workers_tracked)
        c2.metric("Unique Violators", summary.unique_violators_tracked)
        c3.metric("No-Helmet Frames", summary.frames_with_no_helmet)
        c4.metric("No-Vest Frames", summary.frames_with_no_vest)
        c5.metric("Compliance Rate", f"{summary.compliance_rate_pct}%")

        video_bytes = out_path.read_bytes()
        st.video(video_bytes)

        if summary.timeline:
            st.subheader("Frame-by-Frame Compliance Timeline")
            df_tl = pd.DataFrame(summary.timeline).set_index("frame")[["workers", "violations"]]
            st.area_chart(df_tl)

        st.download_button(
            "⬇ Download Annotated Video (.mp4)",
            data=video_bytes,
            file_name="ppe_annotated.mp4",
            mime="video/mp4",
        )

with tab_cam:
    cam_mode = st.radio(
        "Camera Source",
        options=[
            "🌐 Browser Live Webcam (Cloud & Local)",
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
                    smoothing_window=smoothing,
                    draw_trails=draw_trails,
                    danger_zone_points=PRESET_ZONES.get(zone_choice),
                    danger_zone_only=zone_only,
                )
            )
            st.caption(
                "Streams live browser camera frames via WebRTC with decoupled async YOLOv8n inference for lag-free video. "
                "Click **START** and allow camera permission."
            )
            if "webrtc_mgr" not in st.session_state:
                st.session_state["webrtc_mgr"] = WebRTCInferenceManager(
                    detector=cam_detector,
                    incident_store=incident_store,
                    smoothing=smoothing,
                )
            mgr: WebRTCInferenceManager = st.session_state["webrtc_mgr"]
            mgr.update_config(cam_detector, smoothing)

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
            st.info(
                "Active violations from the live feed are logged automatically — view evidence in the **Incident Audit Log** tab."
            )
            with st.expander("WebRTC stuck on 'Connection is taking longer than expected'?"):
                st.markdown(
                    """
                    - **Brave Browser Users:** Brave Shields blocks WebRTC UDP candidates by default. Click the **Brave Lion icon** (or go to `brave://settings/privacy` → set **WebRTC IP Handling Policy** to *Default*) or try **Chrome / Edge**.
                    - **Strict Wi-Fi / Mobile CGNAT:** Cloud WebRTC behind symmetric NAT needs a **TURN relay**. Create a free account at [metered.ca](https://www.metered.ca/) (20 GB/month free, no card) and add `METERED_DOMAIN` + `METERED_API_KEY` (or `TURN_URLS`, `TURN_USERNAME`, `TURN_CREDENTIAL`) in Streamlit **App Settings → Secrets**.
                    - **Instant Alternative:** Switch to **📸 Browser Snapshot** above (works over standard HTTPS without WebRTC).
                    """
                )

    elif cam_mode.startswith("📸"):
        cam_img = st.camera_input("Capture webcam frame")
        if cam_img is not None:
            arr = np.frombuffer(cam_img.read(), dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            annotated, analysis = detector.analyze_frame(frame, annotate=True)
            if analysis.violation_count > 0:
                incident_store.record_analysis(
                    source="browser-snapshot",
                    analysis=analysis,
                    annotated_frame=annotated,
                    bypass_cooldown=True,
                )
                st.error(" | ".join(analysis.alert_messages))
            else:
                st.success(f"✅ {analysis.worker_count} workers detected, all compliant.")
            st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)

    else:
        cam_index = st.number_input("Webcam Device Index", min_value=0, max_value=5, value=0, step=1)
        run_live_cam = st.toggle("🔴 Start Local OpenCV Webcam")
        live_alert_slot = st.empty()
        live_cam_slot = st.empty()

        if run_live_cam:
            cap = cv2.VideoCapture(int(cam_index))
            if not cap.isOpened():
                st.warning(
                    f"No physical camera found on the server at index {int(cam_index)}. "
                    "Cloud servers (like Streamlit Community Cloud) do not have a `/dev/video0` webcam attached — "
                    "use **🌐 Browser Live Webcam (Cloud & Local)** or **📸 Browser Snapshot** instead."
                )
            else:
                tracker = WorkerTracker(smoothing_window=smoothing)
                try:
                    while run_live_cam:
                        ok, frame = cap.read()
                        if not ok:
                            st.warning("Lost webcam frame stream.")
                            break
                        annotated, analysis = detector.analyze_frame(
                            frame, annotate=True, tracker=tracker
                        )
                        if analysis.violation_count > 0:
                            incident_store.record_analysis(
                                source="streamlit-webcam",
                                analysis=analysis,
                                annotated_frame=annotated,
                            )
                            live_alert_slot.error(" | ".join(analysis.alert_messages))
                        elif analysis.worker_count > 0:
                            live_alert_slot.success(f"✅ Workers: {analysis.worker_count} | SAFE")
                        else:
                            live_alert_slot.info("Scanning for workers...")
                        live_cam_slot.image(
                            cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                            use_container_width=True,
                        )
                finally:
                    cap.release()

with tab_image:
    uploaded_img = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"])
    if uploaded_img is not None:
        arr = np.frombuffer(uploaded_img.read(), dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        annotated, analysis = detector.analyze_frame(frame, annotate=True)
        if analysis.violation_count > 0:
            incident_store.record_analysis(
                source=f"streamlit-image:{uploaded_img.name}",
                analysis=analysis,
                annotated_frame=annotated,
                bypass_cooldown=True,
            )
            st.error(" | ".join(analysis.alert_messages))
        else:
            st.success(f"✅ {analysis.worker_count} workers detected, all compliant.")
        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)

with tab_audit:
    stats = incident_store.get_stats()
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Total Incidents", stats["total_incidents"])
    s2.metric("No Helmet", stats["no_helmet_incidents"])
    s3.metric("No Vest", stats["no_vest_incidents"])
    s4.metric("Danger Zone Breaches", stats["danger_zone_incidents"])

    col_dl, col_clr = st.columns([1, 1])
    col_dl.download_button(
        "⬇ Export CSV Report",
        data=incident_store.export_csv(),
        file_name="ppe_audit_report.csv",
        mime="text/csv",
    )
    if col_clr.button("Clear Audit Log"):
        incident_store.clear()
        st.rerun()

    records = incident_store.list_incidents(limit=30)
    if not records:
        st.info("No violation incidents logged yet.")
    else:
        for rec in records[:12]:
            cols = st.columns([1, 3])
            snap_file = (
                incident_store.snapshots_dir / rec.snapshot_filename
                if rec.snapshot_filename
                else None
            )
            if snap_file and snap_file.exists():
                cols[0].image(str(snap_file), use_container_width=True)
            cols[1].markdown(
                f"**{rec.violations}** — `ID #{rec.track_id}` (`{rec.source}`)  \n"
                f"Time: `{rec.created_at}` | Confidence: `{rec.confidence}`"
            )
