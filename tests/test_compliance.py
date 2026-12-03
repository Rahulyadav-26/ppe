"""Isolated unit and integration tests for PPE compliance, ByteTrack, counting, zones, alerts, and FastAPI."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

import app.main as app_main
from ppe_detector.alerts import AlertConfig, AlertDispatcher
from ppe_detector.audit import IncidentStore
from ppe_detector.config import (
    DEFAULT_SAMPLE_VIDEO,
    DEFAULT_WEIGHTS_PATH,
    DetectorConfig,
    normalize_class_name,
)
from ppe_detector.counting import LineCounter
from ppe_detector.engine import FrameAnalysis, PPEDetector, RawDetection, evaluate_compliance
from ppe_detector.tracker import ByteTrackWorkerTracker, WorkerTracker, ZoneDwellTracker
from ppe_detector.zones import PRESET_ZONES, SafetyZone


def test_class_name_normalization() -> None:
    assert normalize_class_name("Person") == "person"
    assert normalize_class_name("worker") == "person"
    assert normalize_class_name("Hardhat") == "helmet"
    assert normalize_class_name("safety_helmet") == "helmet"
    assert normalize_class_name("NO-Hardhat") == "no_helmet"
    assert normalize_class_name("no helmet") == "no_helmet"
    assert normalize_class_name("Safety Vest") == "vest"
    assert normalize_class_name("NO-Safety Vest") == "no_vest"
    assert normalize_class_name("machinery") == "other"


def test_compliance_compliant_and_violating_workers() -> None:
    cfg = DetectorConfig(weights_path=DEFAULT_WEIGHTS_PATH)
    detections = [
        RawDetection((50, 100, 250, 500), "Person", "person", 0.92),
        RawDetection((110, 95, 190, 165), "Hardhat", "helmet", 0.89),
        RawDetection((90, 200, 220, 380), "Safety Vest", "vest", 0.90),
        RawDetection((350, 100, 550, 500), "Person", "person", 0.91),
        RawDetection((410, 95, 490, 165), "Hardhat", "helmet", 0.87),
        RawDetection((380, 200, 510, 380), "NO-Safety Vest", "no_vest", 0.84),
    ]
    assessments, standalone = evaluate_compliance(detections, cfg)
    assert len(assessments) == 2
    assert standalone == []

    assert assessments[0].is_compliant is True
    assert assessments[0].alerts == []
    assert assessments[1].is_compliant is False
    assert assessments[1].missing_vest is True
    assert assessments[1].alerts == ["NO VEST"]


def test_compliance_strict_missing_without_negative_classes() -> None:
    cfg = DetectorConfig(weights_path=DEFAULT_WEIGHTS_PATH, strict_missing_ppe=True)
    detections = [RawDetection((100, 100, 300, 500), "Person", "person", 0.90)]
    assessments, _ = evaluate_compliance(detections, cfg)
    assert len(assessments) == 1
    assert assessments[0].missing_helmet is True
    assert assessments[0].missing_vest is True
    assert assessments[0].alerts == ["NO HELMET", "NO VEST"]


def test_worker_tracker_persistent_ids_and_temporal_smoothing() -> None:
    tracker = WorkerTracker(smoothing_window=5)
    r1 = tracker.update([((100, 100, 220, 400), False, False), ((400, 100, 520, 400), False, False)])
    r2 = tracker.update([((105, 102, 225, 402), False, False), ((395, 102, 515, 402), False, False)])
    assert [x[0] for x in r1] == [1, 2]
    assert [x[0] for x in r2] == [1, 2]

    r3 = tracker.update([((108, 102, 228, 402), True, False), ((395, 102, 515, 402), False, False)])
    assert r3[0][0] == 1
    assert r3[0][1] is False
    assert len(tracker.unique_workers_seen) == 2


def test_bytetrack_worker_tracker_persistent_ids() -> None:
    tracker = ByteTrackWorkerTracker(smoothing_window=3)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    r1 = tracker.update(
        [((100, 100, 220, 420), False, False, 0.91), ((600, 100, 720, 420), True, False, 0.88)],
        frame=frame,
    )
    r2 = tracker.update(
        [((106, 102, 226, 422), False, False, 0.90), ((595, 102, 715, 422), True, False, 0.87)],
        frame=frame,
    )
    assert [x[0] for x in r1] == [x[0] for x in r2]
    assert r2[0][1] is False
    assert r2[1][1] is True
    assert len(tracker.unique_workers_seen) == 2


def test_line_counter_in_out_crossings() -> None:
    counter = LineCounter(line_points_norm=[(0.50, 0.10), (0.50, 0.90)], debounce_frames=3)
    # Worker 1 crosses left-to-right (x=400 -> x=560 in 1000x1000 frame)
    counter.update([(1, (350, 200, 450, 600))], 1000, 1000)
    stats1 = counter.update([(1, (510, 200, 610, 600))], 1000, 1000)
    assert stats1.out_count + stats1.in_count == 1
    first_in = stats1.in_count
    first_out = stats1.out_count

    # Advance debounce frames and cross back in the opposite direction
    for _ in range(4):
        counter.update([(1, (510, 200, 610, 600))], 1000, 1000)
    stats2 = counter.update([(1, (350, 200, 450, 600))], 1000, 1000)
    assert stats2.in_count + stats2.out_count == 2
    assert (stats2.in_count != first_in) or (stats2.out_count != first_out)


def test_zone_roi_and_loitering_dwell_timer() -> None:
    zone = SafetyZone(name="Center", points_norm=PRESET_ZONES["center"])
    assert zone.contains_person((400, 300, 550, 700), 1000, 1000) is True
    assert zone.contains_person((10, 300, 120, 700), 1000, 1000) is False

    dwell = ZoneDwellTracker(loitering_threshold_sec=5.0)
    sec0, loiter0 = dwell.update(1, True, 10.0)
    assert sec0 == 0.0 and loiter0 is False
    sec1, loiter1 = dwell.update(1, True, 13.0)
    assert sec1 == 3.0 and loiter1 is False
    sec2, loiter2 = dwell.update(1, True, 15.5)
    assert sec2 == 5.5 and loiter2 is True
    # Exit past grace period resets timer
    sec3, loiter3 = dwell.update(1, False, 18.0)
    assert sec3 == 0.0 and loiter3 is False


def test_danger_zone_only_does_not_count_outside_violators() -> None:
    detector = PPEDetector(
        DetectorConfig(
            weights_path=DEFAULT_WEIGHTS_PATH,
            danger_zone_only=True,
            danger_zone_points=[(0.01, 0.01), (0.05, 0.01), (0.05, 0.05), (0.01, 0.05)],
        )
    )
    cap = cv2.VideoCapture(str(DEFAULT_SAMPLE_VIDEO))
    cap.set(cv2.CAP_PROP_POS_MSEC, 9000)
    ok, frame = cap.read()
    cap.release()
    assert ok

    tracker = ByteTrackWorkerTracker(smoothing_window=3)
    _, analysis = detector.analyze_frame(frame, annotate=False, tracker=tracker)
    assert analysis.worker_count >= 1
    assert analysis.violation_count == 0
    assert analysis.unique_violators_tracked == 0


def test_config_yaml_loads_cleanly() -> None:
    cfg = DetectorConfig.from_yaml()
    assert cfg.tracking_backend in ("bytetrack", "custom_iou")
    assert cfg.loitering_threshold_sec >= 1.0
    assert cfg.weights_path.exists()


def test_incident_store_deduplication_standalone_and_csv(tmp_path: Path) -> None:
    store = IncidentStore(
        db_path=tmp_path / "audit.db",
        snapshots_dir=tmp_path / "snaps",
        cooldown_seconds=10.0,
    )
    detector = PPEDetector(DetectorConfig(weights_path=DEFAULT_WEIGHTS_PATH))
    cap = cv2.VideoCapture(str(DEFAULT_SAMPLE_VIDEO))
    cap.set(cv2.CAP_PROP_POS_MSEC, 9000)
    ok, frame = cap.read()
    cap.release()
    assert ok

    annotated, analysis = detector.analyze_frame(frame, annotate=True)
    first = store.record_analysis("test-clip", analysis, annotated)
    second = store.record_analysis("test-clip", analysis, annotated)
    assert len(first) >= 1
    assert second == []

    # Verify standalone violation alerts (no person bbox) are also persisted
    standalone_only = FrameAnalysis(
        persons=[],
        ppe_detections=[],
        standalone_alerts=[((10.0, 10.0, 60.0, 60.0), "NO HELMET", 0.88)],
        worker_count=0,
        compliant_count=0,
        violation_count=1,
        no_helmet_count=1,
        no_vest_count=0,
        danger_zone_breaches=0,
        unique_workers_tracked=0,
        unique_violators_tracked=0,
        alert_messages=["⚠️ NO HELMET (1)"],
        inference_ms=5.0,
    )
    standalone_recs = store.record_analysis("standalone-cam", standalone_only, annotated)
    assert len(standalone_recs) == 1
    assert standalone_recs[0].violations == "NO HELMET"

    csv_data = store.export_csv()
    assert "NO HELMET" in csv_data
    assert first[0].snapshot_filename is not None
    assert (tmp_path / "snaps" / first[0].snapshot_filename).exists()
    store.close()


def test_alert_dispatcher_telegram_and_webhook_mocked() -> None:
    cfg = AlertConfig(
        cooldown_seconds=10.0,
        telegram_enabled=True,
        telegram_bot_token="fake-token",
        telegram_chat_id="12345",
        webhook_enabled=True,
        webhook_url="https://example.com/hook",
    )
    dispatcher = AlertDispatcher(config=cfg)
    mock_resp = MagicMock(is_success=True, status_code=200)
    with patch("ppe_detector.alerts.httpx.Client") as mock_client_cls:
        mock_client_cls.return_value.__enter__.return_value.post.return_value = mock_resp
        queued = dispatcher.notify_violation(
            source="cam-1",
            violations="NO HELMET + INTRUSION",
            track_id=3,
            confidence=0.92,
            in_danger_zone=True,
            frame=np.zeros((120, 160, 3), dtype=np.uint8),
        )
        assert queued is True
        time.sleep(0.25)
        # Cooldown blocks duplicate within window
        dup = dispatcher.notify_violation(
            source="cam-1",
            violations="NO HELMET + INTRUSION",
            track_id=3,
            confidence=0.92,
        )
        assert dup is False

    status = dispatcher.get_status()
    assert status["channels"]["telegram"] is True
    assert status["channels"]["webhook"] is True
    assert len(status["recent_deliveries"]) == 2

    dispatcher.update_config(AlertConfig())
    assert dispatcher.has_any_channel is False
    dispatcher.close()


def _extract_frame_bytes(video_path: Path, timestamp_sec: float) -> bytes:
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_MSEC, timestamp_sec * 1000.0)
    ok, frame = cap.read()
    cap.release()
    assert ok and frame is not None
    ok_enc, buf = cv2.imencode(".jpg", frame)
    assert ok_enc
    return buf.tobytes()


def test_real_model_inference_on_sample_scenes() -> None:
    detector = PPEDetector(DetectorConfig(weights_path=DEFAULT_WEIGHTS_PATH))
    cap = cv2.VideoCapture(str(DEFAULT_SAMPLE_VIDEO))
    cap.set(cv2.CAP_PROP_POS_MSEC, 1500)
    ok1, f1 = cap.read()
    cap.set(cv2.CAP_PROP_POS_MSEC, 5000)
    ok2, f2 = cap.read()
    cap.set(cv2.CAP_PROP_POS_MSEC, 9000)
    ok3, f3 = cap.read()
    cap.release()

    assert ok1 and ok2 and ok3
    _, a1 = detector.analyze_frame(f1)
    assert a1.worker_count >= 2
    assert a1.compliant_count >= 2

    _, a2 = detector.analyze_frame(f2)
    assert a2.worker_count == 2
    assert a2.compliant_count == 1
    assert a2.no_vest_count >= 1

    _, a3 = detector.analyze_frame(f3)
    assert a3.no_helmet_count >= 1
    assert a3.no_vest_count >= 1


def test_streamlit_get_ice_servers_without_secrets() -> None:
    import streamlit_app

    servers = streamlit_app.get_ice_servers()
    assert isinstance(servers, list) and len(servers) >= 1
    assert any("stun:" in str(s) for s in servers)

    parsed_poly = streamlit_app.parse_custom_zone_json("[[0.1, 0.1], [0.9, 0.1], [0.9, 0.9]]")
    assert parsed_poly == [(0.1, 0.1), (0.9, 0.1), (0.9, 0.9)]
    assert streamlit_app.parse_custom_zone_json("invalid") is None


def test_onnx_runtime_inference_on_sample_frame() -> None:
    from ppe_detector.config import DEFAULT_ONNX_PATH

    if not DEFAULT_ONNX_PATH.exists():
        return
    detector = PPEDetector(DetectorConfig(weights_path=DEFAULT_ONNX_PATH))
    cap = cv2.VideoCapture(str(DEFAULT_SAMPLE_VIDEO))
    cap.set(cv2.CAP_PROP_POS_MSEC, 9000)
    ok, frame = cap.read()
    cap.release()
    assert ok and frame is not None
    _, analysis = detector.analyze_frame(frame, annotate=False)
    assert analysis.worker_count >= 1
    assert analysis.no_helmet_count >= 1


def test_fastapi_endpoints_end_to_end(tmp_path: Path, monkeypatch) -> None:
    # Isolate uploads, job outputs, and SQLite audit DB so tests never wipe real outputs/
    test_uploads = tmp_path / "uploads"
    test_jobs = tmp_path / "api_jobs"
    test_db = tmp_path / "audit.db"
    test_snaps = tmp_path / "incidents"
    monkeypatch.setattr(app_main, "UPLOAD_DIR", test_uploads)
    monkeypatch.setattr(app_main, "RUNTIME_DIR", test_jobs)
    monkeypatch.setattr(
        app_main,
        "IncidentStore",
        lambda: IncidentStore(db_path=test_db, snapshots_dir=test_snaps),
    )

    short_clip = tmp_path / "short_sample.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-ss",
            "8.0",
            "-t",
            "1.0",
            "-i",
            str(DEFAULT_SAMPLE_VIDEO),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(short_clip),
        ],
        check=True,
    )
    frame_jpg = _extract_frame_bytes(DEFAULT_SAMPLE_VIDEO, 9.0)

    with TestClient(app_main.app) as client:
        r_home = client.get("/")
        assert r_home.status_code == 200
        assert "PPE GUARD AI" in r_home.text

        r_sys = client.get("/api/system/info")
        assert r_sys.status_code == 200
        assert "YOLOv8n" in r_sys.json()["architecture"]
        assert r_sys.json()["parameters"] > 1_000_000

        r_cfg = client.get("/api/config")
        assert r_cfg.status_code == 200
        assert "tracking" in r_cfg.json()

        r_alerts = client.get("/api/alerts/status")
        assert r_alerts.status_code == 200
        assert "channels" in r_alerts.json()

        r_img = client.post(
            "/api/detect/image",
            files={"file": ("frame.jpg", frame_jpg, "image/jpeg")},
            data={"conf": "0.30", "zone_preset": "center"},
        )
        assert r_img.status_code == 200
        assert r_img.json()["no_helmet_count"] >= 1
        assert r_img.json()["intrusion_count"] >= 1

        r_frm = client.post(
            "/api/detect/frame",
            files={"file": ("frame.jpg", frame_jpg, "image/jpeg")},
        )
        assert r_frm.status_code == 200
        assert r_frm.json()["worker_count"] >= 1

        r_async_vid = client.post(
            "/api/detect/video",
            files={"file": ("short.mp4", short_clip.read_bytes(), "video/mp4")},
            data={
                "conf": "0.30",
                "stride": "2",
                "tracker": "bytetrack",
                "zone_preset": "center",
                "counting_enabled": "true",
                "counting_preset": "vertical_center",
            },
        )
        assert r_async_vid.status_code == 202
        job_id = r_async_vid.json()["job_id"]

        status_data = {}
        for _ in range(45):
            status_res = client.get(f"/api/jobs/{job_id}")
            assert status_res.status_code == 200
            status_data = status_res.json()
            if status_data["status"] == "completed":
                break
            time.sleep(0.2)

        assert status_data["status"] == "completed"
        assert status_data["summary"]["frames_with_no_helmet"] >= 1
        assert status_data["summary"]["tracking_backend"] == "bytetrack"
        assert status_data["summary"]["unique_workers_tracked"] >= 1
        assert len(status_data["summary"]["timeline"]) >= 1

        r_dl = client.get(status_data["output_video_url"])
        assert r_dl.status_code == 200 and len(r_dl.content) > 5000

        r_preview = client.get(f"/api/jobs/{job_id}/preview.jpg")
        assert r_preview.status_code == 200

        r_inc = client.get("/api/incidents")
        assert r_inc.status_code == 200
        incidents = r_inc.json()["incidents"]
        assert len(incidents) >= 1
        snap_url = incidents[0]["snapshot_url"]
        assert snap_url
        assert client.get(snap_url).status_code == 200

        r_csv = client.get("/api/incidents/export.csv")
        assert r_csv.status_code == 200
        assert "worker_track_id" in r_csv.text

        with client.websocket_connect("/ws/live?source=demo&max_frames=2&counting_enabled=true") as ws:
            pkt1 = ws.receive_json()
            assert pkt1["type"] == "frame"
            assert pkt1["frame_base64"]
            assert "fps" in pkt1
            assert pkt1["tracking_backend"] == "bytetrack"

        # Invalid WS param returns clean error JSON instead of crashing
        with client.websocket_connect("/ws/live?conf=invalid") as ws_bad:
            err_pkt = ws_bad.receive_json()
            assert err_pkt["type"] == "error"

        r_rtsp_bad = client.get("/api/stream/rtsp?url=not-a-stream")
        assert r_rtsp_bad.status_code == 400

        r_cam_err = client.get("/api/stream/webcam?camera=9")
        assert r_cam_err.status_code == 503

        r_stream = client.get("/api/stream/demo?max_frames=2&loop=false")
        assert r_stream.status_code == 200
        assert b"Content-Type: image/jpeg" in r_stream.content
