"""Unit and integration tests for PPE compliance, tracking, ROI zones, audit log, and FastAPI."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.main import app
from ppe_detector.audit import IncidentStore
from ppe_detector.config import (
    DEFAULT_SAMPLE_VIDEO,
    DEFAULT_WEIGHTS_PATH,
    DetectorConfig,
    normalize_class_name,
)
from ppe_detector.engine import PPEDetector, RawDetection, evaluate_compliance
from ppe_detector.tracker import WorkerTracker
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
    # Frame 1 & 2: two workers, both compliant
    r1 = tracker.update([((100, 100, 220, 400), False, False), ((400, 100, 520, 400), False, False)])
    r2 = tracker.update([((105, 102, 225, 402), False, False), ((395, 102, 515, 402), False, False)])
    assert [x[0] for x in r1] == [1, 2]
    assert [x[0] for x in r2] == [1, 2]

    # Single-frame flicker on worker 1 should be smoothed out (still False for missing helmet)
    r3 = tracker.update([((108, 102, 228, 402), True, False), ((395, 102, 515, 402), False, False)])
    assert r3[0][0] == 1
    assert r3[0][1] is False
    assert len(tracker.unique_workers_seen) == 2


def test_safety_zone_roi_containment() -> None:
    zone = SafetyZone(name="Center", points_norm=PRESET_ZONES["center"])
    # Inside center of 1000x1000 frame
    assert zone.contains_person((400, 300, 550, 700), 1000, 1000) is True
    # Far left outside center polygon
    assert zone.contains_person((10, 300, 120, 700), 1000, 1000) is False


def test_incident_store_deduplication_and_csv(tmp_path: Path) -> None:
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
    assert second == []  # Deduplicated within cooldown window

    csv_data = store.export_csv()
    assert "NO HELMET" in csv_data
    assert first[0].snapshot_filename is not None
    assert (tmp_path / "snaps" / first[0].snapshot_filename).exists()
    store.close()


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


def test_fastapi_endpoints_end_to_end(tmp_path: Path) -> None:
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

    with TestClient(app) as client:
        client.delete("/api/incidents")

        r_home = client.get("/")
        assert r_home.status_code == 200
        assert "PPE GUARD AI" in r_home.text

        r_sys = client.get("/api/system/info")
        assert r_sys.status_code == 200
        assert r_sys.json()["architecture"] == "YOLOv8n"
        assert r_sys.json()["parameters"] > 1_000_000

        r_img = client.post(
            "/api/detect/image",
            files={"file": ("frame.jpg", frame_jpg, "image/jpeg")},
            data={"conf": "0.30", "zone_preset": "center"},
        )
        assert r_img.status_code == 200
        assert r_img.json()["no_helmet_count"] >= 1

        r_async_vid = client.post(
            "/api/detect/video",
            files={"file": ("short.mp4", short_clip.read_bytes(), "video/mp4")},
            data={"conf": "0.30", "stride": "2", "zone_preset": "center"},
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

        with client.websocket_connect("/ws/live?source=demo&max_frames=2") as ws:
            pkt1 = ws.receive_json()
            assert pkt1["type"] == "frame"
            assert pkt1["frame_base64"]
            assert "fps" in pkt1

        r_stream = client.get("/api/stream/demo?max_frames=2&loop=false")
        assert r_stream.status_code == 200
        assert b"Content-Type: image/jpeg" in r_stream.content

        client.delete("/api/incidents")
