"""YOLOv8n PPE detection engine with ByteTrack/IoU tracking, line counting, and intrusion/loitering."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import threading
import time
from typing import Any

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from ppe_detector.config import (
    COLOR_ALERT_YELLOW,
    COLOR_DARK_BG,
    COLOR_HELMET,
    COLOR_LOITERING,
    COLOR_SAFE,
    COLOR_TEXT_LIGHT,
    COLOR_VEST,
    COLOR_VIOLATION,
    CanonicalRole,
    DetectorConfig,
    normalize_class_name,
)
from ppe_detector.counting import LineCounter
from ppe_detector.tracker import (
    ByteTrackWorkerTracker,
    WorkerTracker,
    ZoneDwellTracker,
)
from ppe_detector.zones import SafetyZone


@dataclass
class RawDetection:
    """Single object detection emitted by YOLOv8n."""

    bbox: tuple[float, float, float, float]
    raw_label: str
    role: CanonicalRole
    confidence: float


@dataclass
class PersonAssessment:
    """Compliance, zone intrusion, and loitering assessment for one detected worker."""

    worker_index: int
    bbox: tuple[float, float, float, float]
    confidence: float
    has_helmet: bool
    has_vest: bool
    missing_helmet: bool
    missing_vest: bool
    helmet_conf: float | None = None
    vest_conf: float | None = None
    in_danger_zone: bool = False
    zone_dwell_sec: float = 0.0
    is_loitering: bool = False
    is_intrusion: bool = False
    trail: list[tuple[int, int]] = field(default_factory=list)
    alerts: list[str] = field(default_factory=list)

    @property
    def is_compliant(self) -> bool:
        return not self.missing_helmet and not self.missing_vest and not self.is_loitering


@dataclass
class FrameAnalysis:
    """Structured analysis result for a single image or video frame."""

    persons: list[PersonAssessment]
    ppe_detections: list[RawDetection]
    standalone_alerts: list[tuple[tuple[float, float, float, float], str, float]]
    worker_count: int
    compliant_count: int
    violation_count: int
    no_helmet_count: int
    no_vest_count: int
    danger_zone_breaches: int
    unique_workers_tracked: int
    unique_violators_tracked: int
    alert_messages: list[str]
    inference_ms: float
    safety_zone: SafetyZone | None = None
    intrusion_count: int = 0
    loitering_count: int = 0
    line_in_count: int = 0
    line_out_count: int = 0
    line_counter: LineCounter | None = None
    tracking_backend: str = "none"


def _box_area(box: tuple[float, float, float, float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _intersection_area(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    return (ix2 - ix1) * (iy2 - iy1)


def _containment_ratio(
    ppe_box: tuple[float, float, float, float],
    zone_box: tuple[float, float, float, float],
) -> float:
    """Return fraction of ppe_box lying inside zone_box."""
    area = _box_area(ppe_box)
    if area <= 1e-6:
        return 0.0
    return _intersection_area(ppe_box, zone_box) / area


def _center_inside(
    ppe_box: tuple[float, float, float, float],
    zone_box: tuple[float, float, float, float],
) -> bool:
    cx = 0.5 * (ppe_box[0] + ppe_box[2])
    cy = 0.5 * (ppe_box[1] + ppe_box[3])
    return zone_box[0] <= cx <= zone_box[2] and zone_box[1] <= cy <= zone_box[3]


def _pick_best_match(
    candidates: list[tuple[int, RawDetection]],
    zone: tuple[float, float, float, float],
    min_overlap: float,
) -> tuple[int, RawDetection] | None:
    """Return highest-scoring candidate overlapping the target body zone."""
    best: tuple[float, int, RawDetection] | None = None
    for idx, det in candidates:
        ratio = _containment_ratio(det.bbox, zone)
        if ratio >= min_overlap or (ratio > 0.1 and _center_inside(det.bbox, zone)):
            score = det.confidence * (0.5 + 0.5 * ratio)
            if best is None or score > best[0]:
                best = (score, idx, det)
    return (best[1], best[2]) if best is not None else None


def evaluate_compliance(
    detections: list[RawDetection],
    config: DetectorConfig,
) -> tuple[
    list[PersonAssessment],
    list[tuple[tuple[float, float, float, float], str, float]],
]:
    """Associate detected PPE / violations to each person and return assessments."""
    persons = [d for d in detections if d.role == "person"]
    helmets = list(enumerate(d for d in detections if d.role == "helmet"))
    no_helmets = list(enumerate(d for d in detections if d.role == "no_helmet"))
    vests = list(enumerate(d for d in detections if d.role == "vest"))
    no_vests = list(enumerate(d for d in detections if d.role == "no_vest"))

    matched_no_helmets: set[int] = set()
    matched_no_vests: set[int] = set()
    assessments: list[PersonAssessment] = []

    persons_sorted = sorted(persons, key=lambda d: d.bbox[0])

    for i, person in enumerate(persons_sorted, start=1):
        px1, py1, px2, py2 = person.bbox
        pw = max(1.0, px2 - px1)
        ph = max(1.0, py2 - py1)

        head_zone = (
            px1 - 0.10 * pw,
            max(0.0, py1 - 0.14 * ph),
            px2 + 0.10 * pw,
            py1 + config.head_region_ratio * ph,
        )
        torso_zone = (
            px1 - 0.05 * pw,
            py1 + config.torso_top_ratio * ph,
            px2 + 0.05 * pw,
            py1 + config.torso_bottom_ratio * ph,
        )

        has_helmet = False
        missing_helmet = False
        helmet_conf: float | None = None

        if config.check_helmet:
            pos_h = _pick_best_match(helmets, head_zone, config.ppe_overlap_threshold)
            neg_h = _pick_best_match(no_helmets, head_zone, config.ppe_overlap_threshold)

            if neg_h is not None:
                matched_no_helmets.add(neg_h[0])

            if pos_h is not None and neg_h is not None:
                if neg_h[1].confidence > pos_h[1].confidence + 0.08:
                    missing_helmet = True
                    helmet_conf = neg_h[1].confidence
                else:
                    has_helmet = True
                    helmet_conf = pos_h[1].confidence
            elif neg_h is not None:
                missing_helmet = True
                helmet_conf = neg_h[1].confidence
            elif pos_h is not None:
                has_helmet = True
                helmet_conf = pos_h[1].confidence
            elif config.strict_missing_ppe:
                missing_helmet = True

        has_vest = False
        missing_vest = False
        vest_conf: float | None = None

        if config.check_vest:
            pos_v = _pick_best_match(vests, torso_zone, config.ppe_overlap_threshold)
            neg_v = _pick_best_match(no_vests, torso_zone, config.ppe_overlap_threshold)

            if neg_v is not None:
                matched_no_vests.add(neg_v[0])

            if pos_v is not None and neg_v is not None:
                if neg_v[1].confidence > pos_v[1].confidence + 0.08:
                    missing_vest = True
                    vest_conf = neg_v[1].confidence
                else:
                    has_vest = True
                    vest_conf = pos_v[1].confidence
            elif neg_v is not None:
                missing_vest = True
                vest_conf = neg_v[1].confidence
            elif pos_v is not None:
                has_vest = True
                vest_conf = pos_v[1].confidence
            elif config.strict_missing_ppe:
                missing_vest = True

        alerts: list[str] = []
        if missing_helmet:
            alerts.append("NO HELMET")
        if missing_vest:
            alerts.append("NO VEST")

        assessments.append(
            PersonAssessment(
                worker_index=i,
                bbox=person.bbox,
                confidence=person.confidence,
                has_helmet=has_helmet,
                has_vest=has_vest,
                missing_helmet=missing_helmet,
                missing_vest=missing_vest,
                helmet_conf=helmet_conf,
                vest_conf=vest_conf,
                alerts=alerts,
            )
        )

    standalone_alerts: list[tuple[tuple[float, float, float, float], str, float]] = []
    if config.check_helmet:
        for idx, det in no_helmets:
            if idx not in matched_no_helmets:
                standalone_alerts.append((det.bbox, "NO HELMET", det.confidence))
    if config.check_vest:
        for idx, det in no_vests:
            if idx not in matched_no_vests:
                standalone_alerts.append((det.bbox, "NO VEST", det.confidence))

    return assessments, standalone_alerts


def _draw_warning_triangle(
    frame: np.ndarray,
    cx: int,
    cy: int,
    size: int = 16,
) -> None:
    """Draw a crisp vector warning triangle icon with an exclamation mark."""
    half_w = int(size * 0.55)
    half_h = int(size * 0.48)
    pts = np.array(
        [
            [cx, cy - half_h],
            [cx - half_w, cy + half_h],
            [cx + half_w, cy + half_h],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(frame, [pts], COLOR_ALERT_YELLOW)
    cv2.polylines(frame, [pts], True, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.line(frame, (cx, cy - half_h + 4), (cx, cy + 2), (20, 20, 20), 2, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy + half_h - 3), 1, (20, 20, 20), -1, cv2.LINE_AA)


def _draw_label_pill(
    frame: np.ndarray,
    x: int,
    y_anchor: int,
    text: str,
    bg_color: tuple[int, int, int],
    text_color: tuple[int, int, int] = COLOR_TEXT_LIGHT,
    with_warning_icon: bool = False,
    font_scale: float = 0.56,
    place_below: bool = False,
    min_y: int = 46,
) -> None:
    """Draw a filled label pill anchored above or below a bounding box edge."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 2 if font_scale >= 0.5 else 1
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    icon_pad = 22 if with_warning_icon else 0
    pad_x = 8
    pad_y = 5
    box_w = tw + icon_pad + 2 * pad_x
    box_h = th + baseline + 2 * pad_y

    img_h, img_w = frame.shape[:2]
    x1 = max(0, min(x, img_w - box_w))
    if place_below:
        y1 = max(min_y, min(y_anchor, img_h - box_h))
        y2 = y1 + box_h
    else:
        y2 = max(min_y + box_h, min(y_anchor, img_h))
        y1 = y2 - box_h

    cv2.rectangle(frame, (x1, y1), (x1 + box_w, y2), bg_color, -1)
    if with_warning_icon:
        _draw_warning_triangle(frame, x1 + pad_x + 8, y1 + box_h // 2, size=15)
    text_x = x1 + pad_x + icon_pad
    text_y = y2 - pad_y - baseline // 2
    cv2.putText(
        frame,
        text,
        (text_x, text_y),
        font,
        font_scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )


def _draw_hud(frame: np.ndarray, analysis: FrameAnalysis) -> None:
    """Draw top telemetry HUD bar with compliance counts, counting stats, and active alert badge."""
    _, w = frame.shape[:2]
    bar_h = 44
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), COLOR_DARK_BG, -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

    font = cv2.FONT_HERSHEY_SIMPLEX
    count_part = ""
    if analysis.line_counter is not None:
        count_part = f"  |  IN:{analysis.line_in_count} OUT:{analysis.line_out_count}"

    stats_text = (
        f"PPE GUARD  |  Workers: {analysis.worker_count}"
        f"  |  Safe: {analysis.compliant_count}"
        f"  |  Alerts: {analysis.violation_count}"
        f"{count_part}"
    )
    cv2.putText(
        frame,
        stats_text,
        (14, 28),
        font,
        0.54,
        COLOR_TEXT_LIGHT,
        1,
        cv2.LINE_AA,
    )

    if analysis.violation_count > 0:
        alert_parts = []
        if analysis.no_helmet_count > 0:
            alert_parts.append("NO HELMET")
        if analysis.no_vest_count > 0:
            alert_parts.append("NO VEST")
        if analysis.intrusion_count > 0:
            alert_parts.append("INTRUSION")
        if analysis.loitering_count > 0:
            alert_parts.append("LOITERING")
        badge_text = "ALERT: " + " + ".join(alert_parts)
        (tw, _), _ = cv2.getTextSize(badge_text, font, 0.52, 2)
        bx2 = w - 12
        bx1 = max(10, bx2 - (tw + 40))
        badge_color = (
            COLOR_LOITERING
            if (analysis.loitering_count > 0 and analysis.no_helmet_count == 0 and analysis.no_vest_count == 0)
            else COLOR_VIOLATION
        )
        cv2.rectangle(frame, (bx1, 6), (bx2, bar_h - 6), badge_color, -1)
        _draw_warning_triangle(frame, bx1 + 16, bar_h // 2, size=16)
        cv2.putText(
            frame,
            badge_text,
            (bx1 + 30, 28),
            font,
            0.52,
            COLOR_TEXT_LIGHT,
            2,
            cv2.LINE_AA,
        )
    elif analysis.worker_count > 0:
        badge_text = "ALL PPE COMPLIANT"
        (tw, _), _ = cv2.getTextSize(badge_text, font, 0.52, 2)
        bx2 = w - 12
        bx1 = max(10, bx2 - (tw + 20))
        cv2.rectangle(frame, (bx1, 6), (bx2, bar_h - 6), COLOR_SAFE, -1)
        cv2.putText(
            frame,
            badge_text,
            (bx1 + 10, 28),
            font,
            0.52,
            (15, 25, 18),
            2,
            cv2.LINE_AA,
        )


class PPEDetector:
    """High-level YOLOv8n PPE detector (PyTorch .pt / ONNX) and OpenCV frame annotator."""

    def __init__(self, config: DetectorConfig | None = None) -> None:
        self.config = config or DetectorConfig()
        weights = Path(self.config.weights_path)
        if not weights.exists():
            raise FileNotFoundError(
                f"Model weights not found at '{weights}'. "
                "Run 'python scripts/download_weights.py' or place your trained best.pt/best.onnx there."
            )
        self.is_onnx = weights.suffix.lower() == ".onnx"
        self.model = YOLO(str(weights), task="detect") if self.is_onnx else YOLO(str(weights))
        self._predict_lock = threading.Lock()
        self.names: dict[int, str] = {
            int(k): str(v) for k, v in self.model.names.items()
        }

    def clone_with_config(self, config: DetectorConfig) -> PPEDetector:
        """Create a lightweight detector sharing the loaded YOLO model and lock."""
        clone = object.__new__(PPEDetector)
        clone.model = self.model
        clone._predict_lock = self._predict_lock
        clone.names = self.names
        clone.is_onnx = self.is_onnx
        clone.config = config
        return clone

    def get_model_diagnostics(self) -> dict[str, Any]:
        """Return model architecture, weight size, and runtime environment metadata."""
        weights = Path(self.config.weights_path)
        size_mb = round(weights.stat().st_size / (1024 * 1024), 2) if weights.exists() else 0.0
        param_count = 0
        layer_count = 0
        if not self.is_onnx:
            try:
                inner_model = getattr(self.model, "model", None)
                if inner_model is not None and hasattr(inner_model, "parameters"):
                    param_count = sum(p.numel() for p in inner_model.parameters())
                    layer_count = len(list(inner_model.modules()))
            except Exception:
                pass
        return {
            "architecture": "YOLOv8n (ONNX)" if self.is_onnx else "YOLOv8n",
            "weights_path": str(weights),
            "weights_size_mb": size_mb,
            "parameters": param_count,
            "modules": layer_count,
            "input_size": self.config.imgsz,
            "device": self.config.device,
            "classes": self.names,
            "torch_version": torch.__version__,
            "opencv_version": cv2.__version__,
        }

    def analyze_frame(
        self,
        frame: np.ndarray,
        annotate: bool = True,
        tracker: WorkerTracker | ByteTrackWorkerTracker | None = None,
        safety_zone: SafetyZone | None = None,
        line_counter: LineCounter | None = None,
        dwell_tracker: ZoneDwellTracker | None = None,
        timestamp_sec: float | None = None,
    ) -> tuple[np.ndarray, FrameAnalysis]:
        """Run inference, evaluate PPE compliance, tracking, line counting, intrusion/loitering, and annotate."""
        with self._predict_lock:
            results = self.model.predict(
                source=frame,
                conf=self.config.conf_threshold,
                iou=self.config.iou_threshold,
                imgsz=self.config.imgsz,
                device=self.config.device,
                verbose=False,
            )
        result = results[0]
        speed = result.speed or {}
        inference_ms = float(
            speed.get("preprocess", 0.0)
            + speed.get("inference", 0.0)
            + speed.get("postprocess", 0.0)
        )

        detections: list[RawDetection] = []
        if result.boxes is not None and len(result.boxes) > 0:
            xyxy = result.boxes.xyxy.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()
            clss = result.boxes.cls.cpu().numpy().astype(int)
            for box, conf, cls_id in zip(xyxy, confs, clss):
                raw_label = self.names.get(int(cls_id), str(cls_id))
                role = normalize_class_name(raw_label)
                detections.append(
                    RawDetection(
                        bbox=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                        raw_label=raw_label,
                        role=role,
                        confidence=float(conf),
                    )
                )

        assessments, standalone_alerts = evaluate_compliance(detections, self.config)

        active_zone = safety_zone
        if active_zone is None and self.config.danger_zone_points:
            active_zone = SafetyZone(
                name=self.config.danger_zone_name,
                points_norm=self.config.danger_zone_points,
            )

        h, w = frame.shape[:2]
        now_sec = timestamp_sec if timestamp_sec is not None else time.monotonic()

        # 1. Tracking & temporal compliance smoothing (do NOT record violators yet until zone rules run)
        tracking_backend = "none"
        if tracker is not None:
            tracking_backend = getattr(tracker, "backend_name", "custom_iou")
            tracked_inputs = [
                (p.bbox, p.missing_helmet, p.missing_vest, p.confidence)
                for p in assessments
            ]
            tracked_outputs = tracker.update(
                tracked_inputs, frame=frame, mark_violators=False
            )
            for person, (tid, sm_no_h, sm_no_v, trail) in zip(assessments, tracked_outputs):
                person.worker_index = tid
                person.missing_helmet = sm_no_h
                person.missing_vest = sm_no_v
                if not sm_no_h and self.config.check_helmet:
                    person.has_helmet = True
                if not sm_no_v and self.config.check_vest:
                    person.has_vest = True
                person.trail = trail

        # 2. Zone intrusion, loitering dwell timer, and danger_zone_only filtering
        if active_zone is not None and self.config.danger_zone_only:
            standalone_alerts = [
                item
                for item in standalone_alerts
                if active_zone.contains_box_center(item[0], w, h)
            ]

        for person in assessments:
            if active_zone is not None:
                person.in_danger_zone = active_zone.contains_person(person.bbox, w, h)
                if dwell_tracker is not None:
                    dwell_sec, is_loitering = dwell_tracker.update(
                        person.worker_index, person.in_danger_zone, now_sec
                    )
                    person.zone_dwell_sec = dwell_sec
                    person.is_loitering = is_loitering
                if self.config.danger_zone_only and not person.in_danger_zone:
                    person.missing_helmet = False
                    person.missing_vest = False
                    person.is_loitering = False

            person.is_intrusion = person.in_danger_zone and (
                person.missing_helmet or person.missing_vest
            )

            alerts: list[str] = []
            if person.missing_helmet:
                alerts.append("NO HELMET")
            if person.missing_vest:
                alerts.append("NO VEST")
            if person.is_intrusion:
                alerts.append("INTRUSION")
            if person.is_loitering:
                alerts.append(f"LOITERING ({person.zone_dwell_sec:.0f}s)")
            person.alerts = alerts

        # Record confirmed violators in tracker AFTER zone filtering
        if tracker is not None:
            tracker.record_violation_ids(
                [p.worker_index for p in assessments if not p.is_compliant]
            )

        # 3. Virtual line people counting (IN / OUT)
        active_counter = line_counter
        if active_counter is not None:
            count_stats = active_counter.update(
                [(p.worker_index, p.bbox) for p in assessments], w, h
            )
            line_in = count_stats.in_count
            line_out = count_stats.out_count
        else:
            line_in = 0
            line_out = 0

        no_helmet_count = sum(1 for p in assessments if p.missing_helmet) + sum(
            1 for _, label, _ in standalone_alerts if label == "NO HELMET"
        )
        no_vest_count = sum(1 for p in assessments if p.missing_vest) + sum(
            1 for _, label, _ in standalone_alerts if label == "NO VEST"
        )
        intrusion_count = sum(1 for p in assessments if p.is_intrusion)
        loitering_count = sum(1 for p in assessments if p.is_loitering)
        danger_zone_breaches = sum(
            1 for p in assessments if p.in_danger_zone and not p.is_compliant
        )
        compliant_count = sum(1 for p in assessments if p.is_compliant)
        violation_count = (
            sum(1 for p in assessments if not p.is_compliant) + len(standalone_alerts)
        )

        alert_messages: list[str] = []
        if no_helmet_count > 0:
            alert_messages.append(f"⚠️ NO HELMET ({no_helmet_count})")
        if no_vest_count > 0:
            alert_messages.append(f"⚠️ NO VEST ({no_vest_count})")
        if intrusion_count > 0:
            alert_messages.append(f"🚨 INTRUSION ({intrusion_count})")
        if loitering_count > 0:
            alert_messages.append(f"⏱️ LOITERING ({loitering_count})")

        ppe_detections = [d for d in detections if d.role in {"helmet", "vest"}]
        analysis = FrameAnalysis(
            persons=assessments,
            ppe_detections=ppe_detections,
            standalone_alerts=standalone_alerts,
            worker_count=len(assessments),
            compliant_count=compliant_count,
            violation_count=violation_count,
            no_helmet_count=no_helmet_count,
            no_vest_count=no_vest_count,
            danger_zone_breaches=danger_zone_breaches,
            unique_workers_tracked=(
                len(tracker.unique_workers_seen) if tracker is not None else len(assessments)
            ),
            unique_violators_tracked=(
                len(tracker.unique_violators_seen)
                if tracker is not None
                else sum(1 for p in assessments if not p.is_compliant)
            ),
            alert_messages=alert_messages,
            inference_ms=round(inference_ms, 2),
            safety_zone=active_zone,
            intrusion_count=intrusion_count,
            loitering_count=loitering_count,
            line_in_count=line_in,
            line_out_count=line_out,
            line_counter=active_counter,
            tracking_backend=tracking_backend,
        )

        output_frame = self.draw_annotations(frame, analysis) if annotate else frame
        return output_frame, analysis

    def draw_annotations(
        self,
        frame: np.ndarray,
        analysis: FrameAnalysis,
    ) -> np.ndarray:
        """Render green/red worker boxes, PPE boxes, virtual line, zone ROI, and HUD."""
        annotated = frame.copy()

        if analysis.safety_zone is not None:
            analysis.safety_zone.draw(
                annotated,
                has_violation=(analysis.intrusion_count > 0),
                has_loitering=(analysis.loitering_count > 0),
            )

        if analysis.line_counter is not None:
            analysis.line_counter.draw(annotated)

        overlay = annotated.copy()
        has_tint = False
        for person in analysis.persons:
            if not person.is_compliant:
                x1, y1, x2, y2 = map(int, person.bbox)
                tint = (
                    COLOR_LOITERING
                    if (person.is_loitering and not person.missing_helmet and not person.missing_vest)
                    else COLOR_VIOLATION
                )
                cv2.rectangle(overlay, (x1, y1), (x2, y2), tint, -1)
                has_tint = True
        if has_tint:
            cv2.addWeighted(overlay, 0.14, annotated, 0.86, 0, annotated)

        if self.config.draw_trails:
            for person in analysis.persons:
                if len(person.trail) >= 2:
                    trail_color = COLOR_SAFE if person.is_compliant else COLOR_VIOLATION
                    pts = np.array(person.trail, dtype=np.int32)
                    cv2.polylines(annotated, [pts], False, trail_color, 2, cv2.LINE_AA)
                    cv2.circle(annotated, person.trail[-1], 4, trail_color, -1, cv2.LINE_AA)

        if self.config.draw_ppe_boxes:
            ordered_ppe = sorted(
                analysis.ppe_detections,
                key=lambda d: 0 if d.role == "vest" else 1,
            )
            for det in ordered_ppe:
                x1, y1, x2, y2 = map(int, det.bbox)
                color = COLOR_HELMET if det.role == "helmet" else COLOR_VEST
                label = "Helmet" if det.role == "helmet" else "Vest"
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                _draw_label_pill(
                    annotated,
                    x1,
                    y2,
                    f"{label} {det.confidence:.2f}",
                    color,
                    text_color=(18, 20, 24),
                    with_warning_icon=False,
                    font_scale=0.45,
                    place_below=(det.role == "helmet"),
                )

        for person in analysis.persons:
            x1, y1, x2, y2 = map(int, person.bbox)
            place_inside_top = y1 < 76
            if person.is_compliant:
                cv2.rectangle(annotated, (x1, y1), (x2, y2), COLOR_SAFE, 3)
                zone_note = (
                    f" ({person.zone_dwell_sec:.0f}s)"
                    if person.in_danger_zone and person.zone_dwell_sec > 0
                    else ""
                )
                _draw_label_pill(
                    annotated,
                    x1,
                    y1,
                    f"ID #{person.worker_index} | SAFE{zone_note}",
                    (32, 145, 78),
                    with_warning_icon=False,
                    font_scale=0.55,
                    place_below=place_inside_top,
                )
            else:
                box_color = (
                    COLOR_LOITERING
                    if (person.is_loitering and not person.missing_helmet and not person.missing_vest)
                    else COLOR_VIOLATION
                )
                cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, 3)
                alert_text = f"ID #{person.worker_index} | " + " + ".join(person.alerts)
                _draw_label_pill(
                    annotated,
                    x1,
                    y1,
                    alert_text,
                    box_color,
                    with_warning_icon=True,
                    font_scale=0.53,
                    place_below=place_inside_top,
                )

        for bbox, label, conf in analysis.standalone_alerts:
            x1, y1, x2, y2 = map(int, bbox)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), COLOR_VIOLATION, 3)
            _draw_label_pill(
                annotated,
                x1,
                y1,
                f"{label} {conf:.2f}",
                COLOR_VIOLATION,
                with_warning_icon=True,
                font_scale=0.55,
            )

        _draw_hud(annotated, analysis)
        return annotated

    def to_summary_dict(self, analysis: FrameAnalysis) -> dict[str, Any]:
        """Serialize a FrameAnalysis into a JSON-friendly dictionary."""
        return {
            "worker_count": analysis.worker_count,
            "compliant_count": analysis.compliant_count,
            "violation_count": analysis.violation_count,
            "no_helmet_count": analysis.no_helmet_count,
            "no_vest_count": analysis.no_vest_count,
            "danger_zone_breaches": analysis.danger_zone_breaches,
            "intrusion_count": analysis.intrusion_count,
            "loitering_count": analysis.loitering_count,
            "line_in_count": analysis.line_in_count,
            "line_out_count": analysis.line_out_count,
            "tracking_backend": analysis.tracking_backend,
            "unique_workers_tracked": analysis.unique_workers_tracked,
            "unique_violators_tracked": analysis.unique_violators_tracked,
            "alerts": analysis.alert_messages,
            "inference_ms": analysis.inference_ms,
            "workers": [
                {
                    "worker_index": p.worker_index,
                    "bbox": [round(v, 1) for v in p.bbox],
                    "confidence": round(p.confidence, 3),
                    "compliant": p.is_compliant,
                    "has_helmet": p.has_helmet,
                    "has_vest": p.has_vest,
                    "missing_helmet": p.missing_helmet,
                    "missing_vest": p.missing_vest,
                    "in_danger_zone": p.in_danger_zone,
                    "zone_dwell_sec": p.zone_dwell_sec,
                    "is_loitering": p.is_loitering,
                    "is_intrusion": p.is_intrusion,
                    "alerts": [f"⚠️ {a}" for a in p.alerts],
                }
                for p in analysis.persons
            ],
        }
