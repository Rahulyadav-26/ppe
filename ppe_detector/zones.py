"""Restricted safety zone (ROI polygon) geometry and rendering helpers."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ppe_detector.config import COLOR_LOITERING, COLOR_VIOLATION, PRESET_ZONES_MAP

PRESET_ZONES: dict[str, list[tuple[float, float]]] = PRESET_ZONES_MAP


@dataclass
class SafetyZone:
    """Normalized polygon zone representing a mandatory PPE / restricted area."""

    name: str
    points_norm: list[tuple[float, float]]

    def to_pixel_polygon(self, width: int, height: int) -> np.ndarray:
        pts = [
            [
                int(max(0.0, min(1.0, x)) * width),
                int(max(0.0, min(1.0, y)) * height),
            ]
            for x, y in self.points_norm
        ]
        return np.array(pts, dtype=np.int32)

    def contains_point(self, x: float, y: float, width: int, height: int) -> bool:
        """Return True if pixel point (x, y) falls inside or on the ROI polygon."""
        if len(self.points_norm) < 3:
            return False
        poly = self.to_pixel_polygon(width, height)
        return cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0

    def contains_box_center(
        self, bbox: tuple[float, float, float, float], width: int, height: int
    ) -> bool:
        cx = 0.5 * (bbox[0] + bbox[2])
        cy = 0.5 * (bbox[1] + bbox[3])
        return self.contains_point(cx, cy, width, height)

    def contains_person(
        self, bbox: tuple[float, float, float, float], width: int, height: int
    ) -> bool:
        """Check whether the worker's torso/foot anchor falls inside the ROI polygon."""
        if len(self.points_norm) < 3:
            return False
        poly = self.to_pixel_polygon(width, height)
        cx = 0.5 * (bbox[0] + bbox[2])
        torso_y = bbox[1] + 0.55 * (bbox[3] - bbox[1])
        foot_y = bbox[1] + 0.85 * (bbox[3] - bbox[1])
        return (
            cv2.pointPolygonTest(poly, (float(cx), float(torso_y)), False) >= 0
            or cv2.pointPolygonTest(poly, (float(cx), float(foot_y)), False) >= 0
        )

    def draw(
        self,
        frame: np.ndarray,
        has_violation: bool = False,
        has_loitering: bool = False,
    ) -> None:
        """Render translucent safety zone polygon and boundary label on frame."""
        if len(self.points_norm) < 3:
            return
        h, w = frame.shape[:2]
        poly = self.to_pixel_polygon(w, h)
        if has_violation:
            color = COLOR_VIOLATION
        elif has_loitering:
            color = COLOR_LOITERING
        else:
            color = (0, 196, 255)

        overlay = frame.copy()
        cv2.fillPoly(overlay, [poly], color)
        alpha = 0.16 if (has_violation or has_loitering) else 0.10
        cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)
        cv2.polylines(
            frame, [poly], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA
        )

        anchor_x = max(8, int(poly[:, 0].min()) + 6)
        anchor_y = max(64, int(poly[:, 1].min()) + 22)
        status_suffix = ""
        if has_violation and has_loitering:
            status_suffix = " [INTRUSION + LOITERING]"
        elif has_violation:
            status_suffix = " [INTRUSION]"
        elif has_loitering:
            status_suffix = " [LOITERING]"

        tag = f"ZONE: {self.name.upper()}{status_suffix}"
        cv2.putText(
            frame,
            tag,
            (anchor_x, anchor_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            color,
            2,
            cv2.LINE_AA,
        )
