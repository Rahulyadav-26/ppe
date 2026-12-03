"""Restricted safety zone (ROI polygon) geometry and rendering helpers."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ppe_detector.tracker import BBox

PRESET_ZONES: dict[str, list[tuple[float, float]]] = {
    "center": [(0.22, 0.16), (0.78, 0.16), (0.78, 0.94), (0.22, 0.94)],
    "left": [(0.04, 0.14), (0.50, 0.14), (0.50, 0.95), (0.04, 0.95)],
    "right": [(0.50, 0.14), (0.96, 0.14), (0.96, 0.95), (0.50, 0.95)],
}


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

    def contains_person(self, bbox: BBox, width: int, height: int) -> bool:
        """Check whether the worker's torso/foot anchor falls inside the ROI polygon."""
        if len(self.points_norm) < 3:
            return False
        poly = self.to_pixel_polygon(width, height)
        cx = 0.5 * (bbox[0] + bbox[2])
        # Test both torso center and lower-body anchor for robustness on cropped frames
        torso_y = bbox[1] + 0.55 * (bbox[3] - bbox[1])
        foot_y = bbox[1] + 0.85 * (bbox[3] - bbox[1])
        return (
            cv2.pointPolygonTest(poly, (float(cx), float(torso_y)), False) >= 0
            or cv2.pointPolygonTest(poly, (float(cx), float(foot_y)), False) >= 0
        )

    def draw(self, frame: np.ndarray, has_violation: bool = False) -> None:
        """Render translucent safety zone polygon and boundary label on frame."""
        if len(self.points_norm) < 3:
            return
        h, w = frame.shape[:2]
        poly = self.to_pixel_polygon(w, h)
        color = (48, 59, 255) if has_violation else (0, 196, 255)

        overlay = frame.copy()
        cv2.fillPoly(overlay, [poly], color)
        cv2.addWeighted(overlay, 0.10 if not has_violation else 0.16, frame, 0.90 if not has_violation else 0.84, 0, frame)
        cv2.polylines(frame, [poly], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)

        anchor_x = int(poly[:, 0].min()) + 6
        anchor_y = max(62, int(poly[:, 1].min()) + 22)
        tag = f"ZONE: {self.name.upper()}" + (" [BREACH]" if has_violation else "")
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
