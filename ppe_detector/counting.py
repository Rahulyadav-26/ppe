"""Virtual tripwire people counting (IN / OUT) using tracked worker motion."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ppe_detector.config import COLOR_TEXT_LIGHT, PRESET_LINES_MAP

PRESET_LINES: dict[str, list[tuple[float, float]]] = PRESET_LINES_MAP


def _side_of_line(
    ax: float, ay: float, bx: float, by: float, px: float, py: float
) -> float:
    """Signed 2D cross product indicating which side of segment A->B point P lies on."""
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax)


def _segments_intersect(
    a1: tuple[float, float],
    a2: tuple[float, float],
    b1: tuple[float, float],
    b2: tuple[float, float],
) -> bool:
    """Return True if closed 2D line segments a1-a2 and b1-b2 intersect."""
    def _ccw(p1: tuple[float, float], p2: tuple[float, float], p3: tuple[float, float]) -> float:
        return (p3[1] - p1[1]) * (p2[0] - p1[0]) - (p2[1] - p1[1]) * (p3[0] - p1[0])

    d1 = _ccw(b1, b2, a1)
    d2 = _ccw(b1, b2, a2)
    d3 = _ccw(a1, a2, b1)
    d4 = _ccw(a1, a2, b2)

    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and (
        (d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)
    ):
        return True
    return False


@dataclass
class LineCountStats:
    """Snapshot of virtual line people counting metrics."""

    in_count: int = 0
    out_count: int = 0
    total_crossings: int = 0

    @property
    def net_inside(self) -> int:
        return max(0, self.in_count - self.out_count)


class LineCounter:
    """Counts tracked workers crossing a normalized virtual tripwire line."""

    def __init__(
        self,
        line_points_norm: list[tuple[float, float]] | None = None,
        in_label: str = "IN",
        out_label: str = "OUT",
        debounce_frames: int = 8,
    ) -> None:
        self.line_points_norm = (
            line_points_norm
            if line_points_norm and len(line_points_norm) == 2
            else PRESET_LINES["vertical_center"]
        )
        self.in_label = in_label
        self.out_label = out_label
        self.debounce_frames = max(1, debounce_frames)
        self.in_count = 0
        self.out_count = 0
        self._frame_idx = 0
        self._prev_anchor: dict[int, tuple[float, float]] = {}
        self._last_crossed_frame: dict[int, int] = {}

    def reset(self) -> None:
        self.in_count = 0
        self.out_count = 0
        self._frame_idx = 0
        self._prev_anchor.clear()
        self._last_crossed_frame.clear()

    def to_pixel_line(
        self, width: int, height: int
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        p1, p2 = self.line_points_norm
        x1 = int(max(0.0, min(1.0, p1[0])) * width)
        y1 = int(max(0.0, min(1.0, p1[1])) * height)
        x2 = int(max(0.0, min(1.0, p2[0])) * width)
        y2 = int(max(0.0, min(1.0, p2[1])) * height)
        return (x1, y1), (x2, y2)

    def update(
        self,
        tracks: list[tuple[int, tuple[float, float, float, float]]],
        width: int,
        height: int,
    ) -> LineCountStats:
        """Update IN/OUT counts from tracked worker IDs and bounding boxes."""
        self._frame_idx += 1
        a_px, b_px = self.to_pixel_line(width, height)
        ax, ay = float(a_px[0]), float(a_px[1])
        bx, by = float(b_px[0]), float(b_px[1])

        active_ids: set[int] = set()
        for tid, bbox in tracks:
            active_ids.add(tid)
            cx = 0.5 * (bbox[0] + bbox[2])
            # Lower-torso anchor stays stable even if arms or bounding box edge jitter
            cy = bbox[1] + 0.70 * (bbox[3] - bbox[1])
            curr = (float(cx), float(cy))

            prev = self._prev_anchor.get(tid)
            self._prev_anchor[tid] = curr
            if prev is None:
                continue

            last_f = self._last_crossed_frame.get(tid, -999)
            if (self._frame_idx - last_f) < self.debounce_frames:
                continue

            if _segments_intersect(prev, curr, (ax, ay), (bx, by)):
                prev_side = _side_of_line(ax, ay, bx, by, prev[0], prev[1])
                curr_side = _side_of_line(ax, ay, bx, by, curr[0], curr[1])
                if prev_side < 0 <= curr_side:
                    self.in_count += 1
                    self._last_crossed_frame[tid] = self._frame_idx
                elif prev_side > 0 >= curr_side:
                    self.out_count += 1
                    self._last_crossed_frame[tid] = self._frame_idx

        return LineCountStats(
            in_count=self.in_count,
            out_count=self.out_count,
            total_crossings=self.in_count + self.out_count,
        )

    def draw(self, frame: np.ndarray) -> None:
        """Render the virtual counting tripwire and IN/OUT counter badge onto frame."""
        h, w = frame.shape[:2]
        p1, p2 = self.to_pixel_line(w, h)
        line_color = (255, 210, 40)  # Bright cyan-gold in BGR

        cv2.line(frame, p1, p2, (20, 20, 25), 5, cv2.LINE_AA)
        cv2.line(frame, p1, p2, line_color, 2, cv2.LINE_AA)
        cv2.circle(frame, p1, 5, line_color, -1, cv2.LINE_AA)
        cv2.circle(frame, p2, 5, line_color, -1, cv2.LINE_AA)

        mid_x = max(12, min(w - 190, (p1[0] + p2[0]) // 2 - 75))
        mid_y = max(72, min(h - 14, (p1[1] + p2[1]) // 2))
        badge = f"{self.in_label}: {self.in_count} | {self.out_label}: {self.out_count}"
        (tw, th), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
        cv2.rectangle(
            frame,
            (mid_x - 6, mid_y - th - 8),
            (mid_x + tw + 8, mid_y + 6),
            (22, 26, 36),
            -1,
        )
        cv2.rectangle(
            frame,
            (mid_x - 6, mid_y - th - 8),
            (mid_x + tw + 8, mid_y + 6),
            line_color,
            1,
        )
        cv2.putText(
            frame,
            badge,
            (mid_x, mid_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            COLOR_TEXT_LIGHT,
            2,
            cv2.LINE_AA,
        )
