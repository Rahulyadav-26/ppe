"""Stateful multi-object worker tracker with temporal compliance smoothing."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math

BBox = tuple[float, float, float, float]


def _iou(a: BBox, b: BBox) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 1e-6 else 0.0


def _center(box: BBox) -> tuple[float, float]:
    return (0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3]))


def _diag(box: BBox) -> float:
    return math.hypot(max(1.0, box[2] - box[0]), max(1.0, box[3] - box[1]))


@dataclass
class TrackState:
    """Tracked worker state across consecutive video frames."""

    track_id: int
    bbox: BBox
    last_frame: int
    frames_seen: int = 1
    misses: int = 0
    trail: deque[tuple[int, int]] = field(default_factory=lambda: deque(maxlen=20))
    missing_helmet_hist: deque[bool] = field(default_factory=lambda: deque(maxlen=5))
    missing_vest_hist: deque[bool] = field(default_factory=lambda: deque(maxlen=5))
    ever_violated: bool = False

    def smooth_missing_helmet(self, raw_missing: bool) -> bool:
        self.missing_helmet_hist.append(raw_missing)
        return sum(self.missing_helmet_hist) >= math.ceil(len(self.missing_helmet_hist) / 2)

    def smooth_missing_vest(self, raw_missing: bool) -> bool:
        self.missing_vest_hist.append(raw_missing)
        return sum(self.missing_vest_hist) >= math.ceil(len(self.missing_vest_hist) / 2)


class WorkerTracker:
    """Lightweight IoU + centroid multi-object tracker for construction workers."""

    def __init__(
        self,
        max_misses: int = 12,
        iou_threshold: float = 0.20,
        smoothing_window: int = 5,
    ) -> None:
        self.max_misses = max(1, max_misses)
        self.iou_threshold = iou_threshold
        self.smoothing_window = max(1, smoothing_window)
        self._next_id = 1
        self._frame_idx = 0
        self._tracks: dict[int, TrackState] = {}
        self.unique_workers_seen: set[int] = set()
        self.unique_violators_seen: set[int] = set()

    def reset(self) -> None:
        self._next_id = 1
        self._frame_idx = 0
        self._tracks.clear()
        self.unique_workers_seen.clear()
        self.unique_violators_seen.clear()

    def update(
        self,
        detections: list[tuple[BBox, bool, bool]],
    ) -> list[tuple[int, bool, bool, list[tuple[int, int]]]]:
        """Match detections (bbox, raw_missing_helmet, raw_missing_vest) to track IDs.

        Returns per-detection tuples: (track_id, smoothed_missing_helmet,
        smoothed_missing_vest, trail_points).
        """
        self._frame_idx += 1

        if not detections:
            self._age_unmatched(set())
            return []

        track_ids = list(self._tracks.keys())
        pairs: list[tuple[float, int, int]] = []

        for det_idx, (det_box, _, _) in enumerate(detections):
            dcx, dcy = _center(det_box)
            for tid in track_ids:
                trk = self._tracks[tid]
                iou_val = _iou(det_box, trk.bbox)
                tcx, tcy = _center(trk.bbox)
                norm_dist = math.hypot(dcx - tcx, dcy - tcy) / max(1.0, _diag(trk.bbox))
                if iou_val >= self.iou_threshold or norm_dist <= 0.45:
                    score = iou_val + max(0.0, 0.35 - norm_dist * 0.5)
                    pairs.append((score, det_idx, tid))

        pairs.sort(key=lambda item: item[0], reverse=True)
        matched_dets: set[int] = set()
        matched_tracks: set[int] = set()
        det_to_track: dict[int, int] = {}

        for _, det_idx, tid in pairs:
            if det_idx in matched_dets or tid in matched_tracks:
                continue
            matched_dets.add(det_idx)
            matched_tracks.add(tid)
            det_to_track[det_idx] = tid

        self._age_unmatched(matched_tracks)

        results: list[tuple[int, bool, bool, list[tuple[int, int]]]] = []
        for det_idx, (det_box, raw_no_h, raw_no_v) in enumerate(detections):
            cx, cy = _center(det_box)
            foot_pt = (int(cx), int(det_box[3] - 0.1 * (det_box[3] - det_box[1])))
            if det_idx in det_to_track:
                tid = det_to_track[det_idx]
                trk = self._tracks[tid]
                trk.bbox = det_box
                trk.last_frame = self._frame_idx
                trk.frames_seen += 1
                trk.misses = 0
                trk.trail.append(foot_pt)
            else:
                tid = self._next_id
                self._next_id += 1
                trk = TrackState(
                    track_id=tid,
                    bbox=det_box,
                    last_frame=self._frame_idx,
                    missing_helmet_hist=deque(maxlen=self.smoothing_window),
                    missing_vest_hist=deque(maxlen=self.smoothing_window),
                )
                trk.trail.append(foot_pt)
                self._tracks[tid] = trk

            self.unique_workers_seen.add(tid)
            sm_no_h = trk.smooth_missing_helmet(raw_no_h)
            sm_no_v = trk.smooth_missing_vest(raw_no_v)
            if sm_no_h or sm_no_v:
                trk.ever_violated = True
                self.unique_violators_seen.add(tid)

            results.append((tid, sm_no_h, sm_no_v, list(trk.trail)))

        return results

    def _age_unmatched(self, matched_tracks: set[int]) -> None:
        stale: list[int] = []
        for tid, trk in self._tracks.items():
            if tid not in matched_tracks:
                trk.misses += 1
                if trk.misses > self.max_misses:
                    stale.append(tid)
        for tid in stale:
            del self._tracks[tid]
