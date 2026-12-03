"""Multi-object worker tracking (ByteTrack + Custom IoU), temporal smoothing, and zone dwell monitoring."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np

from ppe_detector.config import TrackingBackend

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


def _foot_point(box: BBox) -> tuple[int, int]:
    cx = 0.5 * (box[0] + box[2])
    return (int(cx), int(box[3] - 0.1 * (box[3] - box[1])))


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

    backend_name: str = "custom_iou"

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

    def record_violation_ids(self, track_ids: list[int]) -> None:
        """Record track IDs confirmed as violating after zone/loitering evaluation."""
        for tid in track_ids:
            self.unique_violators_seen.add(tid)
            if tid in self._tracks:
                self._tracks[tid].ever_violated = True

    def update(
        self,
        detections: list[tuple[BBox, bool, bool]] | list[tuple[BBox, bool, bool, float]],
        frame: np.ndarray | None = None,
        mark_violators: bool = True,
    ) -> list[tuple[int, bool, bool, list[tuple[int, int]]]]:
        """Match detections (bbox, raw_missing_helmet, raw_missing_vest[, conf]) to track IDs."""
        self._frame_idx += 1

        if not detections:
            self._age_unmatched(set())
            return []

        track_ids = list(self._tracks.keys())
        pairs: list[tuple[float, int, int]] = []

        for det_idx, det_item in enumerate(detections):
            det_box = det_item[0]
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
        for det_idx, det_item in enumerate(detections):
            det_box, raw_no_h, raw_no_v = det_item[0], det_item[1], det_item[2]
            foot_pt = _foot_point(det_box)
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
            if mark_violators and (sm_no_h or sm_no_v):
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


class _BoxBatchAdapter:
    """Minimal NumPy-backed Boxes adapter matching Ultralytics BYTETracker.update()."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xyxy = xyxy.astype(np.float32)
        self.conf = conf.astype(np.float32)
        self.cls = cls.astype(np.float32)
        cx = 0.5 * (self.xyxy[:, 0] + self.xyxy[:, 2])
        cy = 0.5 * (self.xyxy[:, 1] + self.xyxy[:, 3])
        w = np.maximum(1.0, self.xyxy[:, 2] - self.xyxy[:, 0])
        h = np.maximum(1.0, self.xyxy[:, 3] - self.xyxy[:, 1])
        self.xywh = np.stack([cx, cy, w, h], axis=1).astype(np.float32)

    def __len__(self) -> int:
        return int(len(self.conf))

    def __getitem__(self, idx: Any) -> _BoxBatchAdapter:
        return _BoxBatchAdapter(self.xyxy[idx], self.conf[idx], self.cls[idx])


class ByteTrackWorkerTracker:
    """Kalman-filter + Hungarian-matching ByteTrack tracker powered by Ultralytics BYTETracker."""

    backend_name: str = "bytetrack"

    def __init__(
        self,
        smoothing_window: int = 5,
        track_buffer: int = 30,
        track_high_thresh: float = 0.25,
        track_low_thresh: float = 0.10,
        new_track_thresh: float = 0.25,
        match_thresh: float = 0.80,
    ) -> None:
        from types import SimpleNamespace
        from ultralytics.trackers.byte_tracker import BYTETracker

        self.smoothing_window = max(1, smoothing_window)
        self._bt_args = SimpleNamespace(
            tracker_type="bytetrack",
            track_high_thresh=track_high_thresh,
            track_low_thresh=track_low_thresh,
            new_track_thresh=new_track_thresh,
            track_buffer=track_buffer,
            match_thresh=match_thresh,
            fuse_score=True,
        )
        self._byte_tracker = BYTETracker(self._bt_args)
        self._states: dict[int, TrackState] = {}
        self._frame_idx = 0
        self._fallback_next_id = 10000
        self.unique_workers_seen: set[int] = set()
        self.unique_violators_seen: set[int] = set()

    def reset(self) -> None:
        self._byte_tracker.reset()
        self._states.clear()
        self._frame_idx = 0
        self.unique_workers_seen.clear()
        self.unique_violators_seen.clear()

    def record_violation_ids(self, track_ids: list[int]) -> None:
        for tid in track_ids:
            self.unique_violators_seen.add(tid)
            if tid in self._states:
                self._states[tid].ever_violated = True

    def update(
        self,
        detections: list[tuple[BBox, bool, bool]] | list[tuple[BBox, bool, bool, float]],
        frame: np.ndarray | None = None,
        mark_violators: bool = True,
    ) -> list[tuple[int, bool, bool, list[tuple[int, int]]]]:
        self._frame_idx += 1
        if not detections:
            empty = _BoxBatchAdapter(
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
            )
            self._byte_tracker.update(empty, frame)
            return []

        xyxy = np.asarray([d[0] for d in detections], dtype=np.float32)
        confs = np.asarray(
            [float(d[3]) if len(d) >= 4 else 0.85 for d in detections], dtype=np.float32
        )
        clss = np.zeros((len(detections),), dtype=np.float32)

        batch = _BoxBatchAdapter(xyxy, confs, clss)
        self._byte_tracker.update(batch, frame)

        # Read both activated and newly-initialized current-frame tracks so new entries have immediate IDs
        det_to_tid: dict[int, tuple[int, bool]] = {}
        cur_fid = self._byte_tracker.frame_id
        for strack in self._byte_tracker.tracked_stracks:
            if getattr(strack, "frame_id", -1) == cur_fid:
                det_idx = int(getattr(strack, "idx", -1))
                if 0 <= det_idx < len(detections):
                    det_to_tid[det_idx] = (int(strack.track_id), bool(strack.is_activated))

        results: list[tuple[int, bool, bool, list[tuple[int, int]]]] = []
        for det_idx, det_item in enumerate(detections):
            det_box, raw_no_h, raw_no_v = det_item[0], det_item[1], det_item[2]
            if det_idx in det_to_tid:
                tid, is_act = det_to_tid[det_idx]
            else:
                self._fallback_next_id += 1
                tid, is_act = self._fallback_next_id, False

            foot_pt = _foot_point(det_box)
            state = self._states.get(tid)
            if state is None:
                state = TrackState(
                    track_id=tid,
                    bbox=det_box,
                    last_frame=self._frame_idx,
                    missing_helmet_hist=deque(maxlen=self.smoothing_window),
                    missing_vest_hist=deque(maxlen=self.smoothing_window),
                )
                self._states[tid] = state
            else:
                state.bbox = det_box
                state.last_frame = self._frame_idx
                state.frames_seen += 1
            state.trail.append(foot_pt)

            if is_act or state.frames_seen >= 1:
                self.unique_workers_seen.add(tid)

            sm_no_h = state.smooth_missing_helmet(raw_no_h)
            sm_no_v = state.smooth_missing_vest(raw_no_v)
            if mark_violators and (sm_no_h or sm_no_v):
                state.ever_violated = True
                self.unique_violators_seen.add(tid)

            results.append((tid, sm_no_h, sm_no_v, list(state.trail)))

        return results


class ZoneDwellTracker:
    """Measures continuous worker dwell time inside a SafetyZone for loitering alerts."""

    def __init__(self, loitering_threshold_sec: float = 5.0, grace_sec: float = 1.5) -> None:
        self.loitering_threshold_sec = max(0.5, loitering_threshold_sec)
        self.grace_sec = grace_sec
        self._entry_time: dict[int, float] = {}
        self._last_inside_time: dict[int, float] = {}

    def reset(self) -> None:
        self._entry_time.clear()
        self._last_inside_time.clear()

    def update(
        self,
        track_id: int,
        in_zone: bool,
        timestamp_sec: float,
    ) -> tuple[float, bool]:
        """Return (dwell_seconds, is_loitering) for a tracked worker at timestamp_sec."""
        if not in_zone:
            last_in = self._last_inside_time.get(track_id)
            if last_in is None or (timestamp_sec - last_in) > self.grace_sec:
                self._entry_time.pop(track_id, None)
                self._last_inside_time.pop(track_id, None)
            return 0.0, False

        self._last_inside_time[track_id] = timestamp_sec
        if track_id not in self._entry_time:
            self._entry_time[track_id] = timestamp_sec
            return 0.0, False

        dwell = max(0.0, timestamp_sec - self._entry_time[track_id])
        return round(dwell, 1), dwell >= self.loitering_threshold_sec


def create_tracker(
    backend: TrackingBackend = "bytetrack",
    smoothing_window: int = 5,
    max_misses: int = 15,
) -> WorkerTracker | ByteTrackWorkerTracker:
    """Instantiate the configured tracking backend with safe fallback."""
    if backend == "bytetrack":
        try:
            return ByteTrackWorkerTracker(
                smoothing_window=smoothing_window,
                track_buffer=max(15, max_misses * 2),
            )
        except Exception:
            pass
    return WorkerTracker(max_misses=max_misses, smoothing_window=smoothing_window)
