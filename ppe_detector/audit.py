"""SQLite violation audit log and JPEG snapshot evidence store."""

from __future__ import annotations

import csv
import io
import sqlite3
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from ppe_detector.config import PROJECT_ROOT
from ppe_detector.engine import FrameAnalysis

DEFAULT_AUDIT_DB = PROJECT_ROOT / "outputs" / "ppe_audit.db"
DEFAULT_INCIDENTS_DIR = PROJECT_ROOT / "outputs" / "incidents"


@dataclass
class IncidentRecord:
    """Single logged PPE / safety violation event with optional evidence snapshot."""

    id: int
    created_at: str
    source: str
    track_id: int
    violations: str
    missing_helmet: bool
    missing_vest: bool
    in_danger_zone: bool
    confidence: float
    snapshot_filename: str | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["snapshot_url"] = (
            f"/api/incidents/{self.id}/snapshot" if self.snapshot_filename else None
        )
        return d


class IncidentStore:
    """Thread-safe SQLite store (WAL enabled) with cooldown deduplication for PPE violations."""

    def __init__(
        self,
        db_path: Path = DEFAULT_AUDIT_DB,
        snapshots_dir: Path = DEFAULT_INCIDENTS_DIR,
        cooldown_seconds: float = 5.0,
    ) -> None:
        self.db_path = db_path
        self.snapshots_dir = snapshots_dir
        self.cooldown_seconds = cooldown_seconds
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._last_logged: dict[tuple[str, int, str], float] = {}
        self._conn = sqlite3.connect(
            str(self.db_path), timeout=10.0, check_same_thread=False
        )
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS incidents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    source TEXT NOT NULL,
                    track_id INTEGER NOT NULL,
                    violations TEXT NOT NULL,
                    missing_helmet INTEGER NOT NULL,
                    missing_vest INTEGER NOT NULL,
                    in_danger_zone INTEGER NOT NULL,
                    confidence REAL NOT NULL,
                    snapshot_filename TEXT
                )
                """
            )
            self._conn.commit()

    def record_analysis(
        self,
        source: str,
        analysis: FrameAnalysis,
        annotated_frame: np.ndarray | None = None,
        bypass_cooldown: bool = False,
    ) -> list[IncidentRecord]:
        """Persist non-compliant worker & standalone violation events with cooldown deduplication."""
        violators = [p for p in analysis.persons if not p.is_compliant]
        standalone = analysis.standalone_alerts
        if not violators and not standalone:
            return []

        now_mono = time.monotonic()
        created_records: list[IncidentRecord] = []
        snapshot_name: str | None = None

        candidates: list[tuple[int, str, bool, bool, bool, float]] = []
        for person in violators:
            candidates.append(
                (
                    person.worker_index,
                    " + ".join(person.alerts),
                    person.missing_helmet,
                    person.missing_vest,
                    bool(getattr(person, "in_danger_zone", False)),
                    float(person.confidence),
                )
            )
        for idx, (_, label, conf) in enumerate(standalone, start=1):
            candidates.append(
                (
                    -idx,
                    label,
                    label == "NO HELMET",
                    label == "NO VEST",
                    False,
                    float(conf),
                )
            )

        with self._lock:
            for track_id, v_text, miss_h, miss_v, in_zone, conf in candidates:
                dedup_key = (source, track_id, v_text)
                prev = self._last_logged.get(dedup_key)
                if (
                    not bypass_cooldown
                    and prev is not None
                    and (now_mono - prev) < self.cooldown_seconds
                ):
                    continue

                if snapshot_name is None and annotated_frame is not None:
                    snapshot_name = (
                        f"inc_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
                        f"_{uuid.uuid4().hex[:6]}.jpg"
                    )
                    cv2.imwrite(
                        str(self.snapshots_dir / snapshot_name),
                        annotated_frame,
                        [int(cv2.IMWRITE_JPEG_QUALITY), 85],
                    )

                ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
                cur = self._conn.execute(
                    """
                    INSERT INTO incidents (
                        created_at, source, track_id, violations,
                        missing_helmet, missing_vest, in_danger_zone,
                        confidence, snapshot_filename
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ts,
                        source,
                        track_id,
                        v_text,
                        int(miss_h),
                        int(miss_v),
                        int(in_zone),
                        round(conf, 3),
                        snapshot_name,
                    ),
                )
                self._last_logged[dedup_key] = now_mono
                created_records.append(
                    IncidentRecord(
                        id=int(cur.lastrowid),
                        created_at=ts,
                        source=source,
                        track_id=track_id,
                        violations=v_text,
                        missing_helmet=miss_h,
                        missing_vest=miss_v,
                        in_danger_zone=in_zone,
                        confidence=round(conf, 3),
                        snapshot_filename=snapshot_name,
                    )
                )

            if created_records:
                self._conn.commit()

        return created_records

    def list_incidents(
        self, limit: int = 100, violation_type: str | None = None
    ) -> list[IncidentRecord]:
        with self._lock:
            if violation_type:
                rows = self._conn.execute(
                    "SELECT * FROM incidents WHERE violations LIKE ? ORDER BY id DESC LIMIT ?",
                    (f"%{violation_type}%", limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM incidents ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def get_incident(self, incident_id: int) -> IncidentRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM incidents WHERE id = ?", (incident_id,)
            ).fetchone()
        return self._row_to_record(row) if row else None

    def get_stats(self) -> dict:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT
                    COUNT(*) AS total_incidents,
                    COALESCE(SUM(missing_helmet), 0) AS no_helmet_incidents,
                    COALESCE(SUM(missing_vest), 0) AS no_vest_incidents,
                    COALESCE(SUM(in_danger_zone), 0) AS danger_zone_incidents
                FROM incidents
                """
            ).fetchone()
        return (
            dict(row)
            if row
            else {
                "total_incidents": 0,
                "no_helmet_incidents": 0,
                "no_vest_incidents": 0,
                "danger_zone_incidents": 0,
            }
        )

    def export_csv(self) -> str:
        records = self.list_incidents(limit=5000)
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "id",
                "created_at",
                "source",
                "worker_track_id",
                "violations",
                "missing_helmet",
                "missing_vest",
                "in_danger_zone",
                "confidence",
                "snapshot_filename",
            ]
        )
        for rec in records:
            writer.writerow(
                [
                    rec.id,
                    rec.created_at,
                    rec.source,
                    rec.track_id,
                    rec.violations,
                    rec.missing_helmet,
                    rec.missing_vest,
                    rec.in_danger_zone,
                    rec.confidence,
                    rec.snapshot_filename or "",
                ]
            )
        return buf.getvalue()

    def clear(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM incidents")
            self._conn.commit()
            self._last_logged.clear()
        for jpg in self.snapshots_dir.glob("*.jpg"):
            jpg.unlink(missing_ok=True)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> IncidentRecord:
        return IncidentRecord(
            id=int(row["id"]),
            created_at=str(row["created_at"]),
            source=str(row["source"]),
            track_id=int(row["track_id"]),
            violations=str(row["violations"]),
            missing_helmet=bool(row["missing_helmet"]),
            missing_vest=bool(row["missing_vest"]),
            in_danger_zone=bool(row["in_danger_zone"]),
            confidence=float(row["confidence"]),
            snapshot_filename=row["snapshot_filename"],
        )
