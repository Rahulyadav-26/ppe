"""Pydantic response schemas for the PPE Guard AI FastAPI service."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    weights_path: str
    classes: dict[int, str]


class SystemInfoResponse(BaseModel):
    architecture: str
    weights_path: str
    weights_size_mb: float
    parameters: int
    modules: int
    input_size: int
    device: str
    classes: dict[int, str]
    torch_version: str
    opencv_version: str


class WorkerResult(BaseModel):
    worker_index: int
    bbox: list[float]
    confidence: float
    compliant: bool
    has_helmet: bool
    has_vest: bool
    missing_helmet: bool
    missing_vest: bool
    in_danger_zone: bool = False
    zone_dwell_sec: float = 0.0
    is_loitering: bool = False
    is_intrusion: bool = False
    alerts: list[str]


class ImageDetectionResponse(BaseModel):
    worker_count: int
    compliant_count: int
    violation_count: int
    no_helmet_count: int
    no_vest_count: int
    danger_zone_breaches: int = 0
    intrusion_count: int = 0
    loitering_count: int = 0
    line_in_count: int = 0
    line_out_count: int = 0
    tracking_backend: str = "none"
    unique_workers_tracked: int = 0
    unique_violators_tracked: int = 0
    alerts: list[str]
    inference_ms: float
    workers: list[WorkerResult]
    annotated_image_base64: str | None = None


class TimelinePoint(BaseModel):
    frame: int
    workers: int
    compliant: int
    violations: int
    no_helmet: int
    no_vest: int


class VideoSummarySchema(BaseModel):
    width: int
    height: int
    fps: float
    total_frames: int
    processed_frames: int
    frames_with_workers: int
    frames_with_violations: int
    frames_with_no_helmet: int
    frames_with_no_vest: int
    danger_zone_breach_frames: int = 0
    intrusion_frames: int = 0
    loitering_frames: int = 0
    line_in_count: int = 0
    line_out_count: int = 0
    tracking_backend: str = "bytetrack"
    max_workers_in_frame: int
    unique_workers_tracked: int = 0
    unique_violators_tracked: int = 0
    avg_inference_ms: float
    compliance_rate_pct: float
    alerts_triggered: list[str]
    timeline: list[TimelinePoint] = Field(default_factory=list)


class VideoJobResponse(BaseModel):
    job_id: str
    status: Literal["queued", "processing", "completed", "failed"]
    progress_pct: float = Field(ge=0.0, le=100.0)
    processed_frames: int
    total_frames: int
    output_video_url: str | None = None
    summary: VideoSummarySchema | None = None
    error: str | None = None


class IncidentResponse(BaseModel):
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
    snapshot_url: str | None = None


class IncidentListResponse(BaseModel):
    stats: dict[str, Any]
    incidents: list[IncidentResponse]


class AlertStatusResponse(BaseModel):
    channels: dict[str, bool]
    cooldown_seconds: float
    recent_deliveries: list[dict[str, Any]]
