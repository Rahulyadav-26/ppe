"""Configuration, YAML/env loading, class normalization, and path defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS_PATH = PROJECT_ROOT / "weights" / "best.pt"
DEFAULT_ONNX_PATH = PROJECT_ROOT / "weights" / "best.onnx"
DEFAULT_SAMPLE_VIDEO = PROJECT_ROOT / "samples" / "sample_construction.mp4"
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"
DEFAULT_HF_REPO_ID = "Hansung-Cho/yolov8-ppe-detection"
DEFAULT_HF_FILENAME = "best.pt"

CanonicalRole = Literal[
    "person",
    "helmet",
    "no_helmet",
    "vest",
    "no_vest",
    "mask",
    "no_mask",
    "other",
]

TrackingBackend = Literal["bytetrack", "custom_iou"]

# Maps common class labels across Roboflow Universe / Kaggle / HuggingFace PPE datasets
# into canonical roles so custom-trained weights work without code edits.
CLASS_ALIASES: dict[str, CanonicalRole] = {
    "person": "person",
    "worker": "person",
    "workers": "person",
    "hardhat": "helmet",
    "hard_hat": "helmet",
    "hard-hat": "helmet",
    "hard hat": "helmet",
    "helmet": "helmet",
    "safety_helmet": "helmet",
    "safety-helmet": "helmet",
    "safety helmet": "helmet",
    "no-hardhat": "no_helmet",
    "no_hardhat": "no_helmet",
    "no hardhat": "no_helmet",
    "no-hard_hat": "no_helmet",
    "no-helmet": "no_helmet",
    "no_helmet": "no_helmet",
    "no helmet": "no_helmet",
    "without_helmet": "no_helmet",
    "without helmet": "no_helmet",
    "safety vest": "vest",
    "safety_vest": "vest",
    "safety-vest": "vest",
    "vest": "vest",
    "no-safety vest": "no_vest",
    "no_safety_vest": "no_vest",
    "no-safety-vest": "no_vest",
    "no safety vest": "no_vest",
    "no-vest": "no_vest",
    "no_vest": "no_vest",
    "no vest": "no_vest",
    "without_vest": "no_vest",
    "without vest": "no_vest",
    "mask": "mask",
    "no-mask": "no_mask",
    "no_mask": "no_mask",
    "no mask": "no_mask",
}

# BGR colors for OpenCV drawing
COLOR_SAFE = (46, 204, 113)        # Green
COLOR_VIOLATION = (48, 59, 255)    # Bright Red
COLOR_HELMET = (0, 215, 255)       # Gold/Yellow
COLOR_VEST = (255, 191, 0)         # Cyan-Blue
COLOR_ALERT_YELLOW = (0, 220, 255) # Warning triangle fill
COLOR_LOITERING = (0, 140, 255)    # Amber-Orange
COLOR_TEXT_LIGHT = (255, 255, 255)
COLOR_DARK_BG = (24, 24, 28)

PRESET_ZONES_MAP: dict[str, list[tuple[float, float]]] = {
    "center": [(0.22, 0.16), (0.78, 0.16), (0.78, 0.94), (0.22, 0.94)],
    "left": [(0.04, 0.14), (0.50, 0.14), (0.50, 0.95), (0.04, 0.95)],
    "right": [(0.50, 0.14), (0.96, 0.14), (0.96, 0.95), (0.50, 0.95)],
}

PRESET_LINES_MAP: dict[str, list[tuple[float, float]]] = {
    "vertical_center": [(0.50, 0.14), (0.50, 0.94)],
    "horizontal_mid": [(0.08, 0.55), (0.92, 0.55)],
}


def normalize_class_name(raw_name: str) -> CanonicalRole:
    """Normalize raw YOLO class label to a canonical PPE role."""
    cleaned = " ".join(raw_name.strip().lower().split())
    if cleaned in CLASS_ALIASES:
        return CLASS_ALIASES[cleaned]
    underscore = cleaned.replace("-", "_").replace(" ", "_")
    if underscore in CLASS_ALIASES:
        return CLASS_ALIASES[underscore]
    return "other"


def load_dotenv_file(dotenv_path: Path | None = None) -> None:
    """Load simple KEY=VALUE lines from .env into os.environ without overwriting existing vars."""
    path = dotenv_path or (PROJECT_ROOT / ".env")
    if not path.exists():
        return
    try:
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val
    except OSError:
        pass


def load_yaml_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load central config.yaml if available, returning an empty dict on fallback."""
    load_dotenv_file()
    env_cfg = os.environ.get("PPE_CONFIG_PATH")
    target = Path(config_path or env_cfg or DEFAULT_CONFIG_PATH)
    if not target.exists():
        return {}
    try:
        data = yaml.safe_load(target.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def resolve_weights_path(raw_path: str | Path | None = None) -> Path:
    """Resolve model weights path relative to PROJECT_ROOT if needed."""
    env_weights = os.environ.get("PPE_WEIGHTS_PATH")
    candidate = Path(raw_path or env_weights or DEFAULT_WEIGHTS_PATH)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    return candidate


@dataclass
class DetectorConfig:
    """Runtime configuration for YOLOv8n PPE detection, tracking, counting, and zones."""

    weights_path: Path = field(default_factory=lambda: DEFAULT_WEIGHTS_PATH)
    conf_threshold: float = 0.30
    iou_threshold: float = 0.45
    imgsz: int = 640
    device: str = "cpu"
    check_helmet: bool = True
    check_vest: bool = True
    strict_missing_ppe: bool = True
    draw_ppe_boxes: bool = True
    ppe_overlap_threshold: float = 0.25
    head_region_ratio: float = 0.45
    torso_top_ratio: float = 0.15
    torso_bottom_ratio: float = 0.82
    enable_tracking: bool = True
    tracking_backend: TrackingBackend = "bytetrack"
    smoothing_window: int = 5
    draw_trails: bool = True
    max_misses: int = 15
    danger_zone_only: bool = False
    danger_zone_name: str = "High-Risk Zone"
    danger_zone_points: list[tuple[float, float]] | None = None
    loitering_threshold_sec: float = 5.0
    counting_enabled: bool = False
    counting_line: list[tuple[float, float]] | None = None
    counting_in_label: str = "IN"
    counting_out_label: str = "OUT"
    rtsp_reconnect_delay_sec: float = 2.0
    rtsp_max_retries: int = 0

    @classmethod
    def from_yaml(cls, config_path: Path | str | None = None) -> DetectorConfig:
        """Build a DetectorConfig from config.yaml with environment overrides."""
        raw = load_yaml_config(config_path)
        model_cfg = raw.get("model", {}) if isinstance(raw.get("model"), dict) else {}
        trk_cfg = raw.get("tracking", {}) if isinstance(raw.get("tracking"), dict) else {}
        stream_cfg = raw.get("stream", {}) if isinstance(raw.get("stream"), dict) else {}
        zone_cfg = raw.get("zone", {}) if isinstance(raw.get("zone"), dict) else {}
        cnt_cfg = raw.get("counting", {}) if isinstance(raw.get("counting"), dict) else {}

        weights = resolve_weights_path(model_cfg.get("weights_path"))
        zone_preset = str(zone_cfg.get("preset", "none")).lower()
        zone_points = zone_cfg.get("points")
        if zone_points and isinstance(zone_points, list) and len(zone_points) >= 3:
            parsed_zone = [(float(p[0]), float(p[1])) for p in zone_points]
        else:
            parsed_zone = PRESET_ZONES_MAP.get(zone_preset)

        cnt_points_raw = cnt_cfg.get("line_points")
        cnt_preset = str(cnt_cfg.get("preset", "vertical_center")).lower()
        if cnt_points_raw and isinstance(cnt_points_raw, list) and len(cnt_points_raw) == 2:
            parsed_line = [(float(p[0]), float(p[1])) for p in cnt_points_raw]
        else:
            parsed_line = PRESET_LINES_MAP.get(cnt_preset, PRESET_LINES_MAP["vertical_center"])

        backend_raw = str(trk_cfg.get("backend", "bytetrack")).lower()
        backend: TrackingBackend = "custom_iou" if backend_raw == "custom_iou" else "bytetrack"

        return cls(
            weights_path=weights,
            conf_threshold=float(model_cfg.get("conf_threshold", 0.30)),
            iou_threshold=float(model_cfg.get("iou_threshold", 0.45)),
            imgsz=int(model_cfg.get("imgsz", 640)),
            device=str(model_cfg.get("device", "cpu")),
            check_helmet=bool(model_cfg.get("check_helmet", True)),
            check_vest=bool(model_cfg.get("check_vest", True)),
            strict_missing_ppe=bool(model_cfg.get("strict_missing_ppe", True)),
            draw_ppe_boxes=bool(model_cfg.get("draw_ppe_boxes", True)),
            tracking_backend=backend,
            smoothing_window=int(trk_cfg.get("smoothing_window", 5)),
            draw_trails=bool(trk_cfg.get("draw_trails", True)),
            max_misses=int(trk_cfg.get("max_misses", 15)),
            danger_zone_only=bool(zone_cfg.get("danger_zone_only", False)),
            danger_zone_name=str(zone_cfg.get("name", "High-Risk Zone")),
            danger_zone_points=parsed_zone,
            loitering_threshold_sec=float(zone_cfg.get("loitering_threshold_sec", 5.0)),
            counting_enabled=bool(cnt_cfg.get("enabled", False)),
            counting_line=parsed_line,
            counting_in_label=str(cnt_cfg.get("in_label", "IN")),
            counting_out_label=str(cnt_cfg.get("out_label", "OUT")),
            rtsp_reconnect_delay_sec=float(stream_cfg.get("rtsp_reconnect_delay_sec", 2.0)),
            rtsp_max_retries=int(stream_cfg.get("rtsp_max_retries", 0)),
        )
