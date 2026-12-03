"""Configuration, class normalization tables, and path defaults for PPE detection."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS_PATH = PROJECT_ROOT / "weights" / "best.pt"
DEFAULT_SAMPLE_VIDEO = PROJECT_ROOT / "samples" / "sample_construction.mp4"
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
COLOR_TEXT_LIGHT = (255, 255, 255)
COLOR_DARK_BG = (24, 24, 28)


def normalize_class_name(raw_name: str) -> CanonicalRole:
    """Normalize raw YOLO class label to a canonical PPE role."""
    cleaned = " ".join(raw_name.strip().lower().split())
    if cleaned in CLASS_ALIASES:
        return CLASS_ALIASES[cleaned]
    underscore = cleaned.replace("-", "_").replace(" ", "_")
    if underscore in CLASS_ALIASES:
        return CLASS_ALIASES[underscore]
    return "other"


@dataclass
class DetectorConfig:
    """Runtime configuration for YOLOv8n PPE detection and compliance checking."""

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
    smoothing_window: int = 5
    draw_trails: bool = True
    danger_zone_only: bool = False
    danger_zone_name: str = "High-Risk Zone"
    danger_zone_points: list[tuple[float, float]] | None = None
