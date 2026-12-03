"""Generate docs/architecture.png illustrating the PPE Guard AI CCTV analytics pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ppe_detector.config import PROJECT_ROOT


def _box(ax, x, y, w, h, title, subtitle, facecolor="#172030", edgecolor="#38bdf8"):
    rect = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.025",
        linewidth=1.8,
        edgecolor=edgecolor,
        facecolor=facecolor,
    )
    ax.add_patch(rect)
    ax.text(
        x + w / 2,
        y + h * 0.65,
        title,
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color="#f8fafc",
    )
    ax.text(
        x + w / 2,
        y + h * 0.30,
        subtitle,
        ha="center",
        va="center",
        fontsize=8.2,
        color="#cbd5e1",
    )


def _arrow(ax, x1, y1, x2, y2, color="#94a3b8"):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.8, shrinkA=2, shrinkB=2),
    )


def main() -> None:
    fig, ax = plt.subplots(figsize=(14, 7.2), dpi=160)
    fig.patch.set_facecolor("#0b111b")
    ax.set_facecolor("#0b111b")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    ax.text(
        0.5,
        0.95,
        "PPE Guard AI — End-to-End CCTV Safety Vision Architecture",
        ha="center",
        va="center",
        fontsize=15,
        fontweight="bold",
        color="#f8fafc",
    )
    ax.text(
        0.5,
        0.905,
        "config.yaml  •  YOLOv8n (PyTorch / ONNX Runtime)  •  ByteTrack  •  Zone Intrusion & Loitering  •  Line Counting  •  Real-Time Alerts",
        ha="center",
        va="center",
        fontsize=9.2,
        color="#94a3b8",
    )

    # Layer 1: Video Ingestion
    _box(ax, 0.03, 0.67, 0.20, 0.16, "RTSP / CCTV Feeds", "Auto-reconnect TCP\n+ Frame-skip stride", "#152238", "#38bdf8")
    _box(ax, 0.03, 0.44, 0.20, 0.16, "4-Cam Wall & Webcam", "WebSocket / WebRTC\n+ OpenCV VideoCapture", "#152238", "#38bdf8")
    _box(ax, 0.03, 0.21, 0.20, 0.16, "Video & Image Jobs", "Async ThreadPool + FFmpeg\nH.264 browser transcode", "#152238", "#38bdf8")

    # Layer 2: Inference & Tracking
    _box(ax, 0.30, 0.56, 0.22, 0.24, "YOLOv8n Inference", "3.01M params (best.pt / best.onnx)\nPerson, Hardhat, Vest,\nNO-Hardhat, NO-Vest", "#1e293b", "#f59e0b")
    _box(ax, 0.30, 0.23, 0.22, 0.24, "Multi-Object Tracker", "Ultralytics ByteTrack\n(Kalman + Hungarian) or\nCustom IoU + Smoothing", "#1e293b", "#f59e0b")

    # Layer 3: Analytics Rules
    _box(ax, 0.58, 0.65, 0.18, 0.18, "Spatial PPE Engine", "Head/Torso Containment\n+ Temporal Hysteresis\n(flicker suppression)", "#172536", "#22c55e")
    _box(ax, 0.58, 0.43, 0.18, 0.18, "Zone Intrusion & Dwell", "Polygon ROI Check +\nLoitering Timer (>=5s)\nINTRUSION / LOITERING", "#172536", "#ef4444")
    _box(ax, 0.58, 0.21, 0.18, 0.18, "Line People Counter", "Virtual Tripwire Line\nSegment Crossing\nIN / OUT Occupancy", "#172536", "#a855f7")

    # Layer 4: Outputs & Alerts
    _box(ax, 0.81, 0.65, 0.16, 0.18, "Command Center UI", "FastAPI 4-Cam Wall +\nStreamlit Dashboard\nLive HUD + Timeline", "#1a202c", "#38bdf8")
    _box(ax, 0.81, 0.43, 0.16, 0.18, "SQLite Audit Store", "WAL Mode + Cooldown\nJPEG Evidence Snapshots\n+ 1-Click CSV Export", "#1a202c", "#22c55e")
    _box(ax, 0.81, 0.21, 0.16, 0.18, "Alert Dispatcher", "Async Queue + Cooldown\nTelegram Photo Bot +\nWebhook + SMTP Email", "#1a202c", "#f59e0b")

    # Footer bar
    _box(ax, 0.03, 0.04, 0.94, 0.11, "Production Engineering & DevOps", "config.yaml  |  Docker Compose (API :8000 + Streamlit :8501)  |  GitHub Actions CI (pytest)  |  Railway / Render / HF Spaces", "#111827", "#64748b")

    # Arrows
    for sy in (0.75, 0.52, 0.29):
        _arrow(ax, 0.23, sy, 0.30, 0.68 if sy > 0.4 else 0.35, "#38bdf8")
    _arrow(ax, 0.41, 0.56, 0.41, 0.47, "#f59e0b")
    _arrow(ax, 0.52, 0.68, 0.58, 0.74, "#f59e0b")
    _arrow(ax, 0.52, 0.36, 0.58, 0.52, "#f59e0b")
    _arrow(ax, 0.52, 0.32, 0.58, 0.30, "#f59e0b")
    _arrow(ax, 0.76, 0.74, 0.81, 0.74, "#22c55e")
    _arrow(ax, 0.76, 0.52, 0.81, 0.52, "#ef4444")
    _arrow(ax, 0.76, 0.30, 0.81, 0.30, "#a855f7")

    out_path = PROJECT_ROOT / "docs" / "architecture.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
