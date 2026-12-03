# 🦺 PPE Guard AI — Industrial CCTV Safety Vision Platform

[![GitHub Repo](https://img.shields.io/badge/GitHub-Rahulyadav--26%2Fppe-181717?logo=github)](https://github.com/Rahulyadav-26/ppe)
[![CI Tests](https://github.com/Rahulyadav-26/ppe/actions/workflows/ci.yml/badge.svg)](https://github.com/Rahulyadav-26/ppe/actions/workflows/ci.yml)
[![Live Streamlit](https://img.shields.io/badge/Live_Demo-Streamlit_Cloud-FF4B4B?logo=streamlit)](https://share.streamlit.io/)
[![Live FastAPI](https://img.shields.io/badge/Live_API-Railway_Deployment-0B0D0E?logo=railway)](https://railway.app/)

> **GitHub:** [github.com/Rahulyadav-26/ppe](https://github.com/Rahulyadav-26/ppe) • **Streamlit UI:** `streamlit_app.py` (Deploy URL configured via Streamlit Cloud) • **FastAPI Command Center:** `app/main.py` (`railway.toml` / `render.yaml`)

End-to-end CCTV computer vision analytics system built with **YOLOv8n (PyTorch `.pt` + ONNX)**, **Ultralytics ByteTrack**, **OpenCV**, **FastAPI (4-Cam WebSocket Wall + REST + MJPEG)**, **Streamlit (WebRTC + RTSP)**, **SQLite WAL Audit Log**, and **Telegram/Webhook/Email Snapshot Alerts**.

---

## 🏗️ System Architecture

![PPE Guard AI Architecture](docs/architecture.png)

---

## ✨ Production CCTV Capabilities

- **RTSP / CCTV Stream Ingestion ([`ppe_detector/video.py`](ppe_detector/video.py)):** Connects to `rtsp://...` IP cameras over low-latency TCP with **auto-reconnect** and **`cap.grab()` frame-skipping**.
- **4-Channel Multi-Cam CCTV Wall ([`app/static/index.html`](app/static/index.html)):** Monitor up to 4 concurrent camera feeds (`Sample Loop`, `RTSP URL`, `/dev/video0`) simultaneously with isolated per-camera ByteTrack state and live telemetry.
- **ByteTrack + Custom IoU Tracking ([`ppe_detector/tracker.py`](ppe_detector/tracker.py)):** Kalman-filter + Hungarian matching (`ultralytics` `BYTETracker` with `lap`) plus temporal compliance smoothing (`smoothing_window=5`) to eliminate single-frame flicker and reduce ID switches during worker crossovers.
- **Virtual Line People Counting ([`ppe_detector/counting.py`](ppe_detector/counting.py)):** Normalized tripwire line intersection tracking `IN` / `OUT` crossings and live occupancy per stream.
- **Zone Intrusion & Loitering Detection ([`ppe_detector/zones.py`](ppe_detector/zones.py)):** Polygon Danger Zone ROI (`cv2.pointPolygonTest`) raising **`INTRUSION`** alerts on non-compliant entry and **`LOITERING (Xs)`** alerts when continuous dwell time exceeds the configured threshold (`5.0s` default).
- **Real-Time Snapshot Alerting ([`ppe_detector/alerts.py`](ppe_detector/alerts.py)):** Non-blocking async dispatcher with cooldown deduplication sending annotated JPEG evidence to **Telegram Bot**, **Webhooks (Slack/Discord/n8n)**, and **SMTP Email**.
- **SQLite WAL Audit Store ([`ppe_detector/audit.py`](ppe_detector/audit.py)):** Persistent incident table, evidence snapshot viewer, filterable audit UI, and one-click CSV export.
- **Central YAML Configuration ([`config.yaml`](config.yaml)):** Tune thresholds, tracking backend, counting lines, danger zone presets, loitering timer, and alert settings without modifying code.

---

## 📊 Model Card & Measured Benchmarks

Training metrics extracted from [`weights/best.pt`](weights/best.pt) (`train_mask_colab3`, 30 epochs on YOLOv8n):

| Precision (Best Ep. 29) | Recall (Best Ep. 29) | mAP@50 (Best Ep. 29) | mAP@50-95 (Best Ep. 29) | Parameters |
|-------------------------|----------------------|----------------------|-------------------------|------------|
| **82.9%** (`0.829`) | **68.5%** (`0.685`) | **74.4%** (`0.744`) | **43.7%** (`0.437`) | `3.01M` (`5.96 MB`) |

![YOLOv8n Training Curves](docs/results.png)

### Measured CPU Benchmark (`.pt` vs `.onnx` on AMD Ryzen 5 5600H)

| Format | Weights | Size | Input Size | Mean Latency | p95 Latency | Measured FPS |
|--------|---------|------|------------|--------------|-------------|--------------|
| **PyTorch (`.pt`)** | `weights/best.pt` | `5.96 MB` | `640×640` | `32.52 ms` | `41.76 ms` | **`30.7 FPS`** |
| **ONNX Runtime (`.onnx`)** | `weights/best.onnx` | `11.68 MB` | `640×640` | `37.75 ms` | `49.79 ms` | **`26.5 FPS`** |
| **PyTorch (`.pt`)** | `weights/best.pt` | `5.96 MB` | `320×320` | `10.79 ms` | `11.65 ms` | **`92.6 FPS`** |

- Full Model Card & `v1` vs `v2` table: **[`docs/MODEL_CARD.md`](docs/MODEL_CARD.md)**
- Empirical Failure Mode Analysis (Low Light, Distant Scale, Motion Blur, Occlusion): **[`docs/failures.md`](docs/failures.md)**

---

## 📁 Project Structure

```text
├── config.yaml                        # Central config (model, ByteTrack, zones, counting, alerts)
├── .env.example                       # Telegram / Webhook / SMTP alert credential template
├── app/
│   ├── main.py                        # FastAPI server (4-Cam WS, RTSP, REST, MJPEG, Alerts, Audit)
│   ├── jobs.py                        # Bounded async video job queue & live JPEG previews
│   ├── schemas.py                     # Pydantic v2 models
│   └── static/index.html              # Industrial CCTV Command Center + 4-Cam Wall UI
├── ppe_detector/
│   ├── config.py                      # YAML/env config loader, canonical class aliases, palette
│   ├── engine.py                      # YOLOv8n (PT/ONNX) inference, compliance & HUD renderer
│   ├── tracker.py                     # ByteTrack + Custom IoU trackers + ZoneDwellTracker
│   ├── counting.py                    # Virtual tripwire line crossing people counter (IN/OUT)
│   ├── zones.py                       # Normalized ROI safety polygons & intrusion checks
│   ├── alerts.py                      # Async Telegram, Webhook & Email snapshot dispatcher
│   ├── audit.py                       # SQLite WAL incident store + JPEG snapshots + CSV export
│   └── video.py                       # RTSP auto-reconnect, frame-skip, video/MJPEG + FFmpeg H.264
├── docs/
│   ├── MODEL_CARD.md                  # Real training stats, ONNX benchmark & v1 vs v2 comparison
│   ├── failures.md                    # 5 empirical failure analyses with root causes & fixes
│   ├── architecture.png               # System pipeline diagram
│   ├── results.png / results.csv      # 30-epoch training curves & raw metrics
│   └── failures/                      # Annotated failure case screenshots
├── scripts/
│   ├── benchmark.py                   # Latency/FPS profiler & .pt vs .onnx comparison
│   ├── extract_training_artifacts.py  # Reproducible results.csv / results.png extractor
│   ├── analyze_failures.py            # Failure scenario test runner
│   ├── download_dataset.py            # Roboflow dataset downloader
│   ├── download_weights.py            # Pretrained weights fetcher
│   └── train.py                       # YOLOv8n fine-tuning script
├── tests/test_compliance.py           # 15 isolated unit, ONNX, Streamlit & FastAPI tests
├── .github/workflows/ci.yml           # GitHub Actions CI test pipeline
├── Dockerfile & docker-compose.yml    # One-command full stack deployment
├── detect.py                          # CLI runner (RTSP / video / image / webcam)
└── streamlit_app.py                   # 6-tab Streamlit Control Center (Video, WebRTC, 4-Cam Wall, Audit, Model Card)
```

---

## 🚀 Quickstart

```bash
cd /home/rahul/CODING/computervision
source .venv/bin/activate

# 1. Run CLI on sample video with ByteTrack, Danger Zone, Counting Line & Loitering
python detect.py --source samples/sample_construction.mp4 --zone center --count-line vertical_center --loitering-sec 4

# 2. Run CLI on a live RTSP CCTV camera with frame-skip and Telegram/Webhook alerts
python detect.py --source rtsp://user:pass@camera-ip:554/stream1 --stride 2 --zone center --notify

# 3. Launch FastAPI Command Center + 4-Cam CCTV Wall (http://localhost:8000)
uvicorn app.main:app --host 0.0.0.0 --port 8000

# 4. Launch Streamlit Control Center (http://localhost:8501)
streamlit run streamlit_app.py

# 5. Launch full stack with Docker Compose
docker compose up -d --build

# 6. Benchmark PyTorch (.pt) vs ONNX (.onnx)
python scripts/benchmark.py --compare-onnx --runs 30 --imgsz 640

# 7. Run automated test suite (15 tests)
pytest -v
```
