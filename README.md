# 🦺 PPE Guard AI — Industrial Safety Vision System

Real-time Personal Protective Equipment (PPE) compliance platform powered by **YOLOv8n**, **Multi-Object Worker Tracking**, **Safety Zone ROI Polygons**, **OpenCV**, **FastAPI (REST + WebSocket + MJPEG)**, **SQLite Incident Audit Log**, and **Streamlit**.

Detects **workers (`Person`)**, **safety helmets (`Hardhat`)**, and **high-visibility vests (`Safety Vest`)** across videos, uploaded clips, and live cameras—drawing green `SAFE` boxes or red `⚠️ NO HELMET` / `⚠️ NO VEST` alerts and automatically capturing violation evidence snapshots.

---

## ✨ Technical Highlights & Features

- **YOLOv8n Inference Engine ([ppe_detector/engine.py](file:///home/rahul/CODING/computervision/ppe_detector/engine.py)):** ~3.01M parameters, 6.0 MB weights, running at **~33+ FPS on CPU** (`~28-30 ms/frame`).
- **Multi-Object Worker Tracker + Temporal Hysteresis ([ppe_detector/tracker.py](file:///home/rahul/CODING/computervision/ppe_detector/tracker.py)):** Persistent worker track IDs (`ID #1`, `ID #2`, ...), motion trails, unique worker/violator counting, and rolling-window smoothing to suppress single-frame detection flicker.
- **Restricted Danger Zone ROI Engine ([ppe_detector/zones.py](file:///home/rahul/CODING/computervision/ppe_detector/zones.py)):** Normalized polygon zones (presets or 4-click custom ROI polygons drawn in the browser) using `cv2.pointPolygonTest` to detect `🚨 ZONE BREACH` violations.
- **SQLite Violation Audit Log & Snapshot Evidence ([ppe_detector/audit.py](file:///home/rahul/CODING/computervision/ppe_detector/audit.py)):** Cooldown-deduplicated incident storage with captured JPEG evidence thumbnails, filterable audit table, and one-click CSV report export.
- **FastAPI Backend + Command Center UI ([app/main.py](file:///home/rahul/CODING/computervision/app/main.py), [app/static/index.html](file:///home/rahul/CODING/computervision/app/static/index.html)):**
  - Real-time **WebSocket (`WS /ws/live`)** & **MJPEG (`/api/stream/webcam`, `/api/stream/demo`)** streaming
  - Async video processing jobs with live frame previews, H.264 browser playback, compliance timeline chart, and JSON/MP4 downloads
  - Optional browser Web Audio alert chime on active violations
- **Google Colab Training Pipeline ([notebooks/train_yolov8n_ppe_colab.ipynb](file:///home/rahul/CODING/computervision/notebooks/train_yolov8n_ppe_colab.ipynb)):** Downloads 800–1000 images in YOLOv8 format from Roboflow Universe and fine-tunes `yolov8n.pt` for 40 epochs on Colab T4 GPU.

---

## 📁 Project Structure

```text
├── app/
│   ├── main.py                        # FastAPI server (REST, WebSocket, MJPEG, Audit API)
│   ├── jobs.py                        # Background video job queue & live preview frames
│   ├── schemas.py                     # Pydantic v2 models
│   └── static/index.html              # Dark glassmorphic Industrial AI Command Center UI
├── ppe_detector/
│   ├── config.py                      # Config, canonical class aliases, OpenCV palette
│   ├── engine.py                      # YOLOv8n inference, compliance engine, HUD renderer
│   ├── tracker.py                     # Multi-object worker tracker & temporal smoothing
│   ├── zones.py                       # Normalized ROI safety zone polygons
│   ├── audit.py                       # SQLite incident logger + JPEG evidence + CSV export
│   └── video.py                       # OpenCV video/webcam/MJPEG pipelines + H.264 ffmpeg
├── notebooks/
│   └── train_yolov8n_ppe_colab.ipynb  # Google Colab T4 GPU training notebook
├── scripts/
│   ├── download_dataset.py            # Roboflow Universe downloader (800-1000 subset)
│   ├── download_weights.py            # Fetch pretrained YOLOv8n PPE weights
│   ├── train.py                       # YOLOv8n training CLI (30-50 epochs)
│   └── benchmark.py                   # Latency/FPS profiler & optional ONNX exporter
├── samples/
│   └── sample_construction.mp4        # Bundled 720p construction-site demo video
├── weights/
│   └── best.pt                        # YOLOv8n PPE weights (~6.0 MB)
├── tests/
│   └── test_compliance.py             # Unit + FastAPI + WebSocket integration tests
├── detect.py                          # OpenCV CLI runner (video / image / webcam)
└── streamlit_app.py                   # Streamlit dashboard with live webcam & audit log
```

---

## 🚀 Quickstart

```bash
cd /home/rahul/CODING/computervision
source .venv/bin/activate

# 1. OpenCV CLI live webcam or sample construction video
python detect.py --source 0
python detect.py --source samples/sample_construction.mp4 --show

# 2. FastAPI Command Center (http://localhost:8000 and /docs)
uvicorn app.main:app --host 0.0.0.0 --port 8000

# 3. Streamlit Control Center (http://localhost:8501)
streamlit run streamlit_app.py

# 4. Benchmark CPU inference latency & FPS
python scripts/benchmark.py --runs 30

# 5. Run automated tests
pytest -v
```
