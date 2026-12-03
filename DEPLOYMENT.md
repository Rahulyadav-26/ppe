# PPE Guard AI — Deployment Guide

This repository ships ready-to-run deployment configurations for **both** web apps:

- **FastAPI Command Center** ([`app/main.py`](app/main.py)) — Port `8000` (REST, WebSocket `/ws/live`, MJPEG, Video Jobs, SQLite Audit Log, Web UI)
- **Streamlit Dashboard** ([`streamlit_app.py`](streamlit_app.py)) — Port `8501` (4-tab Python UI)

---

## 1. Local Full-Stack Deployment (Docker Compose)

Runs **both** services together with shared persistent storage in `./outputs` (SQLite audit DB + incident snapshots + annotated videos) and `./uploads`:

```bash
docker compose up -d --build
```

- FastAPI Command Center: `http://localhost:8000` (API Docs: `http://localhost:8000/docs`)
- Streamlit Dashboard: `http://localhost:8501`

Stop containers:

```bash
docker compose down
```

---

## 2. Hugging Face Spaces (Free 16 GB RAM Docker Hosting)

Hugging Face Spaces provides free CPU hardware (`2 vCPU`, `16 GB RAM`) ideal for PyTorch + YOLOv8n + FFmpeg.

1. Create a new **Docker Space** at `https://huggingface.co/new-space` (set `app_port: 8000` in the Space `README.md` YAML header).
2. Push this repository (or upload files including `Dockerfile`, `weights/best.pt`, `samples/sample_construction.mp4`):
   ```bash
   git init
   git add .
   git commit -m "Deploy PPE Guard AI"
   huggingface-cli login   # or: hf auth login
   git remote add space https://huggingface.co/spaces/<YOUR_USERNAME>/<SPACE_NAME>
   git push space main
   ```

---

## 3. Railway (`railway.toml` + `Dockerfile`)

`railway.toml` is pre-configured with Docker builder and `/api/health` health checks.

```bash
railway login
railway init
railway up
```

To deploy the Streamlit dashboard as a second Railway service in the same project, set its Docker target/build command or start command to:

```bash
streamlit run streamlit_app.py --server.port=$PORT --server.address=0.0.0.0 --server.headless=true
```

---

## 4. Render (`render.yaml` Blueprint)

Push this repo to GitHub and connect it via **New → Blueprint** in Render. `render.yaml` automatically provisions the Docker FastAPI web service (`ppe-guard-api`) with health check `/api/health`.

---

## 5. Streamlit Community Cloud (`streamlit_app.py`)

For standalone free Streamlit hosting:

1. Push this repo to GitHub.
2. In Streamlit Community Cloud, select:
   - **Main file path:** `streamlit_app.py`
   - **Dependencies:** `requirements-streamlit.txt`
   - System libraries (`ffmpeg`, `libgl1`, `libglib2.0-0`) are installed automatically from [`packages.txt`](packages.txt), and server/theme settings are read from [`.streamlit/config.toml`](.streamlit/config.toml).

---

## Cloud Webcam Note

On remote cloud servers, there is no local `/dev/video0` camera device. Use:
- **Browser Camera (`getUserMedia`)** mode in the **Live Camera** tab (works automatically over HTTPS on cloud URLs)
- **Live Stream Sample (WebSocket)** or **Video Upload** / **Image Inspector**
