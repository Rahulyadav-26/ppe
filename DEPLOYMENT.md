# PPE Guard AI — Deployment & Operations Guide

This repository ships production deployment configurations for **both** web apps plus CLI/RTSP edge execution:

- **FastAPI CCTV Command Center** ([`app/main.py`](app/main.py)) — Port `8000` (REST, 4-Cam WebSocket Wall `/ws/live`, RTSP `/api/stream/rtsp`, Video Jobs, SQLite WAL Audit Log, External Alerts)
- **Streamlit Dashboard** ([`streamlit_app.py`](streamlit_app.py)) — Port `8501` (6-tab Python UI: Video Analytics, WebRTC + RTSP Live Camera, 4-Cam CCTV Wall, Image Inspector, Incident Audit + Alerts, Model & Benchmarks)

---

## 1. Environment & Central Config (`config.yaml` + `.env`)

1. Tune thresholds, tracking backend (`bytetrack` / `custom_iou`), danger zone presets, loitering timer, and line counting in [`config.yaml`](config.yaml) without code edits.
2. Copy [`.env.example`](.env.example) to `.env` and fill any external alert credentials (Telegram, Webhook, or SMTP Email):
   ```bash
   cp .env.example .env
   ```

---

## 2. Local Full-Stack Deployment (Docker Compose)

Runs **both** services together with shared persistent storage in `./outputs` (SQLite WAL audit DB + incident snapshots + annotated videos) and `./uploads`:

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

## 3. RTSP / CCTV Camera Testing

Run directly from CLI:

```bash
python detect.py --source rtsp://user:pass@camera-ip:554/stream1 --zone center --count-line vertical_center --stride 2 --notify
```

Or connect any RTSP URL directly inside the **FastAPI Web UI** (`Video & RTSP Stream` or `Multi-Cam CCTV Wall (4-Ch)` tabs) or **Streamlit** (`Live Camera / RTSP` tab).

---

## 4. Cloud Hosting (Railway / Render / HF Spaces / Streamlit Cloud)

- **Railway ([`railway.toml`](railway.toml)):** `railway login && railway init && railway up` (health check `/api/health`).
- **Render ([`render.yaml`](render.yaml)):** Connect repo via **New → Blueprint** (`ppe-guard-api`, single-thread BLAS/FFmpeg guards included for 512 MB free tier).
- **Hugging Face Spaces:** Create a Docker Space with `app_port: 8000` in the Space `README.md` YAML header and push this repo.
- **Streamlit Community Cloud:** Select [`streamlit_app.py`](streamlit_app.py); dependencies are installed from [`requirements.txt`](requirements.txt) (or [`requirements-streamlit.txt`](requirements-streamlit.txt)) and [`packages.txt`](packages.txt). Add optional `METERED_DOMAIN` + `METERED_API_KEY` in Secrets for symmetric NAT WebRTC relay, plus optional `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, or `PPE_WEBHOOK_URL` for live external alerts.
