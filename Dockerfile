FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    YOLO_CONFIG_DIR=/tmp/Ultralytics \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

# System libs required by OpenCV (cv2) and FFmpeg H.264 browser transcoding
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# Install CPU-only PyTorch first so ultralytics avoids downloading ~2.5 GB CUDA wheels
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision && \
    pip install -r requirements.txt

COPY ppe_detector ./ppe_detector
COPY app ./app
COPY weights ./weights
COPY samples ./samples
COPY docs ./docs
COPY config.yaml detect.py streamlit_app.py pyproject.toml requirements-streamlit.txt README.md ./

RUN mkdir -p /app/outputs/incidents /app/outputs/api_jobs /app/uploads && \
    chmod -R 777 /app/outputs /app/uploads /tmp

# --- Streamlit Dashboard Target (docker build --target streamlit) ---
FROM base AS streamlit

EXPOSE 8501

RUN pip install -r requirements-streamlit.txt

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT', '8501') + '/_stcore/health')"

CMD ["sh", "-c", "streamlit run streamlit_app.py --server.port=${PORT:-8501} --server.address=0.0.0.0 --server.headless=true"]

# --- Default Target: FastAPI Command Center (REST + WebSocket + MJPEG + UI) ---
FROM base AS api

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT', '8000') + '/api/health')"

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
