# Model Card & Engineering Evaluation — YOLOv8n PPE (`train_mask_colab3`)

## 1. Model Identity & Training Provenance

Metadata extracted directly from [`weights/best.pt`](../weights/best.pt):

| Property | Value |
|----------|-------|
| **Architecture** | `YOLOv8n` (`72` fused layers, `3,012,798` total params, `8.1 GFLOPs`) |
| **Training Run** | `train_mask_colab3` (`epochs=30`, `batch=16`, `imgsz=640`, Colab GPU `device=0`) |
| **Total Training Time** | `1584.12 s` (~26.4 minutes) |
| **Checkpoint Format** | PyTorch `best.pt` (`5.96 MB`) & exported ONNX `best.onnx` (`11.68 MB`) |
| **Classes (10)** | `Hardhat`, `Mask`, `NO-Hardhat`, `NO-Mask`, `NO-Safety Vest`, `Person`, `Safety Cone`, `Safety Vest`, `machinery`, `vehicle` |

---

## 2. Overall Validation Metrics (`train_mask_colab3`)

Extracted directly from `train_metrics` & 30-epoch `train_results` inside [`weights/best.pt`](../weights/best.pt) (full epoch CSV saved at [`docs/results.csv`](results.csv)):

| Metric | Best Checkpoint (Epoch 29) | Final Epoch (Epoch 30) |
|--------|----------------------------|------------------------|
| **Precision (`B`)** | `0.829` (**82.9%**) | `0.851` (**85.1%**) |
| **Recall (`B`)** | `0.685` (**68.5%**) | `0.675` (**67.5%**) |
| **mAP@50 (`B`)** | `0.744` (**74.4%**) | `0.745` (**74.5%**) |
| **mAP@50-95 (`B`)** | `0.437` (**43.7%**) | `0.426` (**42.6%**) |

![YOLOv8n Training Curves](results.png)

---

## 3. Per-Class mAP & Confusion Matrix

`weights/best.pt` embeds epoch-level aggregate metrics (`results.csv` / `results.png`) but does **not** embed the per-class validation table or confusion matrix image, and the original Drive validation set (`/content/drive/MyDrive/Project/Object_Detection/custom_colab.yaml`) is not stored in this repository.

To populate exact per-class metrics and `docs/confusion_matrix.png` without fabricating numbers:

```bash
# Option A: Copy confusion_matrix.png directly from Drive folder train_mask_colab3/ into docs/
# Option B: Re-run validation locally if your dataset YAML is mounted:
yolo val task=detect model=weights/best.pt data=/path/to/custom_colab.yaml imgsz=640
```

| Class | Precision | Recall | mAP@50 | mAP@50-95 | Notes |
|-------|-----------|--------|--------|-----------|-------|
| `Person` | *Pending `yolo val`* | *Pending `yolo val`* | *Pending* | *Pending* | Primary anchor for spatial PPE association |
| `Hardhat` | *Pending `yolo val`* | *Pending `yolo val`* | *Pending* | *Pending* | Small head-top target; sensitive to distant camera scale |
| `NO-Hardhat` | *Pending `yolo val`* | *Pending `yolo val`* | *Pending* | *Pending* | Backed up by `strict_missing_ppe` spatial check |
| `Safety Vest` | *Pending `yolo val`* | *Pending `yolo val`* | *Pending* | *Pending* | High-vis contrast helps low-light recall |
| `NO-Safety Vest` | *Pending `yolo val`* | *Pending `yolo val`* | *Pending* | *Pending* | Prone to partial torso occlusion behind barriers |

*(See [`docs/failures.md`](failures.md) for empirically measured failure modes on low light, distant scale, motion blur, and occlusion.)*

---

## 4. Measured CPU Inference Benchmark: PyTorch (`.pt`) vs ONNX (`.onnx`)

Measured via `python scripts/benchmark.py --compare-onnx --runs 30 --imgsz 640` and `--imgsz 320` on **AMD Ryzen 5 5600H (CPU)** (`torch 2.15.0+cpu`, `onnxruntime 1.32.0`, 3 warmup runs + 30 timed frames on `samples/sample_construction.mp4`):

| Runtime / Format | Weights File | Size | Input Size | Mean Latency | p50 Latency | p95 Latency | Measured FPS |
|------------------|--------------|------|------------|--------------|-------------|-------------|--------------|
| **PyTorch (`.pt`)** | `weights/best.pt` | `5.96 MB` | `640×640` | `32.52 ms` | `28.78 ms` | `41.76 ms` | **`30.7 FPS`** |
| **ONNX Runtime (`.onnx`)** | `weights/best.onnx` | `11.68 MB` | `640×640` | `37.75 ms` | `33.85 ms` | `49.79 ms` | **`26.5 FPS`** |
| **PyTorch (`.pt`)** | `weights/best.pt` | `5.96 MB` | `320×320` | `10.79 ms` | `10.75 ms` | `11.65 ms` | **`92.6 FPS`** |

> **Engineering Observation:** On Ryzen 5 5600H CPU at `batch=1`, fused FP32 PyTorch (`torch 2.15.0+cpu` with oneDNN) ran slightly faster (`30.7 FPS`) than unsimplified FP32 ONNX (`26.5 FPS`, exported without `onnxslim`). ONNX export still enables PyTorch-free edge deployments (`11.68 MB` model artifact) and INT8 quantization pipelines where required.

---

## 5. System Evolution: `v1` Baseline vs `v2` Production CCTV Analytics

| Dimension | `v1` (Initial Prototype) | `v2` (Current Production System) |
|-----------|--------------------------|----------------------------------|
| **Video Ingestion** | Local MP4 upload & `/dev/video0` webcam | **RTSP/CCTV TCP streams** with auto-reconnect, `cap.grab()` frame-skip, plus **4-channel Multi-Cam Wall** |
| **Tracking** | Custom greedy IoU + centroid matcher | **Ultralytics ByteTrack** (Kalman filter + Hungarian assignment via `lap`) + Custom IoU fallback |
| **Compliance & Zones** | Spatial helmet/vest check + static zone breach | PPE compliance + **Virtual Line People Counting (`IN/OUT`)** + **Zone Intrusion** + **Loitering Dwell Timer (`≥5s`)** |
| **Alerting** | On-screen bounding box + SQLite row | Async **Telegram Bot photo alerts, Webhooks, & SMTP Email** + SQLite WAL audit store + JPEG snapshots |
| **Model & Config** | Hardcoded PyTorch defaults (`best.pt`) | Dual **`.pt` + `.onnx` runtime** + central **`config.yaml`** + `.env` secrets |
| **Deployment & CI** | Manual script launch | **Docker Compose** (API + Streamlit), Railway/Render/HF configs, **GitHub Actions CI (`15` automated tests)** |
