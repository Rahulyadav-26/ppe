# Failure Analysis & Engineering Mitigations (`weights/best.pt`)

To evaluate real-world CCTV robustness beyond aggregate validation mAP, we ran [`scripts/analyze_failures.py`](../scripts/analyze_failures.py) using [`weights/best.pt`](../weights/best.pt) (`YOLOv8n`, `conf=0.30`, `imgsz=640`) across five challenging visual degradation scenarios derived from [`samples/sample_construction.mp4`](../samples/sample_construction.mp4).

> All worker counts, class confidences, and screenshots below were directly measured on this codebase.

---

## Summary of Observed Failure Cases

| # | Scenario | Baseline Ground Truth | Model Output (Observed) | Failure Type |
|---|----------|-----------------------|-------------------------|--------------|
| 1 | **Severe Low Light (6% luminance)** | 2 safe workers (helmet + vest) | 2 safe, but conf drops sharply (`Person 0.308`, `Vest 0.333`, `Hardhat 0.360`) | Near-threshold confidence collapse |
| 2 | **Noisy Night CCTV (4% luminance + ISO grain)** | 2 safe workers | **0 workers, 0 PPE boxes detected** | Total false negative (missed workers) |
| 3 | **Distant CCTV / Small Scale (280×158 inside 1280×720)** | 2 safe workers (helmet + vest) | **1 worker**, `Hardhat 0.507`, **false `NO-Safety Vest 0.66`** | Missed person + missed vest + false violation |
| 4 | **25px Horizontal Motion Blur** | 2 workers (1 compliant, 1 no-vest) | **3 workers** (`ID #3` ghost box `0.386`), missed vest on `ID #2` | Duplicate ghost box + smeared vest miss |
| 5 | **Partial Torso Occlusion (site barrier)** | 2 workers occluded below chest | **1 worker (`0.476`)**, triggers **`NO HELMET + NO VEST`** | False `NO VEST` due to hidden torso |

---

## Detailed Case Breakdown

### Case 1 — Low-Light Confidence Collapse (`case1_low_light.jpg`)
![Low light failure](failures/case1_low_light.jpg)
- **Observation:** At 6% scene brightness, `Person` confidence on the second worker dropped to `0.308` (barely above the `0.30` cutoff), `Hardhat` dropped to `0.360`, and `Safety Vest` dropped to `0.333`.
- **Root Cause:** Standard daytime Roboflow PPE datasets under-represent dark/backlit frames, so RGB edges between dark helmets, background steel, and shadows lose contrast.
- **Mitigation:**
  1. Apply lightweight **CLAHE luminance normalization** (on the Y channel in YCrCb) as an optional night-camera pre-processing step.
  2. Fine-tune with stronger `hsv_v` jitter + synthetic gamma/shadow augmentation.
  3. Temporal smoothing (`smoothing_window=5` in [`WorkerTracker`](../ppe_detector/tracker.py)) prevents single-frame flicker at threshold boundaries.

---

### Case 2 — Night Sensor Grain Total Miss (`case5_noisy_night_cctv.jpg`)
![Noisy night CCTV failure](failures/case5_noisy_night_cctv.jpg)
- **Observation:** At 4% luminance with synthetic ISO sensor noise (`σ=14`), the detector emitted **0 workers and 0 PPE detections**.
- **Root Cause:** High-frequency sensor grain dominates early 3×3 convolutional features when signal-to-noise ratio drops, suppressing objectness scores below `0.30`.
- **Mitigation:**
  1. Use IR-illuminated CCTV streams where possible; apply fast `cv2.fastNlMeansDenoising` / bilateral blur only when frame mean luminance `< 35`.
  2. Lower confidence threshold in `config.yaml` (`conf_threshold: 0.22`) paired with ByteTrack confirmation (`track_buffer=30`) to reject random single-frame noise false positives.

---

### Case 3 — Distant Small-Object Scale & False `NO VEST` (`case2_distant_small_ppe.jpg`)
![Distant small PPE failure](failures/case2_distant_small_ppe.jpg)
- **Observation:** When workers occupy a small region (280×158 patch in a 1280×720 frame), the right worker disappears completely (`worker_count=1`), the vest disappears on the left worker, and a **false positive `NO-Safety Vest (0.66)`** appears on top of a real yellow vest.
- **Root Cause:** YOLOv8n's P3/8 stride (`8px` grid cell at `640px` input) downsamples 720p frames to `640×360`—leaving helmets only `~10–15px` tall and losing fine reflective-stripe features on vests.
- **Mitigation:**
  1. Run inference at **`imgsz=960` or `1280`** (or **SAHI tiled inference**) for wide-angle overhead CCTV cameras.
  2. Restrict compliance checks to calibrated **Danger Zone ROIs** ([`SafetyZone`](../ppe_detector/zones.py)) near gates/entries where workers are closer to the camera.

---

### Case 4 — Horizontal Motion Blur & Ghost Worker (`case3_motion_blur.jpg`)
![Motion blur failure](failures/case3_motion_blur.jpg)
- **Observation:** A 25px horizontal blur kernel caused YOLOv8n to split the right worker's blurred silhouette into **two overlapping boxes** (`ID #2` at `0.805` and phantom `ID #3` at `0.386`), triggering spurious `NO HELMET + NO VEST` alerts.
- **Root Cause:** Motion blur smears vertical edges of clothing and background blueprints into ambiguous person-like textures that survive standard NMS when IoU between the partial box and full box is `< 0.45`.
- **Mitigation:**
  1. Enable **ByteTrack** (`tracking.backend: bytetrack` in [`config.yaml`](../config.yaml)) so transient single-frame phantom detections do not confirm persistent track IDs or fire immediate alerts.
  2. Raise camera shutter speed (≥ `1/250s`) for gate/corridor CCTV deployments and apply class-agnostic NMS / stricter `iou_threshold` for `Person` boxes.

---

### Case 5 — Partial Torso Occlusion Behind Machinery (`case4_partial_occlusion.jpg`)
![Partial occlusion failure](failures/case4_partial_occlusion.jpg)
- **Observation:** With the lower 58% of the frame occluded by a barrier, only the head region of one worker is visible (`conf=0.476`). Because `strict_missing_ppe=True` requires a positive `Safety Vest` detection inside the torso zone, the engine flags **`NO VEST`** even though the torso is hidden.
- **Root Cause:** The spatial compliance heuristic cannot distinguish between *"worker has no vest"* and *"worker's torso is occluded by an obstacle"* when `Person` box height is heavily truncated.
- **Mitigation:**
  1. Add a **minimum aspect-ratio / box-height guard** (`h / w >= 1.5`) before enforcing vest compliance so head-only crops only check helmet status (`NO HELMET`), not torso vest!
  2. Set `strict_missing_ppe: false` on heavily cluttered cameras so only explicit negative detections (`NO-Hardhat` / `NO-Safety Vest`) trigger alerts.
