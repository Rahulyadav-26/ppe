"""Generate empirical failure-mode test frames and observed metrics for docs/failures.md."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ppe_detector.config import DEFAULT_SAMPLE_VIDEO, DEFAULT_WEIGHTS_PATH, DetectorConfig, PROJECT_ROOT
from ppe_detector.engine import PPEDetector


def main() -> None:
    out_dir = PROJECT_ROOT / "docs" / "failures"
    out_dir.mkdir(parents=True, exist_ok=True)

    detector = PPEDetector(DetectorConfig(weights_path=DEFAULT_WEIGHTS_PATH))
    cap = cv2.VideoCapture(str(DEFAULT_SAMPLE_VIDEO))
    cap.set(cv2.CAP_PROP_POS_MSEC, 1500)
    ok1, frame_safe = cap.read()
    cap.set(cv2.CAP_PROP_POS_MSEC, 5000)
    ok2, frame_mixed = cap.read()
    cap.set(cv2.CAP_PROP_POS_MSEC, 9000)
    ok3, frame_viol = cap.read()
    cap.release()
    assert ok1 and ok2 and ok3

    cases: list[tuple[str, np.ndarray, str]] = []

    # Case 1: Severe Low-Light / Night CCTV (6% luminance)
    low_light = np.clip(frame_safe.astype(np.float32) * 0.06, 0, 255).astype(np.uint8)
    cases.append(("case1_low_light.jpg", low_light, "Night / Severe Low-Light CCTV (6% luminance)"))

    # Case 2: Distant Small Workers (downscaled to 22% inside 1280x720 canvas)
    canvas_dist = np.full_like(frame_safe, 32)
    small = cv2.resize(frame_safe, (280, 158))
    canvas_dist[280:438, 500:780] = small
    cases.append(("case2_distant_small_ppe.jpg", canvas_dist, "Distant camera / tiny helmet & vest (<18px tall)"))

    # Case 3: Heavy Horizontal Motion Blur (fast moving worker / shutter smear)
    k = np.zeros((1, 25), dtype=np.float32)
    k[0, :] = 1.0 / 25.0
    blurred = cv2.filter2D(frame_mixed, -1, k)
    cases.append(("case3_motion_blur.jpg", blurred, "CCTV shutter motion blur (25px horizontal kernel)"))

    # Case 4: Partial Occlusion (lower torso / vest obscured by site barrier)
    occluded = frame_viol.copy()
    h, w = occluded.shape[:2]
    cv2.rectangle(occluded, (0, int(h * 0.42)), (w, h), (45, 48, 55), -1)
    cases.append(("case4_partial_occlusion.jpg", occluded, "Partial torso occlusion by machinery/barrier"))

    # Case 5: Noisy Night CCTV Sensor (4% luminance + Gaussian sensor noise)
    rng = np.random.default_rng(42)
    noisy_night = frame_safe.astype(np.float32) * 0.04 + rng.normal(0, 14.0, frame_safe.shape)
    noisy_night = np.clip(noisy_night, 0, 255).astype(np.uint8)
    cases.append(("case5_noisy_night_cctv.jpg", noisy_night, "Noisy night CCTV (4% luminance + ISO grain)"))

    report = []
    for fname, img, desc in cases:
        ann, analysis = detector.analyze_frame(img, annotate=True)
        cv2.imwrite(str(out_dir / fname), ann, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        report.append(
            {
                "file": fname,
                "scenario": desc,
                "worker_count": analysis.worker_count,
                "compliant_count": analysis.compliant_count,
                "violation_count": analysis.violation_count,
                "no_helmet_count": analysis.no_helmet_count,
                "no_vest_count": analysis.no_vest_count,
                "ppe_boxes": [(d.raw_label, round(d.confidence, 3)) for d in analysis.ppe_detections],
                "workers": [
                    {
                        "conf": round(p.confidence, 3),
                        "has_helmet": p.has_helmet,
                        "has_vest": p.has_vest,
                        "alerts": p.alerts,
                    }
                    for p in analysis.persons
                ],
            }
        )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
