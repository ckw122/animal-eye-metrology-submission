"""Separate CPU probe. Does not change the app endpoint or become the submission default."""
from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

# Run with: python tools/mixed_species_demo.py ...
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from metrology.assets import MODEL_DIR
from metrology.export import csv_text, overlay
from metrology.geometry import MAX_BYTES
from metrology.pipeline import analyze, conflicting_right_eyes
from metrology.schema import measure


from metrology.models import Models, tensor


# Index order used by the shipped YOLOX COCO model (not COCO category IDs).
SPECIES = dict(enumerate(('bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
                          'elephant', 'bear', 'zebra', 'giraffe'), start=14))


class MixedModels(Models):
    def detect(self, rgb: np.ndarray, *, recover=True):
        """Decode all animal classes from the same full-image inference."""
        h, w = rgb.shape[:2]
        ratio = 640 / max(w, h)
        nw, nh = max(1, int(w * ratio)), max(1, int(h * ratio))
        canvas = np.full((640, 640, 3), 114, np.uint8)
        canvas[:nh, :nw] = cv2.resize(rgb[:, :, ::-1], (nw, nh))
        output = self.detector.run(None, {"images": tensor(canvas)})[0][0]
        start = 0
        for stride in (8, 16, 32):
            n = 640 // stride
            grid = np.mgrid[:n, :n][::-1].transpose(1, 2, 0).reshape(-1, 2)
            level = output[start : start + n * n]
            level[:, :2] = (level[:, :2] + grid) * (stride / ratio)
            level[:, 2:4] = np.exp(level[:, 2:4]) * (stride / ratio)
            start += n * n
        output[:, :2] -= output[:, 2:4] / 2
        classes = output[:, 5:].argmax(axis=1)
        scores = output[:, 4] * output[:, 5:].max(axis=1)
        found = []
        for label in SPECIES:
            rows = np.flatnonzero((classes == label) & (scores > .40))
            if not len(rows):
                continue
            keep = cv2.dnn.NMSBoxes(output[rows, :4].tolist(), scores[rows].tolist(), .40, .50)
            for j in rows[keep]:
                row = output[j]
                box = np.clip(np.r_[row[:2], row[:2]+row[2:4]], 0, [w-1, h-1, w-1, h-1])
                if min(box[2:] - box[:2]) >= 2:
                    found.append((box, float(scores[j]), SPECIES[label]))
        self.detections = sorted(found, key=lambda row: (*tuple(row[0][:2]+row[0][2:]), row[2]))
        if len(self.detections) > 8:
            raise ValueError("研究版只處理最多 8 個偵測，請用主體更清楚的原圖。")
        self.species_by_box = {tuple(box): label for box, _, label in self.detections}
        return [(box, score) for box, score, _ in self.detections]

    def landmarks(self, rgb, box):
        if self.species_by_box[tuple(box)] == "bird":
            # Existing helper expects a points array when deriving the body mask.
            # Do not infer bird pose with the AP-10K mammal checkpoint; this
            # internal sentinel deliberately fails the pose gate and is never exported.
            return np.zeros((2, 3), dtype=np.float32)
        return super().landmarks(rgb, box)



def summarize(report, labels):
    def show_eye(eye):
        return {
            "reason": eye.reason,
            "mask": eye.segmentation is not None,
            "center": eye.center,
        }

    return {
        "sha256": report.sha256,
        "width": report.width,
        "height": report.height,
        "unit": "px",
        "status": report.status,
        "status_scope": "experimental_candidates_not_independent_accuracy",
        "detected_classes": sorted(set(labels)),
        "animals": [
            dict(id=a.id, species=label,
                 detector_score=round(a.confidence, 6), detection_box=a.detection_box,
                 body_mask=a.body is not None, right=show_eye(a.right), left=show_eye(a.left),
                 candidate_inter_eye_px=a.ipd_px)
            for a, label in zip(report.animals, labels, strict=True)
        ],
        "pairs": [dict(a=p.a, b=p.b, candidate_right_eye_px=p.right_eye_px) for p in report.pairs],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Local JPEG or PNG file (no data leaves this machine)")
    parser.add_argument("-o", "--output", type=Path, required=True, help="New directory for overlay and data")
    parser.add_argument("--sha256", help="Expected SHA-256 of the exact input image")
    parser.add_argument("--models", type=Path, default=MODEL_DIR)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output must be a new directory")
    with args.image.open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    if args.sha256:
        import hashlib
        if hashlib.sha256(raw).hexdigest() != args.sha256:
            parser.error("image SHA-256 does not match")
    model = MixedModels(args.models)
    image, report = analyze(raw, model)
    labels = [label for _, _, label in model.detections]
    for animal, label in zip(report.animals, labels, strict=True):
        if label == "bird":
            for eye in (animal.left, animal.right):
                assert eye.center is None and eye.segmentation is None
                eye.reason = "unsupported_pose_species"
    report = measure(report.animals, report.sha256, (report.width, report.height), shared_right_eyes=conflicting_right_eyes(report.animals))
    info = summarize(report, labels)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "summary.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    (args.output / "overlay.png").write_bytes(base64.b64decode(overlay(image, report)))
    (args.output / "candidate-measurements.csv").write_text(csv_text(report), encoding="utf-8", newline="")
    print(f'{args.image.name}: {report.status}, {len(report.animals)} instances, '
          f'{len(info["detected_classes"])} classes (research candidates only)')


if __name__ == "__main__":
    main()
