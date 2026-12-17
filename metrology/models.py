"""CPU inference adapters. No annotations or sample-specific coordinates enter here."""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from .assets import MODEL_DIR, verify


class Models:
    def __init__(self, directory: Path = MODEL_DIR):
        verify(directory)
        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, min(8, int(os.getenv("ORT_THREADS", "3"))))
        options.inter_op_num_threads = 1

        def load(name: str) -> ort.InferenceSession:
            return ort.InferenceSession(str(directory / f"{name}.onnx"), options,
                                        providers=["CPUExecutionProvider"])

        self.detector = load("yolox")
        self.pose = load("animal")
        self.encoder = load("encoder")
        self.decoder = load("decoder")

    def detect(self, rgb: np.ndarray, *, recover=True) -> list[tuple[np.ndarray, float]]:
        """Check weak isolated proposals against an independent crop before admitting them."""
        proposals = self._proposals(rgb)
        accepted = [(box, confidence) for box, confidence in proposals if confidence > 0.40]
        if not recover or len(accepted) != 1:
            return accepted
        width = rgb.shape[1]
        for box, score in proposals:
            if score > 0.40 or score < 0.20:
                continue
            # A 60%-width tile puts a peripheral candidate in a different context.
            start = 0 if box[0] + box[2] < width else int(0.4 * width)
            tile = rgb[:, start : start + round(0.6 * width)]
            for part, local_score in self._proposals(tile):
                full = part + np.array([start, 0, start, 0])
                if local_score >= 0.60 and box_iou(box, full) >= 0.50:
                    accepted.append((box, score))  # retain the original score and coordinates
                    break
        return sorted(accepted, key=lambda det: tuple(det[0][:2] + det[0][2:]))

    def _proposals(self, rgb: np.ndarray) -> list[tuple[np.ndarray, float]]:
        """YOLOX-S 640, top-left letterbox, BGR in [0,255]; COCO class index 15 = cat."""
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
        output[:, :2] -= output[:, 2:4] / 2  # cx,cy,w,h -> x,y,w,h
        classes = output[:, 5:].argmax(axis=1)
        scores = output[:, 4] * output[:, 5:].max(axis=1)
        candidates = np.flatnonzero((classes == 15) & (scores > 0.20))
        if not candidates.size:
            return []
        keep = cv2.dnn.NMSBoxes(output[candidates, :4].tolist(), scores[candidates].tolist(), 0.20, 0.50)
        detections = []
        for j in candidates[keep]:
            row = output[j]
            box = np.clip(np.r_[row[:2], row[:2] + row[2:4]], 0, [w-1, h-1, w-1, h-1])
            if min(box[2:] - box[:2]) >= 2:
                detections.append((box, float(scores[j])))
        return sorted(detections, key=lambda det: tuple(det[0][:2] + det[0][2:]))

    def landmarks(self, rgb: np.ndarray, box: np.ndarray) -> np.ndarray:
        """Decode only AP-10K eye indices 0 (anatomical left) and 1 (right)."""
        center = (box[:2] + box[2:]) / 2
        side = 1.25 * max(box[2:] - box[:2])
        s = 256 / side
        transform = np.array([[s, 0, 128 - center[0] * s], [0, s, 128 - center[1] * s]])
        crop = cv2.warpAffine(rgb, transform, (256, 256))
        norm = (crop - [123.675, 116.28, 103.53]) / [58.395, 57.12, 57.375]
        x, y = self.pose.run(None, {"input": tensor(norm)})
        # SimCC has two bins per pixel on each 256-pixel axis.
        x_eye, y_eye = x[0, :2], y[0, :2]
        xy = np.stack([x_eye.argmax(axis=1), y_eye.argmax(axis=1)], axis=1)
        xy = xy * side / 512 + center - side / 2
        peak = np.minimum(x_eye.max(axis=1), y_eye.max(axis=1))
        return np.c_[xy, peak]

    def encode(self, rgb: np.ndarray) -> np.ndarray:
        return self.encoder.run(None, {"batched_images": tensor(rgb) / 255.0})[0]

    def segments(self, embedding, shape, box, *, ranked=True, foreground=None):
        """Decode binary masks in the original frame of this embedding."""
        coords = np.asarray(box, np.float32).reshape(2, 2)
        labels = [2, 3]
        if foreground is not None:
            coords = np.vstack([coords, np.asarray(foreground, np.float32).reshape(-1, 2)])
            labels.extend([1] * (len(coords) - 2))
        inputs = {
            "image_embeddings": embedding,
            "batched_point_coords": coords[None, None],
            "batched_point_labels": np.array([[labels]], np.float32),
            "orig_im_size": np.array(shape[:2], dtype=np.int64),
        }
        logits, scores = self.decoder.run(["output_masks", "iou_predictions"], inputs)
        order = np.argsort(-scores[0, 0]) if ranked else range(scores.shape[2])
        for i in order:
            yield logits[0, 0, i] > 0, float(scores[0, 0, i])


def tensor(image: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(image.transpose(2, 0, 1)[None], dtype=np.float32)


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    shared = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    intersection = np.prod(shared)
    return float(intersection / (np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - intersection))
