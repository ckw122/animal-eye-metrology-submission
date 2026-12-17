"""Run the detector once and reuse one SAM embedding per image or face crop."""
from __future__ import annotations

import hashlib
from itertools import combinations
from string import ascii_uppercase

import cv2
import numpy as np

from .geometry import centroid, face_check, iou, load_image, pack_mask, pixels, share_eye_support, valid_eye
from .models import Models
from .schema import Animal, Eye, Report, measure


def clean(mask: np.ndarray) -> np.ndarray:
    """Ignore isolated specks smaller than 1% of the largest foreground component."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    areas = stats[:, cv2.CC_STAT_AREA].copy()
    areas[0] = 0
    return areas[labels] >= max(1.0, areas.max() * 0.01)


def segment_body(models, embedding, shape, box, points, mode):
    x0, y0, x1, y1 = np.rint(box).astype(int)
    area = (x1 - x0 + 1) * (y1 - y0 + 1)

    def candidates(ranked, foreground=None):
        for index, (mask, score) in enumerate(models.segments(embedding, shape, box, ranked=ranked, foreground=foreground)):
            if score < 0.5:
                continue
            if mode == "refined":
                mask = clean(mask)
            inside = np.count_nonzero(mask[y0 : y1 + 1, x0 : x1 + 1])
            if inside >= 0.12 * area and inside >= 0.8 * np.count_nonzero(mask):
                yield mask, score, index

    # Box-only ONNX first-valid and highest-score modes remain reproducible baselines.
    masks = list(candidates(mode == "ranked"))
    if not masks:
        return None, None
    mask, score, token = masks[0]
    if mode == "refined":
        if token != 0:
            # Prefer a cleaner alternative when the first proposal has low confidence.
            plausible = [(m, s) for m, s, _ in masks if not face_check(points, m)]
            if plausible:
                mask, score = max(plausible, key=lambda item: item[1])
        if face_check(points, mask) == "landmark_outside_body":
            # A strongly occluded body may exclude the face. Reuse the same embedding,
            # add the eye midpoint as a positive prompt, and require all checks again.
            midpoint = points[:2, :2].mean(axis=0)
            for proposed, quality, _ in candidates(False, midpoint):
                if not face_check(points, proposed):
                    mask, score = proposed, quality
                    break
    return mask, pack_mask(mask, score)


def segment_eye(models, embedding, offset, shape, body, eye: Eye, gap: float):
    seed = np.asarray(eye.seed)
    local = seed - offset
    radius = np.array([0.26, 0.20]) * gap
    box = np.r_[local - radius, local + radius]
    if min(box[:2]) < 0 or box[2] >= shape[1] or box[3] >= shape[0]:
        eye.reason = "eye_crop_truncated"
        return
    x, y = offset
    u, v = np.rint(local).astype(int)
    for mask, score in models.segments(embedding, shape, box):
        if score < 0.70 or not mask[v, u]:
            continue
        # The positive component must contain the seed; ignore remote speckles.
        _, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
        eye_mask = np.zeros_like(body, dtype=bool)
        eye_mask[y : y + shape[0], x : x + shape[1]] = labels == labels[v, u]
        if valid_eye(eye_mask, seed, gap, body):
            eye.segmentation = pack_mask(eye_mask, score)
            eye.center = centroid(eye_mask)
            return
    eye.reason = "unreliable_eye_mask"


def abstain(animal: Animal, reason: str) -> None:
    for eye in (animal.left, animal.right):
        eye.segmentation = eye.center = None
        eye.reason = reason


def conflicting_right_eyes(animals: list[Animal]) -> set[tuple[str, str]]:
    eyes = [(animal.id, animal.right.center, pixels(animal.right.segmentation))
            for animal in animals
            if animal.right.center is not None and animal.right.segmentation is not None]
    return {(a, b) for (a, ac, am), (b, bc, bm) in combinations(eyes, 2)
            if share_eye_support(am, bm, ac, bc)}


def analyze(raw: bytes, models: Models, *, mode: str = "refined") -> tuple[np.ndarray, Report]:
    rgb = load_image(raw)
    h, w = rgb.shape[:2]
    detections = models.detect(rgb, recover=mode == "refined")
    if len(detections) > 8:
        raise ValueError("偵測超過 8 隻貓，請先裁切感興趣的區域。")
    animals = []
    full = models.encode(rgb) if detections else None
    bodies = []
    for name, (box, confidence) in zip(ascii_uppercase, detections):
        points = models.landmarks(rgb, box)
        body, region = segment_body(models, full, rgb.shape, box, points, mode)
        bodies.append(body)
        left, right = [Eye(seed=tuple(p[:2]), peak=float(p[2])) for p in points[:2]]
        a = Animal(id=name, detection_box=tuple(box), confidence=confidence, body=region,
                   left=left, right=right)
        animals.append(a)
        problem = "unreliable_body" if body is None else face_check(points, body)
        if problem:
            abstain(a, problem)
            continue
        gap = float(np.linalg.norm(points[0, :2] - points[1, :2]))
        midpoint = points[:2, :2].mean(axis=0)
        offset = np.maximum(np.rint(midpoint - 1.35 * gap).astype(int), 0)
        x, y = offset
        side = round(2.7 * gap)
        face = rgb[y : y + side, x : x + side]
        embedding = models.encode(face)
        for eye in (a.right, a.left):
            segment_eye(models, embedding, offset, face.shape, body, eye, gap)
        if a.right.segmentation and a.left.segmentation:
            if np.any(pixels(a.right.segmentation) & pixels(a.left.segmentation)):
                abstain(a, "overlapping_eyes")
            elif a.right.center[0] >= a.left.center[0]:
                abstain(a, "ambiguous_sides")

    # Detections can overlap even after box NMS. Do not measure the same cat twice.
    for j, b in enumerate(bodies):
        for i, other in enumerate(bodies[:j]):
            if b is not None and other is not None and iou(b, other) > 0.65:
                abstain(animals[i], "ambiguous_instance")
                abstain(animals[j], "ambiguous_instance")
    return rgb, measure(animals, hashlib.sha256(raw).hexdigest(), (w, h),
                        shared_right_eyes=conflicting_right_eyes(animals))
