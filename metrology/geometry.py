"""Geometry and image I/O. All points are (x, y), all arrays are [y, x]."""
from __future__ import annotations

import base64
import io

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .schema import Mask, Point

MAX_BYTES = 16 * 1024 * 1024
MAX_EDGE = 4096
MAX_PIXELS = 13_000_000


def load_image(raw: bytes) -> np.ndarray:
    if not raw or len(raw) > MAX_BYTES:
        raise ValueError("圖片必須介於 1 byte 與 16 MiB 之間。")
    try:
        with Image.open(io.BytesIO(raw), formats=("JPEG", "PNG")) as im:
            if (min(im.size) < 32 or max(im.size) > MAX_EDGE
                    or im.width * im.height > MAX_PIXELS or getattr(im, "n_frames", 1) != 1):
                raise ValueError("請選單張靜態圖，邊長 32 至 4096 px，總像素不超過 1,300 萬。")
            # Use the displayed orientation throughout. Do not rescale the input.
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            return np.asarray(rgb)
    except (Image.DecompressionBombError, OSError, SyntaxError, UnidentifiedImageError) as exc:
        raise ValueError("無法讀圖，請使用完整的 JPEG 或 PNG。") from exc


def png_base64(array: np.ndarray) -> str:
    success, png = cv2.imencode(".png", array)
    if not success:
        raise RuntimeError("PNG encoding failed")
    return base64.b64encode(png).decode("ascii")


def pixels(data: Mask) -> np.ndarray:
    src = np.frombuffer(base64.b64decode(data.mask_png), dtype=np.uint8)
    return cv2.imdecode(src, cv2.IMREAD_GRAYSCALE) > 0


def centroid(mask: np.ndarray) -> Point:
    y, x = np.nonzero(mask)
    if x.size == 0:
        raise ValueError("An empty mask has no centroid")
    return float(x.mean()), float(y.mean())


def pack_mask(mask: np.ndarray, score: float) -> Mask:
    binary = np.ascontiguousarray(mask != 0, dtype=np.uint8)
    x, y, w, h = cv2.boundingRect(binary)
    if not w:
        raise ValueError("Cannot serialize an empty mask")
    return Mask(box=(x, y, x + w - 1, y + h - 1), area_px=int(binary.sum()),
                score=score, mask_png=png_base64(binary * 255))


def iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.count_nonzero(np.logical_or(a, b))
    if not union:
        raise ValueError("IoU undefined for two empty masks")
    return float(np.count_nonzero(np.logical_and(a, b)) / union)


def face_check(points: np.ndarray, body: np.ndarray) -> str | None:
    """Check anatomical eye order, original-pixel separation and mask coverage."""
    if points.ndim != 2 or points.shape[0] < 2 or points.shape[1] != 3:
        return "weak_pose"
    eyes = points[:2]
    if not np.isfinite(eyes).all() or eyes[:, 2].min() < 0.7:
        return "weak_pose"
    left, right = eyes[:, :2]
    gap = np.linalg.norm(left - right)
    if gap < 18:
        return "face_too_small"
    if left[0] <= right[0] or abs(left[1] - right[1]) > 0.45 * gap:
        return "pose_not_frontal"
    for x, y in np.rint(eyes[:, :2]).astype(int):
        if not (0 <= x < body.shape[1] and 0 <= y < body.shape[0] and body[y, x]):
            return "landmark_outside_body"
    return None


def share_eye_support(a: np.ndarray, b: np.ndarray, ac: Point, bc: Point) -> bool:
    """Both centers land in foreground pixels shared by the two masks."""
    if a.shape != b.shape:
        return False
    h, w = a.shape
    for x, y in np.rint((ac, bc)).astype(int):
        if not (0 <= x < w and 0 <= y < h and a[y, x] and b[y, x]):
            return False
    return True


def valid_eye(mask: np.ndarray, seed: np.ndarray, gap: float, body: np.ndarray) -> bool:
    """Rule out face-sized segments, off-target specks and masks outside the animal."""
    area = np.count_nonzero(mask)
    if not max(12, 0.008 * gap**2) <= area <= 0.23 * gap**2:
        return False
    x, y = np.rint(seed).astype(int)
    if not (0 <= x < mask.shape[1] and 0 <= y < mask.shape[0] and mask[y, x]):
        return False
    if np.count_nonzero(np.logical_and(mask, body)) < 0.9 * area:
        return False
    _, _, w, h = cv2.boundingRect(mask.astype(np.uint8))
    return (0.10 * gap <= w <= 0.69 * gap and 0.07 * gap <= h <= 0.56 * gap
            and 0.55 <= w / h <= 4 and np.linalg.norm(seed - centroid(mask)) <= 0.20 * gap)
