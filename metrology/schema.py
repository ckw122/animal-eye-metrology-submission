"""JSON types shared by the API, CLI and offline evaluator."""
from __future__ import annotations

from itertools import combinations
from math import dist
from typing import Literal

from pydantic import BaseModel, Field

Point = tuple[float, float]
Box = tuple[int, int, int, int]


class Mask(BaseModel):
    box: Box = Field(description="x0,y0,x1,y1; both endpoint pixels included")
    area_px: int
    score: float = Field(description="SAM's ranking score, not measured IoU")
    mask_png: str = Field(description="Base64 of full-resolution 0/255 grayscale PNG")


class Eye(BaseModel):
    seed: Point = Field(description="Raw RTMPose prediction, NOT a measured eye center")
    peak: float = Field(description="Minimum of two SimCC peaks, not a probability")
    center: Point | None = None
    segmentation: Mask | None = None
    reason: str | None = None


class Animal(BaseModel):
    id: str
    detection_box: tuple[float, float, float, float]
    confidence: float
    body: Mask | None
    right: Eye
    left: Eye
    ipd_px: float | None = Field(default=None, description="Visible-eye centroid separation, not pupil distance")


class Pair(BaseModel):
    a: str
    b: str
    right_eye_px: float | None


class Report(BaseModel):
    sha256: str
    width: int
    height: int
    unit: Literal["px"] = "px"
    status: Literal["ok", "partial", "not_measurable"]
    warnings: list[str]
    animals: list[Animal]
    pairs: list[Pair]


class Response(Report):
    overlay_png: str = Field(description="Base64 PNG with per-instance contours and measurements")
    csv: str = Field(description="UTF-8 CSV text; an empty distance means not measurable")


def distance(a: Point | None, b: Point | None) -> float | None:
    """A missing endpoint is not zero. Keep floating precision until presentation."""
    return dist(a, b) if a is not None and b is not None else None


def shared_right_eye_warning(a: str, b: str) -> str:
    return f"shared_right_eye:{a}:{b}"


def measure(animals: list[Animal], sha256: str, size: tuple[int, int], *,
            shared_right_eyes: set[tuple[str, str]] | None = None) -> Report:
    for a in animals:
        a.ipd_px = distance(a.right.center, a.left.center)
    pairs = []
    warnings = []
    blocked = shared_right_eyes or set()
    for a, b in combinations(animals, 2):
        if (a.id, b.id) in blocked:
            warnings.append(shared_right_eye_warning(a.id, b.id))
            value = None
        else:
            value = distance(a.right.center, b.right.center)
        pairs.append(Pair(a=a.id, b=b.id, right_eye_px=value))
    if len(animals) < 2:
        warnings.append("fewer_than_two_cats")
    if any(a.ipd_px is None for a in animals):
        warnings.append("incomplete_eye_pair")
    has_result = any(a.ipd_px is not None for a in animals) or any(
        p.right_eye_px is not None for p in pairs
    )
    status = ("partial" if warnings else "ok") if has_result else "not_measurable"
    return Report(sha256=sha256, width=size[0], height=size[1], status=status,
                  warnings=warnings, animals=animals, pairs=pairs)
