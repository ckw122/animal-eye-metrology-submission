"""Local review endpoint. No database, no accounts and no saved uploads."""
from __future__ import annotations

import logging
import threading
from functools import lru_cache
from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .assets import BASE, verify
from .export import csv_text, overlay
from .geometry import MAX_BYTES
from .models import Models
from .pipeline import analyze
from .schema import Response

WEB = BASE / "metrology" / "web"
app = FastAPI(title="Animal eye metrology", version="1.0",
              description="Unmirrored, near-frontal cats. Distances are measured in image pixels.")
app.add_middleware(GZipMiddleware, minimum_size=64 * 1024, compresslevel=1)
app.mount("/static", StaticFiles(directory=WEB), name="static")
_slot = threading.BoundedSemaphore(1)


@lru_cache(maxsize=1)
def models() -> Models:
    return Models()


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/check", include_in_schema=False)
def check():
    return FileResponse(BASE / "tools" / "check_points.html")


@app.get("/health")
def health():
    """Check model file integrity. This is not a claim that inference has run."""
    try:
        verify()
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
    return {"weights": "verified", "device": "cpu"}


@app.get("/api/examples/{image_id}", response_class=FileResponse,
         responses={200: {"content": {"image/jpeg": {}}}})
def sample(image_id: Literal["555705", "333772", "39769", "186483", "559366"]):
    """Original, unannotated COCO image."""
    return FileResponse(BASE / "samples" / image_id / "image.jpg", media_type="image/jpeg")


@app.post("/api/measure", response_model=Response,
          responses={413: {"description": "Over 16 MiB"}, 422: {"description": "Invalid image"},
                     429: {"description": "CPU busy"}, 503: {"description": "Model unavailable"}})
def run(file: UploadFile = File(..., description="Static JPEG or PNG, up to 16 MiB, 32–4096 px per edge, at most 13,000,000 pixels")):
    """Return all valid distances, reasons for abstention, full-size masks, overlay and CSV."""
    if not _slot.acquire(blocking=False):
        raise HTTPException(429, "目前正在量測另一張圖，請稍後再試。", headers={"Retry-After": "5"})
    try:
        raw = file.file.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise HTTPException(413, "圖片超過 16 MiB。")
        try:
            engine = models()
        except Exception as exc:
            logging.exception("Cannot load models")
            raise HTTPException(503, "模型尚未就緒，請先執行 python -m metrology.assets。") from exc
        try:
            rgb, result = analyze(raw, engine)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return Response(**result.model_dump(), overlay_png=overlay(rgb, result), csv=csv_text(result))
    finally:
        _slot.release()
