import base64
import csv
import hashlib
import io
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient

import metrology.__main__ as cli
from metrology import api, assets
from metrology.export import csv_text
from metrology.geometry import centroid, pack_mask
from metrology.schema import Animal, Eye, measure

client = TestClient(api.app)


def test_home_manual_tool_and_docs():
    html = client.get("/").text
    assert "<h1>動物眼距量測</h1>" in html
    assert 'class="subtitle">Demo<' in html
    assert "本版只處理貓" in html
    assert 'id="photo-copy" role="group" aria-label="準備量測用圖" hidden' in html
    assert "用縮小副本量測" in html
    assert "眼距複測" in client.get("/check").text
    assert client.get("/docs").status_code == 200
    assert "/api/measure" in client.get("/openapi.json").json()["paths"]
    assert client.get("/api/examples/invalid").status_code == 422
    assert client.get("/api/examples/555705").headers["content-type"] == "image/jpeg"


def test_home_revalidates_and_uses_versioned_assets():
    page = client.get("/")
    assert page.headers["cache-control"] == "no-cache"
    for asset in ("style.css", "viewer.js"):
        path = f"/static/{asset}"
        file = client.get(path)
        assert file.status_code == 200
        version = hashlib.sha256(file.content).hexdigest()[:12]
        assert f'"{path}?v={version}"' in page.text
        assert client.get(f"{path}?v={version}").content == file.content


def test_verified_models_are_required(tmp_path):
    (tmp_path / "yolox.onnx").write_bytes(b"wrong")
    with pytest.raises(RuntimeError, match="yolox"):
        assets.verify(tmp_path)


def test_missing_models_fail_cleanly(monkeypatch):
    def unavailable():
        raise RuntimeError("missing")
    monkeypatch.setattr(api, "models", unavailable)
    assert client.post("/api/measure", files={"file": ("a.png", b"abc")}).status_code == 503


def test_busy_oversize_and_bad_inputs(monkeypatch):
    monkeypatch.setattr(api, "models", lambda: None)
    assert client.post("/api/measure").status_code == 422
    assert client.post("/api/measure", files={"file": ("x.jpg", b"abc")}).status_code == 422
    assert client.post("/api/measure", files={"file": ("x.png", b"x" * (api.MAX_BYTES+1))}).status_code == 413
    with api._slot:
        r = client.post("/api/measure", files={"file": ("x.png", b"x")})
        assert r.status_code == 429 and "retry-after" in r.headers


def test_cli_removes_only_stale_generated_masks(tmp_path, monkeypatch):
    mask = np.zeros((60, 80), np.uint8)
    mask[25:32, 4:9] = 1
    segment = pack_mask(mask, 0.9)
    right = Eye(seed=(6.5, 28), peak=1.2, segmentation=segment, center=centroid(mask))
    left = Eye(seed=(19, 28), peak=1.2, reason="unreliable_eye_mask")
    animal = Animal(id="A", detection_box=(1,1,35,48), confidence=0.97, body=segment, right=right, left=left)
    image = np.zeros((60, 80, 3), np.uint8)
    result = measure([animal], "abc", (80,60))
    rows = list(csv.DictReader(io.StringIO(csv_text(result))))
    assert rows[0]["distance_px"] == "" and rows[0]["x1"] == "6.000000"
    monkeypatch.setattr(cli, "Models", lambda: None)
    monkeypatch.setattr(cli, "analyze", lambda *args, **kwargs: (image, result))
    src = tmp_path / "input.png"
    src.write_bytes(base64.b64decode(segment.mask_png))
    monkeypatch.setattr(sys, "argv", ["metrology", str(src), "-o", str(tmp_path / "dest")])
    cli.main()
    folder = tmp_path / "dest" / "single"
    assert (folder / "A-right.png").exists()
    (folder / "B-body.png").write_bytes(b"not generated")
    result = measure([], "def", (80,60))
    cli.main()
    assert not (folder / "A-right.png").exists()
    assert not (folder / "A-body.png").exists()
    assert (folder / "B-body.png").read_bytes() == b"not generated"


def test_manifest_rejects_duplicates_and_relative_paths(tmp_path):
    manifest = tmp_path / "cases.csv"
    for lines in ("../bad,image.jpg\n", "x,a.png\nx,b.png\n", ""):
        manifest.write_text("case_id,image\n"+lines, encoding="utf-8")
        with pytest.raises(ValueError):
            list(cli.cases(manifest))
