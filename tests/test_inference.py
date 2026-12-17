"""Test the public endpoint, not an archived or mocked response."""
import base64
import csv
import io
import math

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from metrology.api import app
from metrology.assets import BASE
from metrology.geometry import centroid, pixels
from metrology.schema import Response
from tools.evaluate import per_case

pytestmark = pytest.mark.inference
client = TestClient(app)


def predict(key):
    original = client.get("/api/examples/" + key)
    assert original.status_code == 200
    response = client.post("/api/measure", files={"file": ("arbitrary-name.jpg", original.content, "image/jpeg")})
    assert response.status_code == 200, response.text[:250]
    return Response.model_validate(response.json())


def test_demo_end_to_end():
    assert client.get("/health").status_code == 200
    report = predict("555705")
    assert report.status == "ok" and len(report.animals) == 2 and len(report.pairs) == 1
    overlay = cv2.imdecode(np.frombuffer(base64.b64decode(report.overlay_png), np.uint8), cv2.IMREAD_COLOR)
    assert overlay.shape == (371, 640, 3)
    a, b = report.animals
    for animal in (a, b):
        body = pixels(animal.body)
        assert body.shape == overlay.shape[:2]
        assert animal.right.center[0] < animal.left.center[0]
        for eye in (animal.left, animal.right):
            mask = pixels(eye.segmentation)
            assert eye.center == pytest.approx(centroid(mask), abs=1e-8)
            assert mask.sum() == eye.segmentation.area_px
            assert (mask & body).sum() >= 0.9 * mask.sum()
        assert animal.ipd_px == pytest.approx(math.dist(animal.right.center, animal.left.center))
    assert report.pairs[0].right_eye_px == pytest.approx(math.dist(a.right.center, b.right.center))
    rows = list(csv.DictReader(io.StringIO(report.csv)))
    assert [float(r["distance_px"]) for r in rows] == pytest.approx(
        [a.ipd_px, b.ipd_px, report.pairs[0].right_eye_px], abs=1e-6)
    scored = per_case(BASE / "samples" / "555705", report)
    assert all(d["absolute_error_px"] < 3 for d in scored["measurements"])
    assert all(eye["iou"] > 0.55 for eye in scored["eyes"])
    assert all(body["iou"] > 0.65 for body in scored["bodies"])


def test_eyes_not_visible():
    report = predict("39769")
    assert len(report.animals) == 2 and report.status == "not_measurable"
    assert all(a.ipd_px is None for a in report.animals)
    assert report.pairs[0].right_eye_px is None
    rows = list(csv.DictReader(io.StringIO(report.csv)))
    assert all(row["distance_px"] == "" and row["reason"] for row in rows)


def test_empty_frame_has_no_fake_instances():
    _, png = cv2.imencode(".png", np.zeros((128, 128, 3), np.uint8))
    res = client.post("/api/measure", files={"file": ("555705.png", png.tobytes(), "image/png")})
    assert res.status_code == 200
    result = res.json()
    assert result["animals"] == result["pairs"] == []
    assert result["status"] == "not_measurable"

@pytest.mark.parametrize("case,status,within", [
    ("333772", "not_measurable", [None]),
    ("186483", "partial", [35.6998587819, None]),
])
def test_other_bundled_photo_abstention(case, status, within):
    report = predict(case)
    assert report.status == status
    assert len(report.animals) == len(within)
    for animal, expected in zip(report.animals, within):
        if expected is None:
            assert animal.ipd_px is None
        else:
            assert animal.ipd_px == pytest.approx(expected, abs=1e-4)
    assert all(p.right_eye_px is None for p in report.pairs)
    overlay = cv2.imdecode(np.frombuffer(base64.b64decode(report.overlay_png), np.uint8), cv2.IMREAD_COLOR)
    assert overlay.shape[:2] == (report.height, report.width)
    rows = list(csv.DictReader(io.StringIO(report.csv)))
    assert sum(bool(row["distance_px"]) for row in rows) == sum(x is not None for x in within)


def test_desk_cat_demo_end_to_end():
    # This additional demo is not part of the labelled validation dataset.
    img = client.get("/api/examples/559366")
    assert img.status_code == 200
    assert img.content == (BASE / "samples" / "559366" / "image.jpg").read_bytes()
    assert "書桌上的雙貓" in client.get("/").text
    assert "jasongrote/78234543" in client.get("/static/viewer.js").text
    report = predict("559366")
    assert report.status == "ok"
    assert len(report.animals) == 2 and len(report.pairs) == 1
    assert all(a.body and a.right.segmentation and a.left.segmentation for a in report.animals)
    ordered = [*(a.ipd_px for a in report.animals), report.pairs[0].right_eye_px]
    assert ordered == pytest.approx([29.68, 22.66, 139.89], abs=0.02)


def test_gzip_and_identity_return_the_same_measurement():
    photo = (BASE / "samples" / "555705" / "image.jpg").read_bytes()
    files = {"file": ("cats.jpg", photo, "image/jpeg")}
    plain = client.post("/api/measure", files=files, headers={"Accept-Encoding": "identity"})
    zipped = client.post("/api/measure", files=files, headers={"Accept-Encoding": "gzip"})
    assert plain.status_code == zipped.status_code == 200
    assert "content-encoding" not in plain.headers
    assert zipped.headers["content-encoding"] == "gzip"
    assert int(zipped.headers["content-length"]) < len(plain.content)
    # TestClient decompresses the HTTP body before exposing its bytes.
    assert zipped.content == plain.content
    assert Response.model_validate_json(zipped.content).status == "ok"
