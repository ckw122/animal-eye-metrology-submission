"""Keep the bundled examples and the opt-in extension separate."""
import csv
import json

import pytest
from fastapi.testclient import TestClient

from metrology.api import app
from metrology.assets import BASE, sha256
from tools.fetch_optional import DIGEST, fetch


def test_bundled_manifest():
    client = TestClient(app)
    root = BASE / "samples"
    with (root / "offline.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with (root / "cases.csv").open(encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))
    assert len(all_rows) == 5 and len(rows) == 4
    assert rows == [r for r in all_rows if r["case_id"] != "115378"]
    for row in all_rows:
        key = row["case_id"]
        meta = json.loads((root / key / "reference.json").read_text(encoding="utf-8"))
        assert meta["split"] == row["split"]
        assert meta["image_id"] == int(key)
        assert len(meta["animals"]) == 2
        response = client.get("/api/examples/" + key)
        if key == "115378":
            assert response.status_code == 422
            assert meta["sha256"] == DIGEST
        else:
            assert response.content == (root / row["image"]).read_bytes()
            assert sha256(root / row["image"]) == meta["sha256"]


def test_optional_image_is_not_overwritten(tmp_path):
    dest = tmp_path / "image.jpg"
    dest.write_bytes(b"personal file")
    with pytest.raises(ValueError, match="Existing image"):
        fetch(dest)
    assert dest.read_bytes() == b"personal file"
