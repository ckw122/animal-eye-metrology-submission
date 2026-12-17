"""Fetch published model files without executing code from a model repository."""
from __future__ import annotations

import hashlib
import tempfile
import urllib.request
import zipfile
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
MODEL_DIR = BASE / "models"
SAM = "https://raw.githubusercontent.com/yformer/EfficientSAM/main/weights/"
# local name: (download URL, SHA-256 of the ONNX file)
MODELS = {
    "yolox": (
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
        "models/object_detection_yolox/object_detection_yolox_2022nov.onnx",
        "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063",
    ),
    "animal": (
        "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
        "rtmpose-m_simcc-ap10k_pt-aic-coco_210e-256x256-7a041aa1_20230206.zip",
        "1cfd1c86e0d9e5d5f95178bcd95ee9a4e8386a624cd3c57519f27ff58cac7f28",
    ),
    "encoder": (
        SAM + "efficient_sam_vitt_encoder.onnx",
        "84ed466ffcc5c1f8d08409bc34a23bb364ab2c15e402cb12d4335a42be0e0951",
    ),
    "decoder": (
        SAM + "efficient_sam_vitt_decoder.onnx",
        "a62f8fa5ea080447c0689418d69e58f1e83e0b7adf9c142e2bd9bcc8045c0b11",
    ),
}
POSE_ZIP_SHA = "2d75445331cf2f21d6e164430f96ffa765cd874872965ae1736932dda03987f0"


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(directory: Path = MODEL_DIR) -> None:
    for name, (_, expected) in MODELS.items():
        path = directory / f"{name}.onnx"
        if not path.is_file() or sha256(path) != expected:
            raise RuntimeError(f"Missing or invalid {path.name}. Run: python -m metrology.assets")


def fetch(directory: Path = MODEL_DIR) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in MODELS.items():
        path = directory / f"{name}.onnx"
        if path.is_file() and sha256(path) == expected:
            print(f"verified  {path.name}")
            continue
        print(f"fetching  {path.name}", flush=True)
        with tempfile.TemporaryDirectory(dir=directory) as temp:
            raw = Path(temp) / "download"
            with urllib.request.urlopen(url, timeout=150) as response, raw.open("wb") as f:
                while block := response.read(1024 * 1024):
                    f.write(block)
                    if f.tell() > 70_000_000:
                        raise ValueError("Unexpected model size")
            if name == "animal":
                if sha256(raw) != POSE_ZIP_SHA:
                    raise ValueError("Unexpected RTMPose archive checksum")
                with zipfile.ZipFile(raw) as zf:
                    (member,) = [x for x in zf.namelist() if x.endswith("/end2end.onnx")]
                    path_in_temp = Path(temp) / path.name
                    path_in_temp.write_bytes(zf.read(member))
            else:
                path_in_temp = raw
            if sha256(path_in_temp) != expected:
                raise ValueError(f"Checksum mismatch: {path.name}")
            path_in_temp.replace(path)
    verify(directory)


if __name__ == "__main__":
    fetch()
