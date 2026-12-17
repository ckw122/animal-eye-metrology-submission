"""Download the optional COCO image directly from COCO's public image bucket."""
import tempfile
import urllib.request
from pathlib import Path

from metrology.assets import BASE, sha256

URL = "https://s3.amazonaws.com/images.cocodataset.org/train2017/000000115378.jpg"
DIGEST = "cc75d70eded02ceef36ddfdc3f5ddb6dfa9966554956519e25a70448bd391d70"


def fetch(dest: Path) -> None:
    if dest.is_file():
        if sha256(dest) == DIGEST:
            print(f"verified  {dest.name}")
            return
        raise ValueError("Existing image has a different checksum. Move it before retrying.")
    with tempfile.TemporaryDirectory(dir=dest.parent) as directory:
        pending = Path(directory) / "image.jpg"
        with urllib.request.urlopen(URL, timeout=90) as response:
            pending.write_bytes(response.read(8 * 1024 * 1024 + 1))
        if sha256(pending) != DIGEST:
            raise ValueError("COCO image checksum mismatch")
        pending.replace(dest)
        print(f"verified  {dest.name}")


if __name__ == "__main__":
    try:
        fetch(BASE / "samples" / "115378" / "image.jpg")
    except (OSError, ValueError) as exc:
        raise SystemExit(f"{exc}. Use samples/offline.csv to run the four bundled examples.") from exc
