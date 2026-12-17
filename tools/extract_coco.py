"""Select the example images' official COCO instance records, excluding eye labels."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VAL_SHA = "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f"
TRAIN_SHA = "610fce4944abdeb15354cc765333805529359d12d88f2f711393ca586901d01d"


def extract(path: Path) -> None:
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest == VAL_SHA:
        keys = (555705, 333772, 39769)
    elif digest == TRAIN_SHA:
        keys = (115378, 186483)
    else:
        raise ValueError("Expected instances_val2017.json or instances_train2017.json")
    data = json.loads(raw)
    for key in keys:
        image = next(img for img in data["images"] if img["id"] == key)
        labels = [a for a in data["annotations"] if a["image_id"] == key and a["category_id"] == 17]
        license_info = next(x for x in data["licenses"] if x["id"] == image["license"])
        assert len(labels) >= 2 and not any(a["iscrowd"] for a in labels)
        item = dict(image=image, license=license_info, annotations=labels)
        dest = ROOT / "samples" / str(key) / "coco.json"
        dest.write_text(json.dumps(item, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instances", type=Path)
    extract(parser.parse_args().instances)
