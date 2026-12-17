"""Command line interface. Input is an image or a manifest of image paths."""
from __future__ import annotations

import argparse
import base64
import csv
import re
import time
from pathlib import Path

from .export import csv_text, overlay
from .geometry import MAX_BYTES
from .models import Models
from .pipeline import analyze


def cases(path: Path):
    if path.suffix.lower() != ".csv":
        yield "single", path
        return
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            key = row["case_id"]
            if not re.fullmatch("[a-zA-Z0-9_-]+", key) or key in seen:
                raise ValueError(f"Duplicate or invalid case_id: {key}")
            seen.add(key)
            yield key, path.parent / row["image"]
    if not seen:
        raise ValueError("No cases in CSV")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JPEG, PNG or test CSV")
    parser.add_argument("-o", "--output", type=Path, default=Path("results"))
    parser.add_argument("--mode", choices=("refined", "first", "ranked"), default="refined",
                        help="Run the default pipeline or either box-only baseline")
    args = parser.parse_args()
    models = Models()
    for key, path in cases(args.input):
        start = time.perf_counter()
        with path.open("rb") as f:
            rgb, report = analyze(f.read(MAX_BYTES + 1), models, mode=args.mode)
        dest = args.output / key
        dest.mkdir(exist_ok=True, parents=True)
        previous = dest / ".mask-files"
        old_masks = previous.read_text(encoding="utf-8").splitlines() if previous.is_file() else []
        (dest / "report.json").write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
        (dest / "overlay.png").write_bytes(base64.b64decode(overlay(rgb, report)))
        (dest / "measurements.csv").write_text(csv_text(report), encoding="utf-8", newline="")
        # Never leave stale masks after reusing a case directory.
        new_masks = set()
        for a in report.animals:
            for label, mask in [("body", a.body), ("right", a.right.segmentation), ("left", a.left.segmentation)]:
                if mask:
                    output = dest / f"{a.id}-{label}.png"
                    output.write_bytes(base64.b64decode(mask.mask_png))
                    new_masks.add(output.name)
        for filename in old_masks:
            if re.fullmatch(r"[A-H]-(body|left|right)\.png", filename) and filename not in new_masks:
                (dest / filename).unlink(missing_ok=True)
        previous.write_text("\n".join(sorted(new_masks)), encoding="utf-8")
        print(f"{key}: {report.status}; {len(report.animals)} detection(s); {time.perf_counter()-start:.2f}s -> {dest}")


if __name__ == "__main__":
    main()
