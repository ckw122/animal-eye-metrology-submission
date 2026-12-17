"""Compare frozen reports to COCO masks and independent visual eye polygons."""
from __future__ import annotations

import argparse
import csv
import json
import math
from itertools import combinations, permutations
from pathlib import Path
from statistics import fmean

import cv2
import numpy as np
from pycocotools import mask as coco

from metrology.assets import BASE, sha256
from metrology.geometry import centroid, iou, pixels
from metrology.schema import Report, distance


def assign(scores: np.ndarray, cutoff: float = 0.5) -> dict[int, int]:
    """Maximise matches above cutoff, then total IoU. Only 2 GT cats per example."""
    n_ref, n_pred = scores.shape
    if not n_ref or not n_pred:
        return {}
    if n_pred < n_ref:
        return {j: i for i, j in assign(scores.T, cutoff).items()}
    if n_ref > 8 or n_pred > 8:
        raise ValueError("This evaluator supports at most eight instances")
    best, choice = (-1, -1.0), {}
    for ordered in permutations(range(n_pred), n_ref):
        keep = {i: j for i, j in enumerate(ordered) if scores[i, j] >= cutoff}
        rank = (len(keep), sum(float(scores[i, j]) for i, j in keep.items()))
        if rank > best:
            best, choice = rank, keep
    return choice


def reference(sample: Path, report: Report):
    eye_data = json.loads((sample / "reference.json").read_text(encoding="utf-8"))
    selected = json.loads((sample / "coco.json").read_text(encoding="utf-8"))
    img = selected["image"]
    if (not report.sha256 == sha256(sample / "image.jpg") == eye_data["sha256"]
            or not [report.width, report.height] == eye_data["size"] == [img["width"], img["height"]]
            or str(img["id"]) != sample.name or img["id"] != eye_data["image_id"]):
        raise ValueError(f"Image or dimension mismatch: {sample.name}")
    by_id = {a["id"]: a for a in selected["annotations"]}
    if set(by_id) != {item["annotation_id"] for item in eye_data["animals"]}:
        raise ValueError("Missing annotation, evaluation omitted")
    gt = []
    for item in eye_data["animals"]:
        anno = by_id[item["annotation_id"]]
        if anno["category_id"] != 17 or anno["image_id"] != img["id"] or anno["iscrowd"]:
            raise ValueError("Unexpected COCO label")
        encoded = coco.frPyObjects(anno["segmentation"], report.height, report.width)
        body = coco.decode(coco.merge(encoded)).astype(bool)
        obj = dict(body=body, annotation_id=anno["id"], label=item["label"])
        for side in ("left", "right"):
            polygon = item[side]
            if polygon is None:
                obj[side] = None
                continue
            mask = np.zeros(body.shape, np.uint8)
            cv2.fillPoly(mask, [np.asarray(polygon, dtype=np.int32)], 1, lineType=cv2.LINE_8)
            obj[side] = mask
        gt.append(obj)
    return gt


def per_case(sample: Path, report: Report) -> dict:
    refs = reference(sample, report)
    masks = [pixels(a.body) if a.body else None for a in report.animals]
    matrix = np.asarray([[iou(r["body"], m) if m is not None else 0 for m in masks] for r in refs])
    matching = assign(matrix)
    bodies, eyes, measurements = [], [], []
    points, matched_ids = {}, {}
    right_values = {frozenset((p.a, p.b)): p.right_eye_px for p in report.pairs}
    for i, ref in enumerate(refs):
        j = matching.get(i)
        animal = report.animals[j] if j is not None else None
        score = float(matrix[i, j]) if j is not None else None
        if animal is not None:
            matched_ids[ref["label"]] = animal.id
        bodies.append(dict(annotation_id=ref["annotation_id"], label=ref["label"],
                           prediction=animal.id if animal else None, iou=score,
                           dice=2 * score / (1 + score) if score is not None else None))
        for side in ("right", "left"):
            ref_mask = ref[side]
            target = centroid(ref_mask) if ref_mask is not None else None
            eye = getattr(animal, side) if animal else None
            prediction = eye.center if eye else None
            seed = eye.seed if prediction is not None else None
            key = ref["label"] + "." + side
            points[key] = (target, prediction, seed)
            overlap = None
            if prediction is not None:
                assert eye.segmentation is not None
                measured_mask = pixels(eye.segmentation)
                if not math.dist(centroid(measured_mask), prediction) < 1e-8:
                    raise ValueError(f"{key}: reported point is not the mask centroid")
                if ref_mask is not None:
                    overlap = iou(ref_mask, measured_mask)
            eyes.append(dict(eye=key, visible=target is not None, accepted=prediction is not None,
                             iou=overlap, center_error_px=distance(target, prediction),
                             pose_error_px=distance(target, seed),
                             reason=eye.reason if eye else "instance_not_matched"))

    def compare(kind: str, first: str, second: str, keep=True):
        ref, value, pose = (distance(a, b) for a, b in zip(points[first], points[second]))
        if not keep:
            value = pose = None
        valid = ref is not None and value is not None
        measurements.append(dict(kind=kind, first=first, second=second, reference_px=ref,
                                 measured_px=value, pose_px=pose,
                                 absolute_error_px=abs(value - ref) if valid else None,
                                 pose_absolute_error_px=abs(pose - ref) if valid else None))

    for r in refs:
        compare("within", r["label"] + ".right", r["label"] + ".left")
    for x, y in combinations(refs, 2):
        a, b = x["label"], y["label"]
        ids = frozenset((matched_ids.get(a), matched_ids.get(b)))
        compare("right_pair", a + ".right", b + ".right", keep=right_values.get(ids) is not None)

    emitted = (sum(a.ipd_px is not None for a in report.animals)
               + sum(p.right_eye_px is not None for p in report.pairs))
    return dict(case_id=sample.name, status=report.status, detections=len(report.animals),
                unmatched_detections=len(report.animals) - len(matching), bodies=bodies, eyes=eyes,
                measurements=measurements, emitted=emitted)


def aggregate(cases: list[dict]) -> dict:
    def avg(data, key):
        values = [z[key] for z in data if z[key] is not None]
        return fmean(values) if values else None

    bodies = [b for c in cases for b in c["bodies"]]
    eyes = [e for c in cases for e in c["eyes"]]
    ds = [d for c in cases for d in c["measurements"]]
    valid = [d for d in ds if d["absolute_error_px"] is not None]
    count = sum(d["reference_px"] is not None for d in ds)
    stats = {
        "images": len(cases),
        "annotated_bodies": len(bodies),
        "matched_bodies": sum(b["prediction"] is not None for b in bodies),
        "unmatched_detections": sum(c["unmatched_detections"] for c in cases),
        "matched_body_iou": avg(bodies, "iou"),
        "matched_body_dice": avg(bodies, "dice"),
        "visible_eyes": sum(e["visible"] for e in eyes),
        "evaluated_eyes": sum(e["iou"] is not None for e in eyes),
        "accepted_invisible_eyes": sum(not e["visible"] and e["accepted"] for e in eyes),
        "eye_iou": avg(eyes, "iou"),
        "center_error_px": avg(eyes, "center_error_px"),
        "pose_center_error_px": avg(eyes, "pose_error_px"),
        "available_distances": count,
        "evaluated_distances": len(valid),
        "coverage": len(valid) / count if count else None,
        "unsupported_emitted_distances": sum(c["emitted"] for c in cases) - len(valid),
        "mae_px": avg(ds, "absolute_error_px"),
        "pose_mae_px": avg(ds, "pose_absolute_error_px"),
        "rmse_px": math.sqrt(fmean(d["absolute_error_px"] ** 2 for d in valid)) if valid else None,
    }
    for key in ("within", "right_pair"):
        rows = [d for d in ds if d["kind"] == key]
        stats[key] = {
            "available": sum(d["reference_px"] is not None for d in rows),
            "measured": sum(d["absolute_error_px"] is not None for d in rows),
            "mae_px": avg(rows, "absolute_error_px"),
            "pose_mae_px": avg(rows, "pose_absolute_error_px"),
        }
    return stats


def evaluate(folder: Path, manifest: Path = BASE / "samples" / "offline.csv") -> dict:
    cases = {}
    with manifest.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            key = row["case_id"]
            report = Report.model_validate_json((folder / key / "report.json").read_bytes())
            cases.setdefault(row["split"], []).append(per_case(manifest.parent / key, report))
    return {split: dict(summary=aggregate(items), cases=items) for split, items in cases.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("results"))
    parser.add_argument("--manifest", type=Path, default=BASE / "samples" / "offline.csv")
    args = parser.parse_args()
    scores = evaluate(args.folder, args.manifest)
    (args.folder / "evaluation.json").write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
    for split, data in scores.items():
        print(split, json.dumps(data["summary"], indent=2))


if __name__ == "__main__":
    main()
