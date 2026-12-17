import io
import math

import cv2
import numpy as np
import pytest
from PIL import Image

from metrology.geometry import centroid, face_check, iou, load_image, pack_mask, pixels, share_eye_support, valid_eye
from metrology.models import Models, box_iou
from metrology.pipeline import clean, conflicting_right_eyes
from metrology.schema import Animal, Eye, distance, measure
from metrology.export import csv_text
from tools.evaluate import aggregate, assign, per_case


def animal(name, r, l):
    return Animal(id=name, detection_box=(0, 0, 20, 20), confidence=1, body=None,
                  right=Eye(seed=(2, 2), peak=1, center=r), left=Eye(seed=(9, 9), peak=1, center=l))


def test_distances_use_anatomical_right_and_all_unordered_pairs():
    a = animal("A", (1, 3), (4, 7))
    b = animal("B", (6, 15), (10, 18))
    c = animal("C", (1, 15), (5, 18))
    report = measure([a, b, c], "abc", (20, 20))
    assert report.status == "ok"
    assert [obj.ipd_px for obj in report.animals] == [5, 5, 5]
    assert [(p.a, p.b, p.right_eye_px) for p in report.pairs] == [
        ("A", "B", 13), ("A", "C", 12), ("B", "C", 5)
    ]


def test_missing_is_not_a_zero_or_a_mirrored_estimate():
    a = animal("A", (1, 3), (4, 7))
    b = animal("B", None, (10, 18))
    c = animal("C", (1, 15), None)
    result = measure([a, b, c], "abc", (20, 20))
    assert [p.right_eye_px for p in result.pairs] == [None, 12, None]
    assert b.ipd_px is None and c.ipd_px is None
    assert result.status == "partial"
    assert measure([], "abc", (10, 10)).status == "not_measurable"


def test_centroid_pixel_coordinates_and_mask_round_trip():
    original = np.zeros((67, 93), bool)
    original[20:22, 41:45] = True
    data = pack_mask(original, 0.89)
    assert pixels(data).shape == original.shape
    assert np.array_equal(original, pixels(data))
    assert data.area_px == 8 and data.box == (41, 20, 44, 21)
    assert centroid(pixels(data)) == (42.5, 20.5)
    original[21, 44] = False
    assert centroid(original) != (42.5, 20.5)  # bbox center would not change


def test_translation_rotation_and_scale():
    a = np.array([3.5, 8.25])
    b = np.array([10.5, 17.75])
    shift = np.array([100, 17])
    rotation = np.array([[0, -1], [1, 0]])
    assert distance(a + shift, b + shift) == pytest.approx(distance(a, b))
    assert distance(rotation @ a, rotation @ b) == pytest.approx(distance(a, b))
    assert distance(2.5 * a, 2.5 * b) == pytest.approx(2.5 * math.dist(a, b))


def test_empty_masks_have_no_center_or_iou():
    empty = np.zeros((4, 4), np.uint8)
    with pytest.raises(ValueError):
        centroid(empty)
    with pytest.raises(ValueError):
        pack_mask(empty, 1)
    with pytest.raises(ValueError):
        iou(empty, empty)
    assert not clean(empty).any()


def test_known_overlap():
    m = np.eye(4, dtype=bool)
    assert iou(m, m) == 1
    assert iou(m, np.fliplr(m)) == 0
    assert iou(m, np.ones_like(m)) == 0.25
    assert box_iou(np.array([0, 0, 4, 2]), np.array([1, 0, 5, 2])) == pytest.approx(0.6)


def test_assign_is_one_to_one_and_not_greedy():
    assert assign(np.array([[0.84, 0.71], [0.64, 0.15]])) == {0: 1, 1: 0}
    assert assign(np.array([[0.62], [0.91]])) == {1: 0}
    assert assign(np.array([[0.49]])) == {}
    assert assign(np.empty((2, 0))) == {}


def test_coverage_omits_unobservable_cases_and_tracks_abstentions():
    def row(r, d, err):
        return {"kind": "within", "reference_px": r, "measured_px": d,
                "absolute_error_px": err, "pose_absolute_error_px": err}
    cases = [{"bodies": [], "eyes": [], "unmatched_detections": 0, "emitted": 1,
              "measurements": [row(21, 23, 2), row(20, None, None), row(None, None, None)]}]
    stats = aggregate(cases)
    assert stats["coverage"] == 0.5
    assert stats["mae_px"] == stats["rmse_px"] == 2
    assert stats["right_pair"]["mae_px"] is None


def test_seed_belongs_to_eye_and_body():
    body = np.ones((100, 100), bool)
    mask = np.zeros_like(body)
    mask[37:44, 36:45] = True
    assert valid_eye(mask, np.array([40, 40]), 30, body)
    assert not valid_eye(mask, np.array([45, 45]), 30, body)
    assert not valid_eye(mask, np.array([40, 40]), 30, ~body)
    assert not valid_eye(body, np.array([40, 40]), 30, body)


@pytest.mark.parametrize("left,right,expected", [
    ((55, 15, 1), (30, 15, 1), None),
    ((55, 15, 1), (30, 15, .2), "weak_pose"),
    ((55, float("nan"), 1), (30, 15, 1), "weak_pose"),
    ((55, 15, float("inf")), (30, 15, 1), "weak_pose"),
    ((30, 15, 1), (55, 15, 1), "pose_not_frontal"),
    ((55, 35, 1), (30, 15, 1), "pose_not_frontal"),
    ((55, 15, 1), (46, 15, 1), "face_too_small"),
    ((55, 15, 1), (30, 15, 1), "landmark_outside_body"),
    ((105, 15, 1), (30, 15, 1), "landmark_outside_body"),
])
def test_pose_gate(left, right, expected):
    body = np.ones((60, 90), bool)
    if expected == "landmark_outside_body":
        body[15, 55] = False
    assert face_check(np.asarray([left, right]), body) == expected


@pytest.mark.parametrize("nose", [
    (44, 30, 1), (44, 30, .001), (68, 30, 1),
    (440, 340, 1), (float("nan"), float("inf"), float("nan")),
])
def test_eye_gate_does_not_depend_on_nose_or_other_landmarks(nose):
    body = np.ones((60, 90), bool)
    body[30, 44] = False
    eyes = [(55, 15, 1), (30, 15, 1)]
    assert face_check(np.asarray(eyes), body) is None
    assert face_check(np.asarray(eyes + [nose]), body) is None
    assert face_check(np.asarray(eyes[:1]), body) == "weak_pose"
    assert face_check(np.asarray(eyes + [nose])[:, :2], body) == "weak_pose"
    body[15, 30] = False
    assert face_check(np.asarray(eyes + [nose]), body) == "landmark_outside_body"


def test_exif_rotation_is_applied_before_measurement():
    im = Image.new("RGB", (80, 42))
    exif = Image.Exif()
    exif[274] = 6
    buf = io.BytesIO()
    im.save(buf, "JPEG", exif=exif)
    assert load_image(buf.getvalue()).shape == (80, 42, 3)


def test_input_rejects_bad_or_excessive_images():
    for raw in (b"", b"this is not an image", b"x" * (16 * 1024 * 1024 + 1)):
        with pytest.raises(ValueError):
            load_image(raw)
    _, small = cv2.imencode(".png", np.zeros((100, 12, 3), np.uint8))
    with pytest.raises(ValueError):
        load_image(small.tobytes())


@pytest.mark.parametrize("size", [(4032, 3024), (4096, 32), (4000, 3250)])
def test_phone_photo_limits_preserve_original_resolution(size):
    buf = io.BytesIO()
    Image.new("L", size).save(buf, "JPEG")
    assert load_image(buf.getvalue()).shape == (size[1], size[0], 3)


@pytest.mark.parametrize("size", [(4097, 32), (32, 4097), (4000, 3251), (31, 32)])
def test_rejects_excessive_edge_or_pixel_count(size):
    buf = io.BytesIO()
    Image.new("L", size).save(buf, "PNG")
    with pytest.raises(ValueError, match="4096"):
        load_image(buf.getvalue())


def test_landmark_adapter_reads_only_ap10k_eye_rows():
    class Pose:
        def run(self, out, feed):
            assert feed["input"].shape == (1, 3, 256, 256)
            x = np.zeros((1, 17, 512), np.float32)
            y = np.zeros_like(x)
            x[0, 0, 320], y[0, 0, 256] = .95, .85
            x[0, 1, 192], y[0, 1, 256] = .90, .80
            x[0, 2:], y[0, 2:] = np.nan, np.inf
            return x, y

    engine = Models.__new__(Models)
    engine.pose = Pose()
    eyes = engine.landmarks(np.zeros((80, 120, 3), np.uint8), np.array([0, 0, 100, 60]))
    assert eyes.shape == (2, 3)
    assert np.allclose(eyes, [[65.625, 30, .85], [34.375, 30, .80]])


def test_shared_eye_support_requires_both_centers_not_touching_edges():
    a = np.zeros((40, 70), bool)
    b = np.zeros_like(a)
    a[12:18, 10:17] = True
    b[12:18, 16:23] = True
    assert np.any(a & b)
    assert not share_eye_support(a, b, centroid(a), centroid(b))
    b[:] = False
    b[12:18, 12:19] = True
    assert share_eye_support(a, b, centroid(a), centroid(b))


def test_shared_right_eye_suppresses_only_the_matching_cross_pair():
    animals = [animal("A", (12, 15), (30, 15)),
               animal("B", (14, 15), (36, 15)),
               animal("C", (56, 15), (76, 15))]
    for instance, x in zip(animals, (12, 14, 56)):
        arr = np.zeros((40, 80), bool)
        arr[12:19, x-4:x+5] = True
        instance.right.segmentation = pack_mask(arr, .9)
        instance.right.center = centroid(arr)
    conflicts = conflicting_right_eyes(animals)
    assert conflicts == {("A", "B")}
    report = measure(animals, "abc", (80, 40), shared_right_eyes=conflicts)
    assert report.status == "partial"
    assert [a.ipd_px for a in report.animals] == [18, 22, 20]
    assert [p.right_eye_px for p in report.pairs] == [None, 44, 42]
    assert report.warnings == ["shared_right_eye:A:B"]
    import csv
    rows = list(csv.DictReader(io.StringIO(csv_text(report))))
    assert rows[3]["distance_px"] == "" and rows[3]["reason"] == "shared_right_eye"
    assert rows[4]["distance_px"] == "44.000000" and rows[4]["reason"] == ""


def test_evaluation_does_not_recompute_a_refused_right_eye_pair(tmp_path, monkeypatch):
    import tools.evaluate as evaluator
    positions = [(12, 15, 30, 15), (42, 15, 60, 15)]
    animals = [animal("A", row[:2], row[2:]) for row in positions]
    refs = []
    for i, item in enumerate(animals):
        item.id = "AB"[i]
        body = np.zeros((40, 80), bool)
        body[:, i * 36:i * 36 + 36] = True
        item.body = pack_mask(body, .9)
        entry = dict(body=body, annotation_id=i, label=item.id)
        for side in ("right", "left"):
            eye = getattr(item, side)
            x, y = map(int, eye.center)
            arr = np.zeros_like(body)
            arr[y-1:y+2, x-1:x+2] = True
            eye.segmentation = pack_mask(arr, .9)
            entry[side] = arr
        refs.append(entry)
    monkeypatch.setattr(evaluator, "reference", lambda sample, report: refs)
    value = measure(animals, "abc", (80, 40), shared_right_eyes={("A", "B")})
    out = per_case(tmp_path, value)
    assert out["measurements"][-1]["reference_px"] == 30
    assert out["measurements"][-1]["measured_px"] is None
    assert out["measurements"][-1]["pose_px"] is None
    assert out["emitted"] == 2
