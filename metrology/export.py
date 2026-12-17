"""The web API and batch command share presentation and CSV precision."""
from __future__ import annotations

import csv
import io

import cv2
import numpy as np

from .geometry import pixels, png_base64
from .schema import Report, shared_right_eye_warning

# BGR. The same colour always refers to the same instance, not its left/right side.
COLORS = [(187, 226, 88), (88, 185, 255), (253, 159, 217), (241, 186, 132)]
INK = (32, 35, 31)
LINK = (255, 250, 234)


def csv_text(report: Report) -> str:
    buf = io.StringIO(newline="")
    out = csv.writer(buf)
    out.writerow(["sha256", "measurement", "from", "to", "x1", "y1", "x2", "y2",
                  "distance_px", "reason"])

    def write(kind, p, q, value, pair_reason=None):
        r, s = p.split(".")
        t, u = q.split(".")
        first = getattr(index[r], s)
        second = getattr(index[t], u)
        xy = [f"{v:.6f}" if v is not None else "" for eye in (first, second)
              for v in (eye.center or (None, None))]
        reason = ";".join(dict.fromkeys(msg for msg in (first.reason, second.reason, pair_reason) if msg))
        out.writerow([report.sha256, kind, p, q, *xy, "" if value is None else f"{value:.6f}", reason])

    index = {a.id: a for a in report.animals}
    for animal in report.animals:
        write("within", f"{animal.id}.right", f"{animal.id}.left", animal.ipd_px)
    for pair in report.pairs:
        reason = ("shared_right_eye"
                  if shared_right_eye_warning(pair.a, pair.b) in report.warnings else None)
        write("right_pair", f"{pair.a}.right", f"{pair.b}.right", pair.right_eye_px, reason)
    return buf.getvalue()


def _point(xy):
    return tuple(np.rint(xy).astype(int))


def overlay(rgb: np.ndarray, report: Report) -> str:
    """Return an inspectable image; annotation rounding never enters geometry."""
    view = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    h, w = view.shape[:2]
    pen = max(1, round(max(h, w) / 550))
    lookup = {a.id: a for a in report.animals}
    for i, a in enumerate(report.animals):
        color = COLORS[i % len(COLORS)]
        if a.body:
            body = pixels(a.body)
            view[body] = (0.92 * view[body] + 0.08 * np.array(color)).astype(np.uint8)
            contours, _ = cv2.findContours(body.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(view, contours, -1, color, pen + 1, cv2.LINE_AA)
        else:
            x, y, u, v = np.rint(a.detection_box).astype(int)
            cv2.rectangle(view, (x, y), (u, v), (140, 140, 140), pen)
        box = a.body.box if a.body else a.detection_box
        x, y = int(box[0]), int(box[1])
        x, y = min(w - 26 * pen, x + 5 * pen), min(h - 26 * pen, y + 5 * pen)
        cv2.rectangle(view, (x, y), (x + 24 * pen, y + 24 * pen), color, -1)
        cv2.putText(view, a.id, (x + 6 * pen, y + 18 * pen), cv2.FONT_HERSHEY_SIMPLEX,
                    0.52 * pen, INK, pen + 1, cv2.LINE_AA)

    # For more than two cats the web viewer adds the selected link on demand.
    if len(report.pairs) == 1:
        p = report.pairs[0]
        if p.right_eye_px is not None:
            start = np.array(lookup[p.a].right.center)
            end = np.array(lookup[p.b].right.center)
            steps = max(1, round(p.right_eye_px / (9 * pen)))
            for k in range(steps):
                a0 = _point(start + (end - start) * k / steps)
                b0 = _point(start + (end - start) * (k + 0.6) / steps)
                cv2.line(view, a0, b0, INK, pen + 2, cv2.LINE_AA)
                cv2.line(view, a0, b0, LINK, pen, cv2.LINE_AA)

    for i, a in enumerate(report.animals):
        color = COLORS[i % len(COLORS)]
        if a.ipd_px is not None:
            cv2.line(view, _point(a.right.center), _point(a.left.center), color, pen, cv2.LINE_AA)
        for side, eye in (("R", a.right), ("L", a.left)):
            if not eye.segmentation:
                continue
            mask = pixels(eye.segmentation)
            view[mask] = (0.82 * view[mask] + 0.18 * np.array(color)).astype(np.uint8)
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(view, contours, -1, color, 1, cv2.LINE_AA)
            cx, cy = _point(eye.center)
            cv2.circle(view, (cx, cy), pen + 1, INK, -1)
            cv2.circle(view, (cx, cy), pen, LINK, -1)
            anchor = (cx - 4 * pen, max(11 * pen, eye.segmentation.box[1] - 4 * pen))
            for col, thickness in [(INK, 3 * pen), (LINK, pen)]:
                cv2.putText(view, side, anchor, cv2.FONT_HERSHEY_SIMPLEX, 0.39 * pen, col, thickness, cv2.LINE_AA)
    return png_base64(view)
