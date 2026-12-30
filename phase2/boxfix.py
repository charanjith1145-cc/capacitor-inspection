"""Opt-in box detection corrections. Nothing changes unless apply() is called.

1. Orientation: portrait frames are rotated to landscape for the box model only;
   its polygons are mapped back to the original frame.
2. Full-box rule: an outline closer to any frame edge than 0.65 of a capacitor width
   (0.065 of its long side) is not accepted as full. Geometry only; no counts.
"""
from types import SimpleNamespace
import cv2, numpy as np
import auto_box_replay as A

MARGIN_OF_LONG_SIDE = .065   # chosen on confirmed_50 + 48_arranged; not independently validated
_openings = A.openings


class OrientedBoxModel:
    def __init__(self, model):
        self.model = model

    def predict(self, frame, **kw):
        h, w = frame.shape[:2]
        if h <= w:
            return self.model.predict(frame, **kw)
        r = self.model.predict(cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE), **kw)[0]
        if r.masks is None or r.boxes is None:
            return [r]
        # counter-clockwise: original (x, y) -> rotated (y, w-1-x)
        polys = [np.float32(np.c_[w - 1 - p[:, 1], p[:, 0]]) if len(p) else p
                 for p in (np.asarray(p) for p in r.masks.xy)]
        xyxy = [[w - 1 - y1, x0, w - 1 - y0, x1] for x0, y0, x1, y1 in r.boxes.xyxy.tolist()]
        tl = lambda v: SimpleNamespace(tolist=lambda: v)
        return [SimpleNamespace(masks=SimpleNamespace(xy=polys), names=getattr(r, 'names', None),
                                boxes=SimpleNamespace(xyxy=tl(xyxy), conf=tl(r.boxes.conf.tolist()),
                                                      cls=tl(r.boxes.cls.tolist())))]


def clearance_ok(quad, shape):
    q = np.float32(quad)
    h, w = shape[:2]
    side = np.linalg.norm(q - np.roll(q, 1, axis=0), axis=1)
    long_side = max(side[0] + side[2], side[1] + side[3]) / 2
    gap = min(q[:, 0].min(), q[:, 1].min(), w - q[:, 0].max(), h - q[:, 1].max())
    return bool(gap >= MARGIN_OF_LONG_SIDE * long_side)


def openings(model, frame, *args, **kw):
    found = _openings(OrientedBoxModel(model), frame, *args, **kw)
    for o in found:
        if o.full and not clearance_ok(o.quad, frame.shape):
            o.full, o.reason = False, 'NEAR_EDGE'
    return found


def apply():
    A.openings = openings
