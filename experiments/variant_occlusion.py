"""Occlusion rescue: re-examine YOLO masks that the white-pixel rule rejected.

Rescue-only. A detection is never invented and a supported one is never removed.
Applies only to masks actually covered by saturated coloured wire.
"""
import cv2, numpy as np
import evidence

_base = evidence.extract

WIRE_MIN_S = 90       # pale caps under blue cast measure S<90; wires are above
MIN_WIRE = .15        # mask must really be wire-covered
MIN_PALE = .20        # of whole mask
MIN_PALE_OF_REST = .55  # of the part not covered by wire
L_FRACTION = .70      # of the clearly visible caps in the same frame
MIN_REFERENCES = 20


def extract(model, frame, quad, imgsz=1280, conf=.6):
    cs = _base(model, frame, quad, imgsz, conf)
    refs = [c for c in cs if c.supported]
    if len(refs) < MIN_REFERENCES or len(refs) == len(cs):
        return cs
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.int16)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    L, a, b = lab[..., 0], lab[..., 1] - 128, lab[..., 2] - 128
    wire = (hsv[..., 0] >= 90) & (hsv[..., 0] <= 145) & (hsv[..., 1] >= WIRE_MIN_S)

    def crop(arr, c):
        x0, y0, x1, y1 = c.rect
        return arr[y0:y1, x0:x1]

    ref_l = np.median([np.percentile(crop(L, c)[c.mask.astype(bool)], 75) for c in refs])
    ref_r = np.median([c.r for c in refs])
    pale = (L >= L_FRACTION * ref_l) & ~wire & (np.abs(a) <= 18) & (b >= -30) & (b <= 22)
    h, w = frame.shape[:2]
    for c in cs:
        if c.supported:
            continue
        x0, y0, x1, y1 = c.rect
        m = c.mask.astype(bool)
        area = m.sum()
        wire_frac = (crop(wire, c) & m).sum() / area
        pale_px = (crop(pale, c) & m).sum()
        rest = (~crop(wire, c) & m).sum()
        fill = area / ((x1 - x0) * (y1 - y0))
        aspect = min(x1 - x0, y1 - y0) / max(x1 - x0, y1 - y0)
        c.metrics = dict(wire=wire_frac, pale=pale_px / area, pale_rest=pale_px / max(1, rest),
                         fill=fill, aspect=aspect, size=c.r / ref_r)
        if (x0 > 1 and y0 > 1 and x1 < w - 1 and y1 < h - 1 and .80 <= c.r / ref_r <= 1.20
                and fill >= .72 and aspect >= .70 and wire_frac >= MIN_WIRE
                and pale_px / area >= MIN_PALE and pale_px / max(1, rest) >= MIN_PALE_OF_REST):
            c.supported = c.blue_supported = True
    return cs


def apply():
    evidence.extract = extract
