"""Run the capacitor model on the box region only, at the SAME pixel scale.

The crop is padded so that imgsz/crop_long == 1280/frame_long: capacitors reach
the network at the size they do in full-frame inference, on fewer pixels.
"""
import math
from types import SimpleNamespace
import cv2, numpy as np


class RoiModel:
    def __init__(self, model, margin=.08):
        self.model, self.margin, self.quad = model, margin, None

    def predict(self, frame, **kw):
        if self.quad is None:
            return self.model.predict(frame, **kw)
        h, w = frame.shape[:2]
        x, y, bw, bh = cv2.boundingRect(np.float32(self.quad))
        m = int(self.margin * max(bw, bh))
        x0, y0, x1, y1 = max(0, x - m), max(0, y - m), min(w, x + bw + m), min(h, y + bh + m)
        scale = kw['imgsz'] / max(h, w)
        imgsz = min(kw['imgsz'], int(math.ceil(max(x1 - x0, y1 - y0) * scale / 32)) * 32)
        side = int(round(imgsz / scale))
        crop = frame[y0:y1, x0:x1]
        pad_r = max(0, side - crop.shape[1]) if crop.shape[1] >= crop.shape[0] else 0
        pad_b = max(0, side - crop.shape[0]) if crop.shape[0] > crop.shape[1] else 0
        crop = cv2.copyMakeBorder(crop, 0, pad_b, 0, pad_r, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        r = self.model.predict(crop, **dict(kw, imgsz=imgsz))[0]
        if r.masks is None or r.boxes is None:
            return [r]
        polys = [np.asarray(p) + (x0, y0) if len(p) else p for p in r.masks.xy]
        return [SimpleNamespace(masks=SimpleNamespace(xy=polys), boxes=r.boxes, names=r.names)]
