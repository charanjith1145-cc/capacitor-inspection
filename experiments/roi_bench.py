"""Full-frame vs same-scale ROI inference on a few frames of four videos."""
import json, sys, time
from collections import defaultdict
from pathlib import Path
import cv2, numpy as np
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1])]
from harness import ROOT, VIDEOS
from inspect_video import models
from evidence import extract, dedup
from roi import RoiModel

base = json.loads((ROOT / 'experiments/baseline.json').read_text())
_, cap = models(4)
roi = RoiModel(cap)
cap.predict(np.zeros((480, 848, 3), np.uint8), imgsz=1280, device='cpu', verbose=False)
for name in ('white_50_confirmed', 'blue_underfilled', 'white_underfilled', 'blue_full_A'):
    samples = [t for t in base[name]['timeline'] if t['raw'] is not None]
    v = cv2.VideoCapture(str(ROOT / VIDEOS[name]))
    out = defaultdict(list)
    for i in range(8):
        t = samples[int((i + .5) * len(samples) / 8)]
        v.set(1, t['frame'] - 1)
        im = v.read()[1]
        q = np.float32(t['quad'])
        quad = (q.mean(0) + (q - q.mean(0)) * 1.035).astype(np.float32)
        for mode, model in (('full', cap), ('roi', roi)):
            roi.quad = quad
            s = time.perf_counter()
            kept = dedup(extract(model, im, quad, 1280, .6), strict=True)[0]
            out[mode + '_ms'].append((time.perf_counter() - s) * 1000)
            out[mode + '_raw'].append(len(kept))
            out[mode + '_sup'].append(sum(c.supported for c in kept))
    print(name, f"ms full={np.median(out['full_ms']):.0f} roi={np.median(out['roi_ms']):.0f}")
    for k in ('raw', 'sup'):
        print(f"   {k} full={out['full_' + k]}\n   {k} roi ={out['roi_' + k]}", flush=True)
