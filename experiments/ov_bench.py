"""PyTorch vs OpenVINO (copy of the same weights), full frame and ROI, identical frames."""
import json, sys, time
from collections import defaultdict
from pathlib import Path
import cv2, numpy as np
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1])]
from harness import ROOT, VIDEOS
from inspect_video import models
from evidence import extract, dedup
from box_replay import one_to_one
from roi import RoiModel
from ultralytics import YOLO

base = json.loads((ROOT / 'experiments/baseline.json').read_text())
_, pt = models(4)
ov = YOLO(str(ROOT / 'experiments/ov/capacitor_segmenter_openvino_model'), task='segment')
MODES = {'pt_full': pt, 'ov_full': ov, 'pt_roi': RoiModel(pt), 'ov_roi': RoiModel(ov)}
blank = np.zeros((480, 848, 3), np.uint8)
for m in (pt, ov):
    m.predict(blank, imgsz=1280, device='cpu', verbose=False)

lat, rows = defaultdict(list), defaultdict(lambda: defaultdict(list))
for name in ('white_50_confirmed', 'blue_underfilled'):
    samples = [t for t in base[name]['timeline'] if t['raw'] is not None]
    v = cv2.VideoCapture(str(ROOT / VIDEOS[name]))
    for i in range(10):
        t = samples[int((i + .5) * len(samples) / 10)]
        v.set(1, t['frame'] - 1)
        im = v.read()[1]
        q = np.float32(t['quad'])
        quad = (q.mean(0) + (q - q.mean(0)) * 1.035).astype(np.float32)
        found = {}
        for mode, model in MODES.items():
            if isinstance(model, RoiModel):
                model.quad = quad
            s = time.perf_counter()
            found[mode] = dedup(extract(model, im, quad, 1280, .6), strict=True)[0]
            lat[mode].append((time.perf_counter() - s) * 1000)
            rows[name][mode + ' raw'].append(len(found[mode]))
            rows[name][mode + ' sup'].append(sum(c.supported for c in found[mode]))
        ref = found['pt_full']
        r = np.median([c.r for c in ref])
        for mode in ('ov_full', 'pt_roi', 'ov_roi'):
            a = [(c.x, c.y) for c in ref if c.supported]
            b = [(c.x, c.y) for c in found[mode] if c.supported]
            pairs = one_to_one(a, b, .5 * r)
            d = [np.hypot(a[i][0] - b[j][0], a[i][1] - b[j][1]) for i, j in pairs]
            rows[name][mode + ' spatial'].append((len(a) - len(pairs), len(b) - len(pairs), max(d, default=0) / r))
for mode, v in lat.items():
    print(f'{mode:8s} latency median {np.median(v):.0f} ms  p90 {np.percentile(v, 90):.0f}')
for name, d in rows.items():
    print(name)
    for mode in MODES:
        print(f"   {mode:8s} raw {d[mode + ' raw']}\n            sup {d[mode + ' sup']}")
    for mode in ('ov_full', 'pt_roi', 'ov_roi'):
        s = d[mode + ' spatial']
        print(f"   {mode} vs pt_full: missed {sum(x[0] for x in s)} added {sum(x[1] for x in s)} max offset {max(x[2] for x in s):.2f} radius", flush=True)
