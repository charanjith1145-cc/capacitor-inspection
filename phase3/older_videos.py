"""Fusion on the 7 older videos (blue / white / grey wires). Real inference where the old cache has no
entry; new outputs go to phase3/cache (experiments/cache is never written)."""
import json, pickle, sys
from collections import Counter
from pathlib import Path
import cv2, numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE)] + [str(ROOT / p) for p in ('phase2', '', 'experiments')]
import harness, boxfix
from evidence import extract, dedup
from fusion import BoxMemory


harness.CACHE = HERE / 'cache'
base = json.loads((ROOT / 'experiments' / 'baseline.json').read_text())
for name, rel in harness.VIDEOS.items():
    box, cap = harness.load_models()            # experiments/cache: the original pipeline's outputs
    video = cv2.VideoCapture(str(ROOT / rel))
    fps, frame, m, hist = video.get(cv2.CAP_PROP_FPS), 0, BoxMemory(), Counter()
    if True:
        while True:
            ok, im = video.read()
            if not ok:
                break
            frame += 1
            if (frame - 1) % 3:
                continue
            found = boxfix.openings(box, im)
            if len(found) != 1 or not found[0].full:
                continue
            q = found[0].quad
            wide = (q.mean(0) + (q - q.mean(0)) * 1.035).astype(np.float32)
            kept = dedup(extract(cap, im, wide, 1280, .6), strict=True)[0]
            m.add(q, [(c.x, c.y, c.r, bool(c.supported)) for c in kept], frame / fps)
            hist[sum(c.supported for c in kept)] += 1
        status = 'ok'
        box.save(); cap.save()
    old = base[name]['result']['records']
    old = f"{old[0]['status']} hist {old[0].get('supported_histogram')}" if old else 'no record'
    v = m.verdict()
    print(f"{name:22s} {status}\n   old : {old}\n   new : {len(m.confirmed())} confirmed ({len(m.unresolved())} unresolved), "
          f"{m.frames} full frames, per-frame modal {hist.most_common(1)} -> {v[0]}: {v[1]}", flush=True)
