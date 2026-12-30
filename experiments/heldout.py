"""(1) Filter comparison on videos never used for tuning (B, C): frames fed directly.
(2) Why the box detector rejects them. (3) Threshold sensitivity.
"""
import subprocess, sys
from collections import Counter
from pathlib import Path
import cv2
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1])]
from harness import ROOT, VIDEOS, load_models
import auto_box_replay as A, evidence, variant_occlusion

box, cap = load_models()
for name in ('blue_full_B', 'blue_full_C_portrait'):
    v = cv2.VideoCapture(str(ROOT / VIDEOS[name]))
    frames, reasons, i = [], Counter(), 0
    while True:
        ok, im = v.read()
        if not ok:
            break
        i += 1
        if (i - 1) % 3:
            continue
        found = A.openings(box, im)
        reasons[found[0].reason if len(found) == 1 else f'{len(found)}_openings'] += 1
        h, w = im.shape[:2]
        if len(found) == 1:
            q = found[0].quad
            if (q.min(0) > 3).all() and q[:, 0].max() < w - 4 and q[:, 1].max() < h - 4:
                frames.append((i, im, q))
    picks = frames[::max(1, len(frames) // 16)][:16]
    before, after, raw = Counter(), Counter(), Counter()
    for i, im, q in picks:
        c = q.mean(0)
        quad = (c + (q - c) * 1.035).astype('float32')
        for extract, tally in ((variant_occlusion._base, before), (variant_occlusion.extract, after)):
            kept = evidence.dedup(extract(cap, im, quad, 1280, .6), strict=True)[0]
            tally[sum(k.supported for k in kept)] += 1
        raw[len(kept)] += 1
    print(name, 'box detector:', dict(reasons), 'usable frames', len(frames))
    print('   raw   ', sorted(raw.items()))
    print('   before', sorted(before.items()))
    print('   after ', sorted(after.items()), flush=True)
cap.save(); box.save()
