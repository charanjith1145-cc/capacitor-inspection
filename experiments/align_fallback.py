"""Can registration stand in for failed ORB alignment? Offline, occlusion filter OFF.

gated    : current behaviour, views failing ORB alignment are discarded
fallback : those views are kept using the detector's own box outline
each verified with the original verify() and with the registration wrapper.
"""
import json, sys
from pathlib import Path
import cv2, numpy as np
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1])]
from harness import ROOT, VIDEOS, load_models
import auto_box_replay as A
import box_replay
import variant_registered            # imported only; apply() is NOT called
from box_replay import ReferenceTracker

box, cap = load_models()
base = json.loads((ROOT / 'experiments/baseline.json').read_text())
for name in ('white_50_confirmed', 'white_underfilled', 'grey_underfilled', 'blue_underfilled'):
    v = cv2.VideoCapture(str(ROOT / VIDEOS[name]))
    fps = v.get(cv2.CAP_PROP_FPS)
    ref, obs = None, {'gated': [], 'fallback': []}
    for t in base[name]['timeline']:
        if not t['full']:
            continue
        v.set(1, t['frame'] - 1)
        im = v.read()[1]
        q = np.float32(t['quad'])
        if ref is None:
            ref, aligned = ReferenceTracker(im, q, True), q
        else:
            loc, state, _ = ref.locate(im)
            aligned = None
            if loc is not None and state == 'FULL':
                i, _ = cv2.intersectConvexConvex(loc[0], q)
                if i / max(1, cv2.contourArea(loc[0]) + cv2.contourArea(q) - i) >= .72:
                    aligned = loc[0]
        op = A.Opening(aligned if aligned is not None else q, .9, True, 'x', (0, 0), (False,) * 4, (0, 0, 0, 0))
        sample, _ = A.observation(cap, im, op, t['frame'], fps, 1280, .6)
        obs['fallback'].append(sample)
        if aligned is not None:
            obs['gated'].append(sample)
    cap.save()
    for gate, o in obs.items():
        clean = sum(x['raw'] == x['supported'] == 50 for x in o)
        line = f'{name:20s} {gate:8s} views={len(o):3d} clean50={clean:2d} max_sup={max(x["supported"] for x in o)}'
        for label, fn in (('original', box_replay.verify), ('registered', variant_registered.verify)):
            r = fn(o, 3, .5)
            line += f' | {label}={r["status"]} agree={r["agree"]}'
        print(line, flush=True)
