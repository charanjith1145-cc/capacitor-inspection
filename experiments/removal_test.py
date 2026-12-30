"""Synthetic missing-capacitor stress test (NOT a substitute for real footage).

One physical lid of the full blue box is painted out in every counted frame,
wires left on top, then the whole pipeline runs again. Any PASS is a failure.
"""
import json, sys
from pathlib import Path
from types import SimpleNamespace
import cv2, numpy as np
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1])]
from harness import ROOT, VIDEOS, load_models
import variant_registered
variant_registered.apply()
import auto_box_replay as A

NAME = 'blue_full_A'
# Lid positions in the 1000x500 rectified opening (column/row of the 10x5 layout).
TARGETS = {'corner_TL': (0, 0), 'edge_top': (4, 0), 'centre': (4, 2), 'covered_a': (5, 1),
           'covered_b': (5, 2), 'covered_c': (7, 3), 'covered_d': (7, 4), 'corner_BR': (9, 4)}
original = A.observation


def lid_positions(box, cap):
    """Take the lid centres from one real clean 50 observation."""
    seen = []
    def spy(*a):
        o, cs = original(*a); seen.append(o); return o, cs
    A.observation = spy
    A.run(ROOT / VIDEOS[NAME], box, cap, ARGS, False)
    A.observation = original
    pts = np.float32(next(o for o in seen if o['raw'] == o['supported'] == 50)['points'])
    rows = np.array_split(pts[np.argsort(pts[:, 1] - .0 * pts[:, 0])], 5)
    return [r[np.argsort(r[:, 0])] for r in rows]


def remover(target, fill):
    def patched(model, frame, opening, *rest):
        q = opening.quad
        H = cv2.getPerspectiveTransform(q.astype(np.float32),
                                        np.float32([[0, 0], [1000, 0], [1000, 500], [0, 500]]))
        theta = np.linspace(0, 2 * np.pi, 40)
        ring = np.float32(np.c_[target[0] + 52 * np.cos(theta), target[1] + 52 * np.sin(theta)])
        poly = cv2.perspectiveTransform(ring[None], np.linalg.inv(H))[0]
        mask = np.zeros(frame.shape[:2], np.uint8)
        cv2.fillPoly(mask, [np.rint(poly).astype(np.int32)], 1)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        wire = (hsv[..., 0] >= 90) & (hsv[..., 0] <= 145) & (hsv[..., 1] >= 90)
        paint = mask.astype(bool) & ~wire
        noise = np.random.default_rng(0).normal(0, 6, (int(paint.sum()), 3))
        out = frame.copy()
        out[paint] = np.clip(np.array(fill) + noise, 0, 255)
        if patched.sample is None:
            patched.sample = (out, poly)
        return original(model, out, opening, *rest)
    patched.sample = None
    return patched


ARGS = SimpleNamespace(clear_gap=5, track_stride=3, count_stride=3, box_conf=.55, full_conf=.65,
                       box_imgsz=416, cap_imgsz=1280, cap_conf=.6, verbose=False)

if __name__ == '__main__':
    box, cap = load_models()
    grid = lid_positions(box, cap)
    results, tiles = [], []
    for fill_name, fill in (('shadow', (28, 30, 34)), ('cardboard', (90, 130, 170))):
        for name, (col, row) in TARGETS.items():
            patched = remover(grid[row][col], fill)
            A.observation = patched
            report, timeline = A.run(ROOT / VIDEOS[NAME], box, cap, ARGS, False)
            cap.save()
            r = report['records'][0]
            hist = dict(sorted(r['supported_histogram'].items()))
            results.append(dict(target=name, fill=fill_name, status=r['status'],
                                clean50=len(r['clean_50_frames']), hist=hist))
            print(f"{fill_name:9s} {name:10s} {r['status']:9s} clean50={len(r['clean_50_frames'])} hist={hist}", flush=True)
            if name in ('covered_a', 'covered_c'):
                im, poly = patched.sample
                x, y, w, h = cv2.boundingRect(poly.astype(np.int32))
                tiles.append(cv2.resize(im[max(0, y - 60):y + h + 60, max(0, x - 60):x + w + 60], (300, 300)))
    cv2.imwrite(str(ROOT / 'experiments/removal_examples.jpg'), np.hstack(tiles))
    (ROOT / 'experiments/removal_results.json').write_text(json.dumps(results, indent=1))
    print('FALSE PASSES:', sum(r['status'] == 'PASS' for r in results), 'of', len(results))
