"""Draw every raw candidate on sampled count frames; colour by filter outcome."""
import json, math, sys
from pathlib import Path
from collections import Counter
import cv2, numpy as np
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1])]
from harness import ROOT, VIDEOS, load_models
from evidence import dedup, extract


def stats(c, lab, hsv):
    x0, y0, x1, y1 = c.rect
    m = c.mask.astype(bool)
    L, a, b = (lab[y0:y1, x0:x1, i].astype(int) for i in range(3))
    H, S = hsv[y0:y1, x0:x1, 0].astype(int), hsv[y0:y1, x0:x1, 1].astype(int)
    neutral = (L >= 100) & (abs(a - 128) <= 18) & (abs(b - 128) <= 22)
    blue = (H >= 90) & (H <= 145) & (S >= 45)
    area = m.sum()
    vis = m & ~blue
    return dict(wr=(neutral & m).sum() / area, vw=(neutral & vis).sum() / max(1, vis.sum()),
                fill=area / ((x1 - x0) * (y1 - y0)), aspect=min(x1 - x0, y1 - y0) / max(x1 - x0, y1 - y0),
                blue=(blue & m).sum() / area, L=float(np.median(L[vis])) if vis.any() else 0,
                S=float(np.median(S[vis])) if vis.any() else 0)


def main(name, n=4):
    base = json.loads((ROOT / 'experiments/baseline.json').read_text())[name]
    samples = [t for t in base['timeline'] if t['raw'] is not None]
    picks = [samples[int((i + .5) * len(samples) / n)] for i in range(n)]
    _, cap_model = load_models()
    cap = cv2.VideoCapture(str(ROOT / VIDEOS[name]))
    tiles, reasons = [], Counter()
    for t in picks:
        cap.set(1, t['frame'] - 1)
        im = cap.read()[1]
        q = np.float32(t['quad'])
        center = q.mean(axis=0)
        quad = (center + (q - center) * 1.035).astype(np.float32)
        cs, removed = dedup(extract(cap_model, im, quad, 1280, .6), strict=True)
        lab, hsv = cv2.cvtColor(im, cv2.COLOR_BGR2LAB), cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        x, y, w, h = cv2.boundingRect(quad.astype(np.int32))
        x, y = max(0, x), max(0, y)
        s = 1400 / w
        crop = cv2.resize(im[y:y + h, x:x + w], None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        clean = crop.copy()
        for i, c in enumerate(cs):
            m = stats(c, lab, hsv)
            col = (0, 255, 0) if c.supported else (0, 0, 255)
            p = (int((c.x - x) * s), int((c.y - y) * s))
            cv2.circle(crop, p, int(c.r * s), col, 2)
            if not c.supported:
                why = [k for k, lim in (('wr', .25), ('vw', .60), ('fill', .60), ('aspect', .55)) if m[k] < lim]
                reasons.update(why)
                cv2.putText(crop, str(i), (p[0] - 8, p[1] + 6), 0, .6, (0, 0, 255), 2)
                print(f"  f{t['frame']} #{i} conf={c.confidence:.2f} r={c.r:.1f} fail={why} " +
                      ' '.join(f'{k}={v:.2f}' for k, v in m.items()))
        print(f"frame {t['frame']}: raw={len(cs)} supported={sum(c.supported for c in cs)} dedup_removed={len(removed)} "
              f"median_r={np.median([c.r for c in cs]):.1f}")
        cv2.putText(crop, f"f{t['frame']} raw {len(cs)} sup {sum(c.supported for c in cs)}", (8, 30), 0, 1, (0, 255, 255), 2)
        tiles.append(np.vstack([crop, clean]))
    print('rejection reasons', reasons)
    H = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, H - t.shape[0], 0, 6, cv2.BORDER_CONSTANT) for t in tiles]
    cv2.imwrite(str(ROOT / f'experiments/diag_{name}.jpg'),
                np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]))


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4)
