"""Per full-box frame detections for the 12 videos, from cached model outputs."""
import json, sys
from pathlib import Path
import cv2, numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / p) for p in ('phase2', '', 'experiments', 'benchmark_white')]
import evaluate, boxfix
import auto_box_replay as A
from evidence import extract, dedup

(HERE / 'det').mkdir(exist_ok=True)
for path in sorted((ROOT / 'datasets').glob('*.mp4')):
    box, cap = evaluate.cached(path.stem)
    before = (len(box.data), len(cap.data))
    video = cv2.VideoCapture(str(path))
    frame, rows = 0, []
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
        rows.append(dict(frame=frame, quad=q.tolist(),
                         det=[[round(c.x, 1), round(c.y, 1), round(c.r, 1), bool(c.supported)] for c in kept]))
    (HERE / 'det' / f'{path.stem}.json').write_text(json.dumps(rows))
    cap.save(); box.save()
    print(path.stem, len(rows), 'frames; new inferences:', len(box.data) - before[0] + len(cap.data) - before[1], flush=True)
