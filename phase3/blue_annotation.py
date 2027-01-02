"""Blue-wire annotation package: frames and model SUGGESTIONS only. Nothing here is a label.

    python phase3/blue_annotation.py

Writes phase3/blue_annotation/ (images, suggestions_coco.json, review/, review_status.csv,
reviewed/ empty). phase2/annotation is never touched. Frames are picked from predictions
(hard cases first); the predictions are not used as truth.
"""
import csv, json, sys
from collections import Counter
from pathlib import Path
import cv2, numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE)] + [str(ROOT / p) for p in ('phase2', '', 'experiments')]
import harness, boxfix, inspect_video
from evidence import dedup, extract

OUT = HERE / 'blue_annotation'
LOW, SURE, BLUE_OVER, PER_VIDEO = .25, .80, .50, 15     # BLUE_OVER: blue-pixel share of a capacitor outline (about the heaviest quarter here)
VIDEOS = {k: v for k, v in harness.VIDEOS.items() if k.startswith('blue')}


def blue_mask(im):
    h = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    return cv2.inRange(h, (95, 90, 50), (135, 255, 255)) > 0


def scan(name, rel):
    """Full-box frames of one video (cached outputs; new inference only for cache misses)."""
    harness.CACHE = HERE / 'cache'
    box, cap = harness.load_models()
    video = cv2.VideoCapture(str(ROOT / rel))
    fps, frame, rows = video.get(cv2.CAP_PROP_FPS), 0, []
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
        region = np.zeros(im.shape[:2], np.uint8)
        cv2.fillPoly(region, [np.int32(q)], 1)
        rows.append(dict(frame=frame, raw=len(kept), sup=sum(c.supported for c in kept),
                         blue=float(blue_mask(im)[region > 0].mean())))
    box.save(); cap.save()
    total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    return rows, fps, total


def choose(rows, fps, total):
    gap, chosen = max(12, int(.4 * fps)), {}

    def take(seq, why, k):
        n = 0
        for f in seq:
            if n == k:
                break
            if all(abs(f - c) >= gap for c in chosen):
                chosen[f] = why
                n += 1
    if not rows:            # the box finder never saw a full box: take an even spread instead
        take(range(10, total, max(gap, total // 12)), 'box_not_detected', PER_VIDEO - 3)
        return chosen
    by = lambda key, rev: [r['frame'] for r in sorted(rows, key=key, reverse=rev)]
    take(by(lambda r: r['blue'], True), 'most_blue_wire', 5)
    take(by(lambda r: r['sup'], False), 'lowest_count', 4)
    take(by(lambda r: r['raw'] - r['sup'], True), 'filter_disagreement', 2)
    take([r['frame'] for r in rows[::max(1, len(rows) // 8)]], 'spread', PER_VIDEO - len(chosen))
    return chosen


def main():
    for d in ('images', 'review', 'reviewed'):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    plan = []
    for name, rel in VIDEOS.items():
        rows, fps, total = scan(name, rel)
        picked = choose(rows, fps, total)
        print(f'{name}: {len(rows)} full-box frames, {len(picked)} chosen', flush=True)
        plan += [(name, rel, f, why) for f, why in sorted(picked.items())]
    _, model = inspect_video.models(4)
    coco = dict(images=[], annotations=[], categories=[dict(id=1, name='capacitor_body')])
    status, totals = [], Counter()
    for i, (name, rel, frame, why) in enumerate(plan, 1):
        video = cv2.VideoCapture(str(ROOT / rel))
        video.set(1, frame - 1)
        im = video.read()[1]
        h, w = im.shape[:2]
        image = f'{name}_f{frame:04d}.png'
        cv2.imwrite(str(OUT / 'images' / image), im)
        res = model.predict(im, imgsz=1280, conf=LOW, device='cpu', verbose=False)[0]
        polys = [] if res.masks is None else res.masks.xy
        confs = [] if res.boxes is None else res.boxes.conf.tolist()
        blue, grey, items = blue_mask(im), cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), []
        for p, c in zip(polys, confs):
            if len(p) < 3:
                continue
            p = cv2.approxPolyDP(np.float32(p), .8, True).reshape(-1, 2)
            (cx, cy), rad = cv2.minEnclosingCircle(p)
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, [np.int32(p)], 1)
            items.append(dict(p=p, conf=c, c=np.float32([cx, cy]), r=rad, area=cv2.contourArea(p), flags=[],
                              blue=float(blue[m > 0].mean()) if m.any() else 0.,
                              lum=float(np.percentile(grey[m > 0], 25)) if m.any() else 0.))
        med_r = np.median([x['r'] for x in items]) if items else 0
        dark = .65 * np.median([x['lum'] for x in items]) if items else 0
        for x in items:
            if x['conf'] < SURE:
                x['flags'].append('low_confidence')
            if x['blue'] > BLUE_OVER:
                x['flags'].append('blue_wire_heavy')
            if x['lum'] < dark:
                x['flags'].append('dark_maybe_empty_slot')
            if med_r and not .8 <= x['r'] / med_r <= 1.25:
                x['flags'].append('odd_size')
            if any(o is not x and np.linalg.norm(o['c'] - x['c']) < .75 * min(o['r'], x['r']) for o in items):
                x['flags'].append('overlaps_another')
            near = sorted(np.linalg.norm(o['c'] - x['c']) for o in items if o is not x)
            if med_r and near and near[0] > 2.6 * med_r:
                x['flags'].append('isolated_maybe_outside_box')
        over = im.copy()
        over[blue] = (.55 * over[blue] + .45 * np.float32([255, 0, 255])).astype(np.uint8)   # wire pixels in magenta
        coco['images'].append(dict(id=i, file_name=image, width=w, height=h))
        for x in items:
            cv2.polylines(over, [np.int32(x['p'])], True, (0, 140, 255) if x['flags'] else (0, 220, 0), 1)
            bx, by, bw, bh = cv2.boundingRect(np.int32(x['p']))
            coco['annotations'].append(dict(
                id=len(coco['annotations']) + 1, image_id=i, category_id=1, iscrowd=0,
                segmentation=[np.round(x['p'], 1).ravel().tolist()], area=round(float(x['area']), 1), bbox=[bx, by, bw, bh],
                attributes=dict(source='model_suggestion', confidence=round(x['conf'], 3), flag=','.join(x['flags']),
                                blue_fraction=round(x['blue'], 3),
                                occlusion='unreviewed')))
        cv2.imwrite(str(OUT / 'review' / image.replace('.png', '.jpg')), over)
        totals.update(f for x in items for f in x['flags'])
        totals['suggestions'] += len(items)
        status.append(dict(image=image, video=name, width=w, height=h, split='unassigned', selected_because=why,
                           suggestions=len(items), flagged=sum(bool(x['flags']) for x in items),
                           box_count_from_filename='', image_notes='', status='pending', hidden_count='',
                           partial_box='', reviewer=''))
        print(f'{i}/{len(plan)} {image} suggestions {len(items)}', flush=True)
    (OUT / 'suggestions_coco.json').write_text(json.dumps(coco))
    path = OUT / 'review_status.csv'
    if path.exists():
        path = OUT / 'review_status.new.csv'      # never overwrite a reviewer's work
    with open(path, 'w', newline='') as f:
        wr = csv.DictWriter(f, status[0].keys())
        wr.writeheader()
        wr.writerows(status)
    print('images', len(status), 'suggestions', totals.pop('suggestions'), 'flags', dict(totals))
    print('by reason', dict(Counter(s['selected_because'] for s in status)))


if __name__ == '__main__':
    main()
