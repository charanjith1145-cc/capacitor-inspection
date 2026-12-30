"""Build the annotation package: SUGGESTIONS only, every image starts 'pending'.

phase2/annotation/
  images/            original-orientation frames
  suggestions_coco.json  import into CVAT / Label Studio (attributes: confidence, flag)
  review/            overlays: green = suggestion, orange = check (misses are NOT marked)
  review_status.csv  one row per image; a person fills status, hidden_count, reviewer
  reviewed/          put the corrected YOLO-seg .txt files here (empty at the start)
"""
import csv, json, shutil, sys
from collections import Counter
from pathlib import Path
import cv2, numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BENCH = ROOT / 'benchmark_white'
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / 'experiments'), str(BENCH)]
from inspect_video import models
from evidence import extract  # noqa: F401  (same model, raw result used below)

OUT = HERE / 'annotation'
LOW, SURE = .25, .80        # below LOW ignored; below SURE flagged for review


def split_of(video):
    n = video.split('_')[1]
    style = 'jumbled' if 'jumbled' in video else 'tidy'
    train = {('50', 'tidy'), ('49', 'jumbled'), ('48', 'jumbled')}
    val = {('49', 'tidy')}
    return 'train' if (n, style) in train else 'val' if (n, style) in val else 'test'


def main():
    for d in ('images', 'review', 'reviewed'):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    manifest = list(csv.DictReader(open(BENCH / 'annotation_manifest.csv')))
    have = {(r['video'], int(r['frame'])) for r in manifest}
    # known false positives found in Phase 1 must be reviewed too
    for video, frame in (('white_50_arranged', 244), ('white_48_fast', 118)):
        if (video, frame) not in have:
            manifest.append(dict(image=f'{video}_f{frame:04d}.png', video=video, frame=frame,
                                 reason='known_false_positive', box_count_from_filename=video.split('_')[1]))
    _, model = models(4)
    coco = dict(images=[], annotations=[], categories=[dict(id=1, name='capacitor_body')])
    status, totals, sharpness = [], Counter(), {}
    for i, r in enumerate(sorted(manifest, key=lambda r: r['image']), 1):
        video, frame = r['video'], int(r['frame'])
        v = cv2.VideoCapture(str(ROOT / 'datasets' / f'{video}.mp4'))
        v.set(1, frame - 1)
        im = v.read()[1]
        h, w = im.shape[:2]
        cv2.imwrite(str(OUT / 'images' / r['image']), im)
        res = model.predict(im, imgsz=1280, conf=LOW, device='cpu', verbose=False)[0]
        polys = [] if res.masks is None else res.masks.xy
        confs = [] if res.boxes is None else res.boxes.conf.tolist()
        items = []
        for p, c in zip(polys, confs):
            if len(p) < 3:
                continue
            p = cv2.approxPolyDP(np.float32(p), .8, True).reshape(-1, 2)
            (cx, cy), rad = cv2.minEnclosingCircle(p)
            items.append(dict(p=p, conf=c, c=np.float32([cx, cy]), r=rad, area=cv2.contourArea(p), flags=[]))
        med_r = np.median([x['r'] for x in items]) if items else 0
        grey = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        bright = []
        for x in items:
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, [np.int32(x['p'])], 1)
            x['lum'] = float(np.percentile(grey[m > 0], 25)) if m.any() else 0
            bright.append(x['lum'])
        dark = .65 * np.median(bright) if bright else 0
        for x in items:
            if x['conf'] < SURE:
                x['flags'].append('low_confidence')
            if x['lum'] < dark:
                x['flags'].append('dark_maybe_empty_slot')
            if med_r and not .8 <= x['r'] / med_r <= 1.25:
                x['flags'].append('odd_size')
            if any(o is not x and np.linalg.norm(o['c'] - x['c']) < .75 * min(o['r'], x['r']) for o in items):
                x['flags'].append('overlaps_another')
            near = sorted(np.linalg.norm(o['c'] - x['c']) for o in items if o is not x)
            if med_r and near and near[0] > 2.6 * med_r:
                x['flags'].append('isolated_maybe_outside_box')
        pts = np.int32(np.vstack([x['p'] for x in items])) if items else np.int32([[0, 0], [w, h]])
        bx, by, bw, bh = cv2.boundingRect(pts)
        sharpness[r['image']] = cv2.Laplacian(grey[max(0, by):by + bh, max(0, bx):bx + bw], cv2.CV_64F).var()
        over = im.copy()
        coco['images'].append(dict(id=i, file_name=r['image'], width=w, height=h))
        for x in items:
            flagged = bool(x['flags'])
            cv2.polylines(over, [np.int32(x['p'])], True, (0, 140, 255) if flagged else (0, 220, 0), 1)
            bx, by, bw, bh = cv2.boundingRect(np.int32(x['p']))
            coco['annotations'].append(dict(
                id=len(coco['annotations']) + 1, image_id=i, category_id=1, iscrowd=0,
                segmentation=[np.round(x['p'], 1).ravel().tolist()], area=round(float(x['area']), 1),
                bbox=[bx, by, bw, bh], attributes=dict(source='model_suggestion', confidence=round(x['conf'], 3),
                                                       flag=','.join(x['flags']), occlusion='unreviewed')))
        cv2.imwrite(str(OUT / 'review' / r['image'].replace('.png', '.jpg')), over)
        truth = int(r['box_count_from_filename'])
        sure = sum(x['conf'] >= .6 for x in items)
        flags = Counter(f for x in items for f in x['flags'])
        totals.update(flags)
        totals['suggestions'] += len(items)
        notes = []
        if sure != truth:
            notes.append(f'count_{sure}_vs_filename_{truth}')
        status.append(dict(image=r['image'], split=split_of(video), selected_because=r['reason'],
                           suggestions=len(items), flagged=sum(bool(x['flags']) for x in items),
                           box_count_from_filename=truth, image_notes=';'.join(notes),
                           status='pending', hidden_count='', partial_box='', reviewer=''))
    cut = np.percentile(list(sharpness.values()), 25)     # softest quarter, box region only
    for row in status:
        if sharpness[row['image']] <= cut:
            row['image_notes'] = ';'.join(x for x in (row['image_notes'], 'blurred') if x)
    (OUT / 'suggestions_coco.json').write_text(json.dumps(coco))
    path = OUT / 'review_status.csv'
    if path.exists():                     # never overwrite a reviewer's work
        path = OUT / 'review_status.new.csv'
    with open(path, 'w', newline='') as f:
        wr = csv.DictWriter(f, status[0].keys())
        wr.writeheader()
        wr.writerows(status)
    print(f"images={len(status)} suggestions={totals.pop('suggestions')} flagged_instances="
          f"{sum(s['flagged'] for s in status)} images_with_count_mismatch="
          f"{sum('count_' in s['image_notes'] for s in status)} blurred={sum('blurred' in s['image_notes'] for s in status)}")
    print('flags', dict(totals))
    print('split', dict(Counter(s['split'] for s in status)))


if __name__ == '__main__':
    main()
