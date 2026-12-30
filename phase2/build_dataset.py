"""Make the YOLO-seg dataset from APPROVED annotations only.

usage: python phase2/build_dataset.py [annotation_dir output_dir]
Splits come from review_status.csv (grouped by box count x wire style).
Train images also get a 90-degree turn, a motion-blur and a synthetic-wire copy.
"""
import csv, shutil, sys
from pathlib import Path
import cv2, numpy as np
from verify_annotations import check, read_labels

HERE = Path(__file__).resolve().parent


def write(out, split, name, im, polys):
    cv2.imwrite(str(out / 'images' / split / f'{name}.png'), im)
    (out / 'labels' / split / f'{name}.txt').write_text(
        ''.join('0 ' + ' '.join(f'{v:.6f}' for v in p.ravel()) + '\n' for p in polys))


def motion_blur(im, rng):
    k = int(rng.integers(5, 12))
    kernel = np.zeros((k, k), np.float32)
    if rng.random() < .5:
        kernel[:, k // 2] = 1 / k           # along the portrait belt
    else:
        kernel[k // 2, :] = 1 / k
    return cv2.filter2D(im, -1, kernel)


def wires(im, polys, rng):
    """Thin pale curves over the box region, including gaps. Labels are unchanged."""
    out = im.copy()
    if not polys:
        return out
    pts = np.vstack(polys) * (im.shape[1], im.shape[0])
    lo, hi = pts.min(0), pts.max(0)
    for _ in range(int(rng.integers(12, 25))):
        p0 = rng.uniform(lo, hi)
        ctrl = p0 + rng.uniform(-45, 45, 2)
        p1 = p0 + rng.uniform(-80, 80, 2)
        t = np.linspace(0, 1, 20)[:, None]
        curve = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * ctrl + t ** 2 * p1
        shade = int(rng.integers(175, 235))
        cv2.polylines(out, [np.int32(curve)], False, (shade, shade, shade), int(rng.integers(2, 4)), cv2.LINE_AA)
    return out


def build(root, out):
    rows, approved, problems = check(root)
    if problems:
        raise SystemExit(f'Blocked: {len(problems)} of {len(rows)} images have not passed review. '
                         'Run phase2/verify_annotations.py.')
    if out.exists():
        shutil.rmtree(out)
    for split in ('train', 'val', 'test'):
        (out / 'images' / split).mkdir(parents=True)
        (out / 'labels' / split).mkdir(parents=True)
    rng = np.random.default_rng(0)
    for r in approved:
        stem, split = Path(r['image']).stem, r['split']
        im = cv2.imread(str(root / 'images' / r['image']))
        polys, _ = read_labels(root / 'reviewed' / f'{stem}.txt')
        write(out, split, stem, im, polys)
        if split == 'train':
            write(out, split, stem + '_rot', cv2.rotate(im, cv2.ROTATE_90_COUNTERCLOCKWISE),
                  [np.c_[p[:, 1], 1 - p[:, 0]] for p in polys])
            write(out, split, stem + '_blur', motion_blur(im, rng), polys)
            write(out, split, stem + '_wires', wires(im, polys, rng), polys)
    (out / 'data.yaml').write_text(
        f'path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n'
        'names:\n  0: capacitor_body\n')
    print('dataset written to', out, {s: len(list((out / "images" / s).glob("*.png"))) for s in ('train', 'val', 'test')})


if __name__ == '__main__':
    build(*(map(Path, sys.argv[1:3]) if len(sys.argv) > 2 else (HERE / 'annotation', HERE / 'dataset')))
