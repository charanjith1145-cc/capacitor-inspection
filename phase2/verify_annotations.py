"""Quality gate. Training is blocked until every image passes.

usage: python phase2/verify_annotations.py [annotation_dir]
"""
import csv, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def read_labels(path):
    polys, errors = [], []
    for n, line in enumerate(path.read_text().splitlines(), 1):
        v = line.split()
        if not v:
            continue
        pts = np.array(v[1:], float)
        if v[0] != '0' or len(pts) < 6 or len(pts) % 2 or pts.min() < 0 or pts.max() > 1:
            errors.append(f'line {n}: not a valid class-0 polygon')
            continue
        polys.append(pts.reshape(-1, 2))
    return polys, errors


def check(root):
    rows = list(csv.DictReader(open(root / 'review_status.csv')))
    problems, approved = [], []
    for r in rows:
        name, bad = r['image'], []
        label = root / 'reviewed' / (Path(name).stem + '.txt')
        if r['status'] != 'approved':
            bad.append('status is not "approved"')
        elif not r['reviewer'].strip():
            bad.append('no reviewer name')
        elif not label.exists():
            bad.append('no reviewed label file')
        else:
            polys, bad = read_labels(label)
            # duplicates: two outlines on one capacitor (pixel units, 474x850 frames)
            dims = (int(r.get('width') or 474), int(r.get('height') or 850))   # phase 3 blue package adds these
            c = [p.mean(axis=0) * dims for p in polys]
            size = [np.ptp(p * dims, axis=0).mean() for p in polys]
            for i in range(len(c)):
                for j in range(i):
                    if np.linalg.norm(c[i] - c[j]) < .35 * min(size[i], size[j]):
                        bad.append(f'outlines {j + 1} and {i + 1} look like duplicates')
            if r['partial_box'] not in ('yes', 'no'):
                bad.append('partial_box must be yes or no')
            elif r['partial_box'] == 'no':
                if not r['hidden_count'].isdigit():
                    bad.append('hidden_count missing')
                else:
                    total = len(polys) + int(r['hidden_count'])
                    expected = r['box_count_from_filename'].strip()      # blank: the real count is not known yet
                    if expected and total != int(expected) and not r.get('mismatch_reason', '').strip():
                        bad.append(f'{total} labelled+hidden vs {r["box_count_from_filename"]} in filename; '
                                   're-check, or explain in a mismatch_reason column (never force the number)')
        if bad:
            problems.append((name, bad))
        else:
            approved.append(r)
    return rows, approved, problems


if __name__ == '__main__':
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / 'annotation'
    rows, approved, problems = check(root)
    print(f'reviewed and passing: {len(approved)} of {len(rows)}')
    for name, bad in problems[:5]:
        print(f'  {name}: {bad[0]}')
    if len(problems) > 5:
        print(f'  ... and {len(problems) - 5} more')
    raise SystemExit(1 if problems else 0)
