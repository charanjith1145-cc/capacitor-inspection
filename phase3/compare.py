"""Old verdict vs fusion, plus a false-detection stress test on underfilled boxes."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import fusion
from fusion import BoxMemory, plane, project

NAMES = [f'white_{n}_{s}' for n in (50, 49, 48) for s in ('arranged', 'jumbled', 'fast', 'jumbled_fast')]


def run(rows, ghost=None, rate=0.0, seed=0):
    """ghost: a box-plane position that receives a false detection with probability `rate`."""
    m, rng, peak = BoxMemory(), np.random.default_rng(seed), 0
    for r in rows:
        det = [tuple(d) for d in r['det']]
        if ghost is not None and rng.random() < rate and det:
            x, y = project(np.linalg.inv(plane(r['quad'])), [ghost])[0]
            det.append((float(x), float(y), float(np.median([d[2] for d in det])), True))
        m.add(r['quad'], det)
        peak = max(peak, len(m.confirmed()))
    return m, peak


def emptiest(m):
    pts = np.float32([t['pos'] for t in m.confirmed()])
    lo, hi = pts.min(0), pts.max(0)
    grid = np.float32([(x, y) for x in np.linspace(lo[0], hi[0], 60) for y in np.linspace(lo[1], hi[1], 30)])
    d = np.linalg.norm(grid[:, None] - pts[None], axis=2).min(1)
    return grid[d.argmax()], float(d.max() / m.radius)


if __name__ == '__main__':
    print('video              frames | old: exact% verdict | fusion: confirmed tentative(unresolved) verdict')
    mem = {}
    for name in NAMES:
        truth = int(name.split('_')[1])
        rows = json.loads((HERE / 'det' / f'{name}.json').read_text())
        old = json.loads((ROOT / 'phase2/results' / f'{name}.json').read_text())['boxrot_edge']
        m, peak = run(rows)
        mem[name] = (rows, m)
        verdict, why = m.verdict() if rows else ('UNCERTAIN', 'no full-box frames')
        flag = '  <-- FALSE PASS' if verdict == 'PASS' and truth != 50 else ''
        print(f"{name[6:]:18s} {len(rows):3d} | {'-' if old['exact'] is None else format(old['exact'], '.0%'):>4s} "
              f"{old['pipeline']['status']:9s} | {len(m.confirmed()):2d} (peak {peak}) {len(m.tracks) - len(m.confirmed())}({len(m.unresolved())}) "
              f"{verdict}: {why}{flag}")
    print('\nfalse-detection stress (a ghost added at the emptiest spot of a 49 box; verdicts over 5 seeds)')
    for name in [n for n in NAMES if n.startswith('white_49')]:
        rows, m = mem[name]
        if len(rows) < fusion.MIN_FRAMES:
            print(f'  {name}: too few frames to ever pass')
            continue
        spot, clear = emptiest(m)
        out = []
        for rate in (.05, .1, .2, .3, .5, .8):
            res = [run(rows, spot, rate, s)[0] for s in range(5)]
            out.append(f"{rate:.0%}:{sum(r.verdict()[0] == 'PASS' for r in res)}/5")
        print(f'  {name[6:]:18s} gap={clear:.1f} radii  false PASS at ghost rate ' + '  '.join(out))
