"""Compare box-detection configurations on the 12 videos, reusing cached outputs.

usage: python phase2/evaluate.py NAME
"""
import json, pickle, sys
from pathlib import Path
import cv2, numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / 'experiments'), str(ROOT / 'benchmark_white')]
import harness, bench, boxfix
import auto_box_replay as A

CACHE = ROOT / 'benchmark_white' / 'cache'


def cached(name):
    """Box outputs come from the rotated cache (same pixels), capacitor from the native one."""
    harness.CACHE = CACHE
    box, cap = harness.load_models()
    for m, f in ((box, f'{name}_rot_box.pkl'), (cap, f'{name}_cap.pkl')):
        m.path = CACHE / f
        m.data = pickle.loads(m.path.read_bytes()) if m.path.exists() else {}
    return box, cap


def stats(frames, truth):
    n = len(frames)
    return dict(full=n, exact=round(float(np.mean([f['raw'] == truth for f in frames])), 3) if n else None,
                exact_filtered=round(float(np.mean([f['supported'] == truth for f in frames])), 3) if n else None,
                over=sum(f['raw'] > truth for f in frames),
                median=float(np.median([f['raw'] for f in frames])) if n else None)


def verdict(report):
    r = report['records'][0] if report['records'] else {}
    return dict(status=r.get('status'), calls=report.get('capacitor_calls', 0), agree=r.get('agree'),
                ids=report['unique_ids'])


def main(name):
    truth = int(name.split('_')[1])
    path = ROOT / 'datasets' / f'{name}.mp4'
    size = (474, 850)
    out = {}
    # A: capacitor on native frames, box via orientation adapter (+/- edge rule)
    box, cap = cached(name)
    video = cv2.VideoCapture(str(path))
    fps, frame, rows = video.get(cv2.CAP_PROP_FPS), 0, []
    while True:
        ok, im = video.read()
        if not ok:
            break
        frame += 1
        if (frame - 1) % 3:
            continue
        found = boxfix._openings(boxfix.OrientedBoxModel(box), im)
        if len(found) != 1 or not found[0].full:
            continue
        o = found[0]
        s, _ = A.observation(cap, im, o, frame, fps, 1280, .6)
        rows.append(dict(raw=s['raw'], supported=s['supported'], clear=boxfix.clearance_ok(o.quad, im.shape)))
    cap.save(); box.save()
    out['boxrot'] = stats(rows, truth)
    out['boxrot_edge'] = stats([r for r in rows if r['clear']], truth)
    out['boxrot_removed'] = stats([r for r in rows if not r['clear']], truth)
    A.openings = boxfix.openings
    report, _ = A.run(path, box, cap, bench.ARGS, False)
    cap.save(); box.save()
    A.openings = boxfix._openings
    out['boxrot_edge']['pipeline'] = verdict(report)
    # B: whole frame rotated (cached) with the edge rule
    rot = json.loads((ROOT / 'benchmark_white' / f'{name}_rot.json').read_text())
    shape = (474, 850)
    out['wholerot'] = stats(rot['frames'], truth)
    out['wholerot_edge'] = stats([f for f in rot['frames'] if boxfix.clearance_ok(f['quad'], shape)], truth)
    out['wholerot_removed'] = stats([f for f in rot['frames'] if not boxfix.clearance_ok(f['quad'], shape)], truth)
    rbox, rcap = bench.models_for(f'{name}_rot')
    bench.Rotated.real = cv2.VideoCapture
    cv2.VideoCapture = bench.Rotated
    A.openings = boxfix.openings
    report, _ = A.run(path, rbox, rcap, bench.ARGS, False)
    cv2.VideoCapture = bench.Rotated.real
    A.openings = boxfix._openings
    out['wholerot_edge']['pipeline'] = verdict(report)
    (HERE / 'results').mkdir(exist_ok=True)
    (HERE / 'results' / f'{name}.json').write_text(json.dumps(out, indent=1))
    f = lambda k: (lambda s: f"full={s['full']} exact={s['exact']} over={s['over']}")(out[k])
    print(f"{name}\n  box-only rot : {f('boxrot')} | +edge: {f('boxrot_edge')} {out['boxrot_edge']['pipeline']}"
          f"\n  whole rot    : {f('wholerot')} | +edge: {f('wholerot_edge')} {out['wholerot_edge']['pipeline']}"
          f"\n  removed by edge rule (box-only): {f('boxrot_removed')}", flush=True)


if __name__ == '__main__':
    for n in sys.argv[1:]:
        main(n)
