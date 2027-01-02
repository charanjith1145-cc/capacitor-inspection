"""Offline evaluation of the shadow checks on cached per-frame detections (no model inference).

    python phase3/shadow_eval.py [--sweep] [--out shadow_eval.json]

Split (from benchmark_white/PLAN.md; the held-out part is NOT truly independent: same session and camera):
  tune      50_arranged 50_fast 49_jumbled 49_jumbled_fast 48_jumbled 48_jumbled_fast
  validate  49_arranged 49_fast
  held-out  50_jumbled 50_jumbled_fast 48_arranged 48_fast
Thresholds are only ever chosen on `tune`. `--sweep` shows that choice.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fusion import BoxMemory
from shadow_verify import ShadowVerifier, DEFAULTS, holes, pair_distances

SPLIT = {**{n: 'tune' for n in ('50_arranged', '50_fast', '49_jumbled', '49_jumbled_fast', '48_jumbled', '48_jumbled_fast')},
         **{n: 'validate' for n in ('49_arranged', '49_fast')},
         **{n: 'held-out' for n in ('50_jumbled', '50_jumbled_fast', '48_arranged', '48_fast')}}
CHECKS = DEFAULTS['checks']


def rows_of(name):
    path = HERE / 'det' / f'white_{name}.json'
    return json.loads(path.read_text())


def run_box(rows, cfg=None, inject=None, seed=0):
    """Feed one box's frames to a fresh memory and a fresh verifier. inject(dets, rng, row) may edit detections."""
    rng = np.random.default_rng(seed)
    memory, shadow = BoxMemory(), ShadowVerifier(cfg)
    for r in rows:
        dets = [tuple(d) for d in r['det']]
        if inject:
            dets = inject(dets, rng, r)
        memory.add(r['quad'], dets)
        shadow.update(memory, r['quad'], dets)
    verdict = memory.verdict()[0]
    return memory, shadow, shadow.summary(memory, verdict)


def table(cfg=None):
    out = {}
    for name in SPLIT:
        rows = rows_of(name)
        if not rows:
            out[name] = None
            continue
        memory, shadow, s = run_box(rows, cfg)
        out[name] = dict(split=SPLIT[name], truth=int(name.split('_')[0]), frames=len(rows), **{k: s[k] for k in (
            'original_verdict', 'original_count', 'proposed_count', 'proposed_verdict', 'conflicts', 'confidence',
            'min_neighbour', 'hole_count', 'hole_radius', 'coverage', 'scale_ratio', 'layout', 'frames_with_large',
            'frames_with_small', 'dup_tracks', 'check_ms_median', 'check_ms_p95')})
    return out


def method_report(t):
    """Per check and split: how often it flags true-50 boxes (false-STOP risk) and under-filled boxes."""
    rep = {}
    for c in CHECKS:
        rep[c] = {}
        for split in ('tune', 'validate', 'held-out', 'all'):
            rows = [v for v in t.values() if v and (split == 'all' or v['split'] == split)]
            full = [v for v in rows if v['truth'] == 50]
            short = [v for v in rows if v['truth'] < 50]
            rep[c][split] = dict(flags_on_50=f"{sum(c in v['conflicts'] for v in full)}/{len(full)}",
                                 flags_on_short=f"{sum(c in v['conflicts'] for v in short)}/{len(short)}")
    return rep


def sweep():
    print('tuning sweep on the tune split only (50 boxes must stay unflagged; higher is more sensitive)')
    for key, values in (('hole_frac', (.30, .35, .40, .45, .50)), ('dup_dist', (.60, .70, .75, .80)), ('size_tol', (.15, .20, .25, .30))):
        for v in values:
            t = table({key: v})
            tune = [x for x in t.values() if x and x['split'] == 'tune']
            chk = {'hole_frac': 'holes', 'dup_dist': 'duplicate', 'size_tol': 'size'}[key]
            on50 = sum(chk in x['conflicts'] for x in tune if x['truth'] == 50)
            short = sum(chk in x['conflicts'] for x in tune if x['truth'] < 50)
            print(f'  {key}={v:<5} flags on tune 50-boxes {on50}/2, on tune short boxes {short}/{sum(x["truth"] < 50 for x in tune)}')


def synthetic():
    """Injected faults on real frames. Truth is known because we made the fault."""
    res = {}
    arranged49, arranged50 = rows_of('49_arranged'), rows_of('50_arranged')

    def duplicate(offset, share):
        def f(dets, rng, row):
            sup = [d for d in dets if d[3]]
            if sup and rng.random() < share:
                x, y, r, _ = sup[rng.integers(len(sup))]
                a = rng.uniform(0, 6.28)
                dets = dets + [(x + offset * 2 * r * np.cos(a), y + offset * 2 * r * np.sin(a), r, True)]
            return dets
        return f

    def merged(dets, rng, row):               # the same two physical neighbours (box-plane position) become one circle
        from fusion import plane, project
        sup = [d for d in dets if d[3]]
        at = project(plane(row['quad']), [(d[0], d[1]) for d in sup])
        i = int(np.argmin(np.linalg.norm(at, axis=1)))                    # capacitor at the box's first corner
        right = [k for k in range(len(sup)) if k != i and abs(at[k][1] - at[i][1]) < 40 and at[k][0] > at[i][0]]
        j = min(right, key=lambda k: at[k][0])                            # its neighbour along the same line
        a, b = sup[i], sup[j]
        m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, 1.9 * a[2], True)
        return [d for d in dets if d != a and d != b] + [m]

    def extra(dets, rng, row):                # a 51st circle where there is free space
        sup = [d for d in dets if d[3]]
        return dets + [(max(d[0] for d in sup) + 3 * sup[0][2], np.mean([d[1] for d in sup]), sup[0][2], True)]
    cases = [('49 + duplicate outline at 0.60 D (60% of frames)', arranged49, duplicate(.60, .6), 49),
             ('49 + duplicate outline at 0.65 D (60% of frames)', arranged49, duplicate(.65, .6), 49),
             ('49 + duplicate outline at 0.75 D (60% of frames)', arranged49, duplicate(.75, .6), 49),
             ('50 with two neighbours merged into one circle', arranged50, merged, 50),
             ('50 + a 51st capacitor', arranged50, extra, 51)]
    for label, rows, inj, truth in cases:
        got = []
        for seed in range(5):
            memory, shadow, s = run_box(rows, None, inj, seed)
            got.append(dict(count=s['original_count'], verdict=s['original_verdict'], proposed=s['proposed_verdict'],
                            conflicts=s['conflicts']))
        res[label] = dict(truth=truth, runs=got, existing_false_pass=sum(g['verdict'] == 'PASS' and truth != 50 for g in got),
                          shadow_false_pass=sum(g['proposed'] == 'PASS' and truth != 50 for g in got),
                          flagged=sum(bool(g['conflicts']) for g in got),
                          by_check={c: sum(c in g['conflicts'] for g in got) for c in CHECKS})
    # ghost at the emptiest spot of a 49 box: it fills the hole, so empty-space checks cannot object
    from compare import emptiest, run as ghost_run
    spot = emptiest(ghost_run(arranged49)[0])[0]
    ghosts = []
    for rate in (.5, .8, 1.0):
        passed = flagged = 0
        for seed in range(5):
            m, rr = None, None
            rng = np.random.default_rng(seed)
            memory, shadow = BoxMemory(), ShadowVerifier()
            from fusion import plane, project
            for r in arranged49:
                det = [tuple(d) for d in r['det']]
                if rng.random() < rate and det:
                    x, y = project(np.linalg.inv(plane(r['quad'])), [spot])[0]
                    det.append((float(x), float(y), float(np.median([d[2] for d in det])), True))
                memory.add(r['quad'], det)
                shadow.update(memory, r['quad'], det)
            s = shadow.summary(memory, memory.verdict()[0])
            passed += s['original_verdict'] == 'PASS'
            flagged += bool(s['conflicts'])
        ghosts.append(dict(rate=rate, existing_pass=f'{passed}/5', shadow_flagged=f'{flagged}/5'))
    res['ghost in the empty slot of a 49 box'] = ghosts
    # consecutive boxes: separate memory and separate verifier per box
    a, b = run_box(arranged50)[2], run_box(arranged49)[2]
    res['consecutive boxes (50 then 49)'] = dict(first=(a['original_count'], a['proposed_verdict']),
                                                 second=(b['original_count'], b['proposed_verdict'], b['conflicts']))
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--sweep', action='store_true')
    ap.add_argument('--out', default='shadow_eval.json')
    a = ap.parse_args()
    if a.sweep:
        sweep()
    t = table()
    print('\nvideo               split     truth  existing (count)     proposed (count)  conflicts')
    for n, v in t.items():
        if v:
            print(f"{n:18s}  {v['split']:9s} {v['truth']:4d}   {v['original_verdict']:9s} ({v['original_count']:2d})     "
                  f"{v['proposed_verdict']:5s} ({v['proposed_count']:2d})        {','.join(v['conflicts']) or '-'}   "
                  f"hole_r={v.get('hole_radius')} min_nn={v.get('min_neighbour')} scale={v.get('scale_ratio')} layout={'regular' if v.get('layout', {}).get('regular') else 'irregular'}")
        else:
            print(f'{n:18s}  no full-box frames')
    rep = method_report(t)
    print('\nper check: flags on 50-boxes (false-STOP risk) / flags on short boxes (sensitivity)')
    for c, by in rep.items():
        print(f"  {c:9s} " + '  '.join(f"{s}: {v['flags_on_50']} / {v['flags_on_short']}" for s, v in by.items()))
    syn = synthetic()
    print('\nsynthetic faults on real frames (5 seeds each)')
    for k, v in syn.items():
        print(' ', k, '->', json.dumps(v if not isinstance(v, dict) or 'runs' not in v else
                                       {x: y for x, y in v.items() if x != 'runs'}))
    print('\n(by_check = runs out of 5 flagged by that check alone; compare with the same box WITHOUT the fault)')
    base = {n: run_box(rows_of(n))[2]['conflicts'] for n in ('49_arranged', '50_arranged')}
    print('  unmodified boxes: ', base)
    (HERE / a.out).write_text(json.dumps(dict(table=t, methods=rep, synthetic=syn, defaults={k: v for k, v in DEFAULTS.items()}), indent=1, default=str))
