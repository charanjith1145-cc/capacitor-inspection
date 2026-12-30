"""Pooled totals, and sensitivity of the edge margin (tuned on seen data: not independent)."""
import json,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path[:0]=[str(HERE),str(ROOT),str(ROOT/'experiments')]
import harness,boxfix,bench_args
import auto_box_replay as A
res=[json.loads(p.read_text()) for p in (HERE/'results').glob('*.json')]
for k in ('boxrot','boxrot_edge','wholerot','wholerot_edge'):
    n=sum(r[k]['full'] for r in res);e=sum(r[k]['full']*(r[k]['exact'] or 0) for r in res)
    print(f"{k:14s} videos={len(res)} full={n} exact={e/n:.1%} over={sum(r[k]['over'] for r in res)}")
rot=[json.loads(p.read_text()) for p in (ROOT/'benchmark_white').glob('white_*_rot.json')]
box,cap=harness.load_models()
for m in (.025,.05,.065,.08,.10):
    boxfix.MARGIN_OF_LONG_SIDE=m;A.openings=boxfix.openings
    r,_=A.run(ROOT/harness.VIDEOS['white_50_confirmed'],box,cap,bench_args.ARGS,False);box.save();cap.save()
    x=r['records'][0]
    short=[(f['raw']==d['truth'],boxfix.clearance_ok(f['quad'],(474,850))) for d in rot if d['name'].startswith('white_48_arranged') for f in d['frames']]
    kept=[a for a,b in short if b]
    print(f"margin {m:.3f}: confirmed_50 {x['status']} calls={r.get('capacitor_calls')} | 48_arranged kept {len(kept)}/{len(short)} exact={np.mean(kept):.1%}")
