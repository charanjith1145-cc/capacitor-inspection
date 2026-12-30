"""Safety check: fusion alone vs fusion plus the existing verifier, with an injected false detection."""
import json
from pathlib import Path
import numpy as np
from compare import NAMES, run, emptiest
from fusion import BoxMemory, plane, project, MIN_FRAMES

HERE = Path(__file__).resolve().parent
load = lambda n: json.loads((HERE / 'det' / f'{n}.json').read_text())
alone = lambda m: m.frames >= MIN_FRAMES and len(m.confirmed()) == 50 and not m.unresolved()

print('real footage: fusion alone / final verdict')
for name in NAMES:
    if load(name):
        m = run(load(name))[0]
        print(f'  {name[6:]:18s} {alone(m)!s:5} {m.verdict()[0]}')
print('false detection on a 49 box, false PASS out of 5 seeds: fusion alone / final verdict')
for name in ('white_49_arranged', 'white_49_jumbled', 'white_49_fast'):
    rows = load(name)
    spot = emptiest(run(rows)[0])[0]
    out = []
    for rate in (.1, .2, .3, .5, .8, 1.0):
        res = [run(rows, spot, rate, s)[0] for s in range(5)]
        out.append(f"{rate:.0%}:{sum(map(alone, res))}/{sum(m.verdict()[0] == 'PASS' for m in res)}")
    print(f'  {name[6:]:18s}', '  '.join(out))
