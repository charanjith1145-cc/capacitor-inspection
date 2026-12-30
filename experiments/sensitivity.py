"""Perturb each rescue threshold and replay the four videos that reach counting."""
import json, subprocess, sys
from pathlib import Path
HERE = Path(__file__).parent
NAMES = ['white_50_confirmed', 'blue_full_A', 'blue_underfilled', 'white_underfilled', 'grey_underfilled']
CHANGES = dict(WIRE_MIN_S=(80, 100), MIN_WIRE=(.08, .25), MIN_PALE=(.15, .25),
               MIN_PALE_OF_REST=(.45, .65), L_FRACTION=(.62, .78))

if len(sys.argv) > 1:
    name, value = sys.argv[1], float(sys.argv[2])
    sys.path[:0] = [str(HERE), str(HERE.parent)]
    import variant_occlusion, harness
    setattr(variant_occlusion, name, value)
    sys.argv = ['h', '--variant', 'variant_registered', '--out', 'sens_tmp', '--only', *NAMES]
    harness.main()
else:
    for name, values in CHANGES.items():
        for value in values:
            out = subprocess.run([sys.executable, __file__, name, str(value)], capture_output=True, text=True).stdout
            got = json.loads((HERE / 'sens_tmp.json').read_text())
            line = []
            for n in NAMES:
                r = got[n]['result']['records'][0]
                line.append(f"{n}={r['status'][:4]}({len(r['clean_50_frames'])})")
            print(f'{name}={value}: ' + ' '.join(line), flush=True)
    (HERE / 'sens_tmp.json').unlink()
