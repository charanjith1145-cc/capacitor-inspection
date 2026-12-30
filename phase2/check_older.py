"""Older videos: current pipeline vs. with the box corrections (cached where possible)."""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / 'experiments')]
import harness, bench_args, boxfix  # noqa: E402
import auto_box_replay as A

box, cap = harness.load_models()
base = json.loads((ROOT / 'experiments/baseline.json').read_text())
A.openings = boxfix.openings
for name, rel in harness.VIDEOS.items():
    report, _ = A.run(ROOT / rel, box, cap, bench_args.ARGS, False)
    box.save(); cap.save()
    def short(r):
        x = r['records'][0] if r['records'] else {}
        return f"{x.get('status')} calls={r.get('capacitor_calls', 0)} clean50={len(x.get('clean_50_frames', []))}"
    print(f"{name:22s} before: {short(base[name]['result']):36s} after: {short(report)}", flush=True)
