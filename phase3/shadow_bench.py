"""Live pipeline benchmark: models + webcam.Session on recorded video played at 1x as the camera.

    python phase3/shadow_bench.py --out baseline_live.json [--shadow off|on|both] [names...]

Per run: verdict, confirmed count, box / capacitor model time, frame-to-overlay lag (median, P95),
decision latency after exit, tracker frames per second, process CPU seconds and peak memory.
'both' alternates off/on per video so that drift hits both. The shadow switch never changes a verdict.
"""
import argparse, json, sys, threading, time
from pathlib import Path
import numpy as np
import psutil
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import demo, webcam, live, harness

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('names', nargs='*')
p.add_argument('--out', required=True)
p.add_argument('--shadow', choices=('off', 'on', 'both'), default='off')
args = p.parse_args()
ROOT = demo.ROOT
paths = {f.stem: f for d in ('datasets', 'samples') for f in sorted((ROOT / d).glob('*.mp4'))}
paths.update({k: ROOT / v for k, v in harness.VIDEOS.items() if k.startswith('blue_full')})
models = demo.inspect_video.models(4)
demo.boxfix.apply()
proc = psutil.Process()
pct = lambda v, q: round(float(np.percentile(v, q))) if len(v) else None
rows = []
for name in args.names or list(paths):
    for mode in (('off', 'on') if args.shadow == 'both' else (args.shadow,)):
        kw = dict(shadow=True) if mode == 'on' else {}
        s = webcam.Session(live.FileSource([paths[name]]), *models, draw=demo.draw, **kw)
        peak, done = [0], threading.Event()

        def watch():
            while not done.wait(.25):
                peak[0] = max(peak[0], proc.memory_info().rss)
        threading.Thread(target=watch, daemon=True).start()
        cpu0, wall0 = sum(proc.cpu_times()[:2]), time.monotonic()
        s.start()
        s.thread.join()
        done.set()
        wall = time.monotonic() - wall0
        r = s.life.records
        rows.append(dict(
            video=name, shadow=mode, video_s=round(s.source.total / s.source.fps, 1), wall_s=round(wall, 1),
            box_ms_med=pct(s.box_ms, 50), box_ms_p95=pct(s.box_ms, 95),
            capacitor_ms_med=pct(s.cap_ms, 50), capacitor_ms_p95=pct(s.cap_ms, 95),
            lag_ms_med=pct(s.latency_ms, 50), lag_ms_p95=pct(s.latency_ms, 95),
            tracker_fps=round(s.stats['tracked_frames'] / wall, 1), counted=len(s.cap_ms), discarded=s.stats['views_not_analysed'],
            counts=[x['confirmed'] for x in r], verdicts=[x['status'] for x in r], reasons=[x['reason'] for x in r],
            decision_s=[x['decision_latency_s'] for x in r], faults=list(s.life.faults),
            cpu_s=round(sum(proc.cpu_times()[:2]) - cpu0, 1), peak_rss_mb=round(peak[0] / 2**20),
            shadow_ms_med=pct(getattr(s, 'shadow_ms', []), 50), shadow_ms_p95=pct(getattr(s, 'shadow_ms', []), 95)))
        print(json.dumps(rows[-1]), flush=True)
        (HERE / args.out).write_text(json.dumps(rows, indent=1))
