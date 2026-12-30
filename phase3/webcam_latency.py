"""Live models through the webcam pipeline, recorded videos played at 1x as the camera.

    python phase3/webcam_latency.py [--queues original 5 2 1] [video names...]

'original' is the earlier setup: five slots, dropping middle views to keep them
spread over time. A number drops the oldest view. Queue sizes are interleaved per video so that any thermal drift hits all of them.
Results are written to phase3/queue_results.json.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import demo, webcam, live

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('names', nargs='*')
p.add_argument('--queues', nargs='+', default=[str(webcam.Session.MAX_BUFFER)])
args = p.parse_args()
paths = {f.stem: f for d in ('datasets', 'samples') for f in sorted((demo.ROOT / d).glob('*.mp4'))}

models = demo.inspect_video.models(4)
demo.boxfix.apply()
rows = []
for name in args.names or list(paths):
    for size in args.queues:
        s = webcam.Session(live.FileSource([paths[name]]), *models, draw=demo.draw)
        if size == 'original':
            s.MAX_BUFFER, s._trim = 5, live.Session._trim.__get__(s)
        else:
            s.MAX_BUFFER = int(size)
        s.start()
        s.thread.join()
        r = s.life.records
        med = lambda v: round(float(np.median(v))) if v else None
        rows.append(dict(
            video=name, queue=size, video_s=round(s.source.total / s.source.fps, 1),
            box_ms=med(s.box_ms), capacitor_ms=med(s.cap_ms), lag_ms=med(s.latency_ms),
            lag_max_ms=round(max(s.latency_ms)) if s.latency_ms else None,
            processed=len(s.cap_ms), discarded=s.stats['views_not_analysed'],
            counts=[x['confirmed'] for x in r], verdicts=[x['status'] for x in r],
            reasons=[x['reason'] for x in r], decision_s=[x['decision_latency_s'] for x in r],
            faults=list(s.life.faults)))
        print(json.dumps(rows[-1]), flush=True)
        (HERE / 'queue_results.json').write_text(json.dumps(rows, indent=1))
