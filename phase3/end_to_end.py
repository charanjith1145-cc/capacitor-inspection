"""Run the demo's own pipeline (same function the page uses), unpaced, and save overlay samples."""
import sys, threading
from pathlib import Path
import cv2, numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import demo

shots = []
for name, paths in demo.videos().items():
    log = []

    def keep(im, s):
        log.append(s)
        if name == 'white_50_jumbled' and s['retained'] and len(shots) < 3 and len(log) % 7 == 0:
            shots.append(cv2.resize(im, (474, 850)))
    records = demo.inspect(paths, keep, threading.Event(), pace=False)
    print(f"{name:42s} " + ' ; '.join(f"box {r['box_id']} {r['status']} ({r['confirmed']})" for r in records)
          + f"  conveyor={log[-1]['conveyor']} peak={max(s['confirmed'] for s in log)} det={log[0]['detections']}", flush=True)
if shots:
    cv2.imwrite(str(HERE / 'overlay_samples.jpg'), np.hstack(shots))
