"""Replay every unique video through the real pipeline with cached model outputs.

The cache is keyed by frame pixels + settings, so filter/verification changes
are compared on identical YOLO detections. Nothing here modifies the app.

usage: python experiments/harness.py [--variant module_name] [--out name]
A variant module may define apply() to monkeypatch evidence/verification.
"""
import argparse, hashlib, importlib, json, pickle, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'experiments')]
CACHE = ROOT / 'experiments' / 'cache'

VIDEOS = {
    'white_50_confirmed': 'samples/confirmed_50.mp4',
    'blue_underfilled': 'samples/suspected_underfilled.mp4',
    'blue_full_A': 'uploads/07525fe030e14800af23c94ba22f5173.mp4',
    'blue_full_B': 'uploads/2fc57953b69545838cdef7b7e1259d8a.mp4',
    'blue_full_C_portrait': 'uploads/ace07d06c8964858a30fd64d7a220782.mp4',
    'white_underfilled': 'uploads/7f34239eb2da4ba78f03780be84ee42a.mp4',
    'grey_underfilled': 'uploads/2be37d6965454ead9e356186cbb54307.mp4',
}


class Arr(np.ndarray):
    pass


class CachedModel:
    def __init__(self, loader, tag):
        self.loader, self.tag, self.model = loader, tag, None
        self.path = CACHE / f'{tag}.pkl'
        self.data = pickle.loads(self.path.read_bytes()) if self.path.exists() else {}
        self.seconds = []

    def predict(self, frame, **kw):
        key = (hashlib.md5(frame.tobytes()).hexdigest(), kw.get('imgsz'), kw.get('conf'))
        if key not in self.data:
            if self.model is None:
                self.model = self.loader()
            t = time.perf_counter()
            r = self.model.predict(frame, **kw)[0]
            self.seconds.append(time.perf_counter() - t)
            empty = r.masks is None or r.boxes is None
            self.data[key] = None if empty else (
                [np.asarray(p) for p in r.masks.xy], r.boxes.cls.tolist(),
                r.boxes.conf.tolist(), r.boxes.xyxy.tolist(), dict(r.names))
        v = self.data[key]
        if v is None:
            return [SimpleNamespace(masks=None, boxes=None, names={})]
        polys, cls, conf, xyxy, names = v
        tl = lambda x: SimpleNamespace(tolist=lambda: list(x))
        return [SimpleNamespace(masks=SimpleNamespace(xy=polys), names=names,
                                boxes=SimpleNamespace(cls=tl(cls), conf=tl(conf), xyxy=tl(xyxy)))]

    def save(self):
        CACHE.mkdir(exist_ok=True)
        self.path.write_bytes(pickle.dumps(self.data))


def load_models():
    import inspect_video
    real = {}

    def get(i):
        def f():
            if not real:
                real['m'] = inspect_video.models(4)
            return real['m'][i]
        return f
    return CachedModel(get(0), 'box'), CachedModel(get(1), 'cap')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--variant')
    p.add_argument('--out', default='baseline')
    p.add_argument('--only', nargs='*')
    a = p.parse_args()
    if a.variant:
        importlib.import_module(a.variant).apply()
    from auto_box_replay import run
    box, cap = load_models()
    args = SimpleNamespace(clear_gap=5, track_stride=3, count_stride=3, box_conf=.55, full_conf=.65,
                           box_imgsz=416, cap_imgsz=1280, cap_conf=.6, verbose=False)
    out = {}
    for name, rel in VIDEOS.items():
        if a.only and name not in a.only:
            continue
        t = time.time()
        report, timeline = run(ROOT / rel, box, cap, args, False)
        box.save(); cap.save()
        out[name] = {'result': report, 'timeline': timeline}
        r = report['records'][0] if report['records'] else {}
        print(f"{name:22s} {r.get('status')!s:9s} stop={report['stop_requested']} ids={report['unique_ids']} "
              f"calls={report.get('capacitor_calls', 0)} clean50={len(r.get('clean_50_frames', []))} "
              f"hist={dict(sorted(r.get('supported_histogram', {}).items()))} {time.time()-t:.0f}s", flush=True)
    dest = ROOT / 'experiments' / f'{a.out}.json'
    dest.write_text(json.dumps(out, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
