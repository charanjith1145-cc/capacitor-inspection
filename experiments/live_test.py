"""Real-time runs of the asynchronous pipeline with real models.

usage: python experiments/live_test.py [--occlusion] [--roi] case [case ...]
"""
import json, sys, time
from pathlib import Path
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1])]
from harness import ROOT, VIDEOS
import inspect_video
from live import FileSource, Session

W, U, B = (ROOT / VIDEOS[k] for k in ('white_50_confirmed', 'blue_underfilled', 'blue_full_A'))


class Slow:
    """Overload injection: makes the capacitor model slow."""
    def __init__(self, m, s):
        self.m, self.s = m, s

    def predict(self, *a, **k):
        time.sleep(self.s)
        return self.m.predict(*a, **k)


class Interrupted(FileSource):
    def __init__(self, *a, stall=False, **k):
        super().__init__(*a, **k)
        self.stall = stall

    def frames(self, stop):
        for item in super().frames(stop):
            if item[0] == 120:
                if self.stall:
                    stop.wait(30)
                    return
                raise IOError('Stream interrupted: injected disconnect')
            yield item


CASES = {
    'white_0.5x': lambda: (FileSource([W], .5), 0),
    'white_1x': lambda: (FileSource([W], 1), 0),
    'white_1.5x': lambda: (FileSource([W], 1.5), 0),
    'white_2x': lambda: (FileSource([W], 2), 0),
    'under_0.5x': lambda: (FileSource([U], .5), 0),
    'under_1x': lambda: (FileSource([U], 1), 0),
    'under_2x': lambda: (FileSource([U], 2), 0),
    'white_white_1x': lambda: (FileSource([W, W], 1), 0),
    'white_under_1x': lambda: (FileSource([W, U], 1), 0),
    'blueA_1x': lambda: (FileSource([B], 1), 0),
    'blueA_0.5x': lambda: (FileSource([B], .5), 0),
    'overload': lambda: (FileSource([W], 1), 3.0),
    'disconnect': lambda: (Interrupted([W], 1), 0),
    'stall': lambda: (Interrupted([W], 1, stall=True), 0),
}

if __name__ == '__main__':
    args = sys.argv[1:]
    use_roi = '--roi' in args
    screen = '--screen' in args
    if '--occlusion' in args:
        import variant_registered
        variant_registered.apply()
    box, cap = inspect_video.models(4)
    openvino = '--openvino' in args
    if openvino:
        from ultralytics import YOLO
        cap = YOLO(str(ROOT / 'experiments/ov/capacitor_segmenter_openvino_model'), task='segment')
    verifier = None
    if '--fallback' in args:
        import variant_registered          # registration only; apply() is not called
        verifier = variant_registered.verify
    for name in (a for a in args if not a.startswith('--')):
        source, slow = CASES[name]()
        s = Session(source, box, Slow(cap, slow) if slow else cap, use_roi=use_roi, screen=screen, fallback_verify=verifier)
        t = time.time()
        s.start()
        s.thread.join(180)
        st = s.state()
        st.update(case=name, wall_s=round(time.time() - t, 1), hung=s.thread.is_alive(),
                  occlusion='--occlusion' in args)
        tag = name + ('_fallback' if verifier else '') + ('_ov' if openvino else '') + ('_screen' if screen else '') + ('_roi' if use_roi else '') + ('_occ' if st['occlusion'] else '')
        (ROOT / 'experiments' / f'live_{tag}.json').write_text(json.dumps(st, indent=1))
        recs = [(r['box_id'], r['status'], f"full={r['full_samples']}", f"clean={len(r['clean_50_frames'])}",
                 f"lat={r['decision_latency_s']}s", f"verify={r['verify_ms']}ms", r['reason'][:45])
                for r in st['records']]
        print(f"{tag}: {st['conveyor'] if st['stop_requested'] else 'CONTINUE'} wall={st['wall_s']}s "
              f"calls={st.get('capacitor_calls', 0)} box_ms={st['box_ms']} cap_ms={st['capacitor_ms']} "
              f"proc_lat={st['processing_latency_ms']} faults={st['faults']}")
        for x in st['records']:
            print(f"     views confirmed={x['views_confirmed']} fallback={x['views_fallback']} dropped={x['views_fallback_dropped']}")
        for r in recs:
            print('    ', *r, flush=True)
