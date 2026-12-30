"""EXPERIMENTAL webcam inspection: live.py's asynchronous pipeline with the fusion memory.

live.py supplies the capture / tracker / inspector threads and its limits
(1 s unexamined video, 2 s without a frame, 4 s to decide after exit).
Simulation only: no conveyor hardware.
"""
import threading, time
import cv2, numpy as np
import live
from evidence import extract, dedup
from fusion import BoxMemory

OPEN_S = 20.0           # a camera may take this long to deliver its first frame


class Camera(live.CameraSource):
    def __init__(self, index):
        super().__init__(index)
        self.released = threading.Event()

    def frames(self, stop):
        cap = cv2.VideoCapture(self.index)
        try:
            if not cap.isOpened():
                raise IOError('Camera could not be opened')
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            start, n = None, 0
            while not stop.is_set():
                ok, im = cap.read()
                if not ok:
                    raise IOError('Camera disconnected: frame read failed')
                start = start or time.monotonic()
                n += 1
                yield n, time.monotonic() - start, im
        finally:
            cap.release()
            self.released.set()


class Lifecycle(live.Lifecycle):
    def __init__(self, on_exit):
        super().__init__(5, on_exit)
        self.memory = {}

    def update(self, frame, found, shape):
        track = super().update(frame, found, shape)
        t = self.track
        # A box lifted or swapped out of view would otherwise hand its evidence to the next one.
        if not found and t and t.result is None and not t.exit_seen and t.missed >= self.gap:
            self.faults.append('Box left view before a verified exit')
        return track

    def decide(self, job, failure=None):
        t = job['track']
        m = self.memory.get(t.id) or BoxMemory()
        status, reason = m.verdict()
        if t.ambiguous:
            status, reason = 'UNCERTAIN', 'box identity ambiguous'
        elif not job['exit_seen']:
            status, reason = 'UNCERTAIN', 'box exit not verified'
        if failure:
            status, reason = 'UNCERTAIN', failure
        t.result = dict(box_id=t.id, status=status, reason=reason, confirmed=len(m.confirmed()),
                        frames=m.frames, stop_requested=status != 'PASS',
                        decision_latency_s=round(time.monotonic() - job['exited'], 2))
        self.records.append(t.result)
        return t.result


class Session(live.Session):
    MAX_BUFFER = 2          # full views waiting for the capacitor model

    def __init__(self, source, box_model, cap_model, draw, **kw):
        super().__init__(source, box_model, cap_model, **kw)
        self.life = Lifecycle(self._on_exit)
        self.draw = draw
        self.analysed = None        # the frame that was counted, with its own circles

    def _trim(self, buf):
        """Queue full: discard the stalest view, so what is counted stays recent."""
        while len(buf) > self.MAX_BUFFER:
            buf.pop(0)
            self.stats['views_not_analysed'] += 1

    def _next_view(self):
        """Oldest first: the memory needs frames in time order."""
        tracks = [job['track'] for job in self.pending] + [self.life.track]
        for t in tracks:
            if t and self.buffers.get(t.id):
                return t, self.buffers[t.id].pop(0)
        return None

    def _analyse(self, track, view):
        quad = view['opening'].quad
        wide = (quad.mean(0) + (quad - quad.mean(0)) * 1.035).astype(np.float32)
        start = time.perf_counter()
        cs = dedup(extract(self.cap, view['image'], wide, 1280, .6), strict=True)[0]
        ms = (time.perf_counter() - start) * 1000
        dets = [(c.x, c.y, c.r, c.supported) for c in cs]
        image = view['image'].copy()
        with self.lock:
            memory = self.life.memory.setdefault(track.id, BoxMemory())
            assigned = memory.add(quad, dets, view['time'])
            self.draw(image, memory.H, memory, assigned, dets)
            now = time.monotonic()
            self.cap_ms.append(ms)
            self.latency_ms.append((now - view['wall']) * 1000)
            self.analysed = dict(image=image, seq=view['seq'], box_id=track.id, wall=view['wall'],
                                 current=sum(d[3] for d in dets), confirmed=len(memory.confirmed()),
                                 retained=len(memory.retained()))

    def _watchdog(self):
        if self.latest is None and time.monotonic() - self.last_wall < OPEN_S:
            return
        super()._watchdog()

    def snapshot(self):
        """(dashboard fields, latest camera frame, analysed frame)."""
        base = self.state()
        with self.lock:
            a, t = self.analysed, self.life.track
            box_id = t.id if t else a['box_id'] if a else None
            same = a is not None and a['box_id'] == box_id
            record = base['records'][-1] if base['records'] else None
            if self.life.faults:        # show the first cause, not its consequences
                record = dict(box_id=box_id or '-', status='STOP', reason=self.life.faults[0])
            conveyor = base['conveyor'] if self.phase != 'loading' else 'STARTING'
            memory = self.life.memory.get(box_id)
            fields = dict(
                box_id=box_id, record=record, conveyor=conveyor,
                current=a['current'] if same else None,
                confirmed=len(memory.confirmed()) if memory else 0,
                retained=a['retained'] if same else None,
                detections='live inference',
                timing=dict(camera_fps=base['camera_fps'], box_ms=base['box_ms'],
                            capacitor_ms=base['capacitor_ms'], frame_to_overlay_ms=base['processing_latency_ms'],
                            overlay_age_s=round(time.monotonic() - a['wall'], 1) if a else None))
            latest = self.latest[2] if self.latest else None
        return fields, latest, a['image'] if same else None
