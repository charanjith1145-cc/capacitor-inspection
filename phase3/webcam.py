"""EXPERIMENTAL webcam inspection: live.py's asynchronous pipeline with the fusion memory.

live.py supplies the capture / tracker / inspector threads and its limits
(1 s unexamined video, 2 s without a frame, 4 s to decide after exit).
Simulation only: no conveyor hardware.
"""
import ipaddress, threading, time
from pathlib import Path
from urllib.parse import urlsplit
import cv2, numpy as np
import live
from evidence import extract, dedup
from fusion import BoxMemory
from shadow_verify import ShadowVerifier, log as shadow_log

SHADOW_DIR = Path(__file__).resolve().parent / 'shadow_log'



def phone_url(text):
    """Accept only an http stream on the local network, e.g. 192.168.1.5:8080 (IP Webcam app)."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError('Enter the address shown by IP Webcam')
    text = text.strip()
    u = urlsplit(text if '://' in text else 'http://' + text)
    try:
        ip = ipaddress.ip_address(u.hostname or '')
        port = u.port or 8080
    except ValueError:
        raise ValueError('Address must look like 192.168.1.5:8080')
    if u.scheme != 'http' or not ip.is_private or u.username:
        raise ValueError('Use a local network http address without a login')
    return f'http://{ip}:{port}/video'


class Camera(live.CameraSource):
    """live.CameraSource (USB camera number or phone stream URL) that reports when it is released."""
    def __init__(self, index):
        super().__init__(index)
        self.released = threading.Event()

    def frames(self, stop):
        try:
            yield from super().frames(stop)
        finally:
            self.released.set()


class Lifecycle(live.Lifecycle):
    def __init__(self, on_exit):
        super().__init__(5, on_exit)
        self.memory, self.why = {}, {}
        self.hook = None        # called with (track, memory, record) after each verdict; shadow mode only

    def update(self, frame, found, shape):
        track = super().update(frame, found, shape)
        t = self.track
        if t and t.ambiguous and t.id not in self.why:    # say what made the identity unsure
            self.why[t.id] = ('more than one box-like shape in view at once: another box or a background object. '
                              'Keep one box in view until it has fully left') if len(found) > 1 else \
                'the box jumped too far between frames (moved fast or was swapped)'
        # A box lifted or swapped out of view would otherwise hand its evidence to the next one.
        if not self.continuous and not found and t and t.result is None and not t.exit_seen and t.missed >= self.gap:
            self.faults.append('Box left view before a verified exit')
        return track

    def decide(self, job, failure=None):
        t = job['track']
        m = self.memory.get(t.id) or BoxMemory()
        status, reason = m.verdict()
        if t.ambiguous:
            status, reason = 'UNCERTAIN', 'box identity ambiguous: ' + self.why.get(t.id, 'unknown cause')
        elif not job['exit_seen']:
            status, reason = 'UNCERTAIN', 'box exit not verified'
        if failure:
            status, reason = 'UNCERTAIN', failure
        t.result = dict(box_id=t.id, status=status, reason=reason, confirmed=len(m.confirmed()),
                        frames=m.frames, stop_requested=status != 'PASS',
                        decision_latency_s=round(time.monotonic() - job['exited'], 2))
        self.records.append(t.result)
        if self.hook:
            self.hook(t, m, t.result)
        return t.result


class Session(live.Session):
    MAX_BUFFER = 2          # full views waiting for the capacitor model

    def __init__(self, source, box_model, cap_model, draw, continuous=False, shadow=False, shadow_cfg=None, **kw):
        super().__init__(source, box_model, cap_model, **kw)
        self.life = Lifecycle(self._on_exit)
        if isinstance(source, live.CameraSource):
            self.STRIDE = 1         # a phone stream can arrive at 2-5 fps: examine every frame that does arrive
        # Off by default: an uncertain box latches a stop. On (camera only): each box gets its
        # own verdict and the simulated conveyor keeps running (from the live-camera pull request).
        self.life.continuous = continuous
        # Shadow verification (phase3/shadow_verify.py): logs extra evidence, never changes a verdict.
        self.shadow, self.shadow_cfg, self.shadow_ms, self.shadow_errors = shadow, shadow_cfg, [], []
        self.shadow_v, self.shadow_records = {}, []
        if shadow:
            self.life.hook = self._shadow_done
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
        if self.shadow:
            self._shadow_update(track.id, memory, quad, dets)

    def _shadow_update(self, box_id, memory, quad, dets):
        try:                        # the extra checks must never be able to break the inspection
            v = self.shadow_v.setdefault(box_id, ShadowVerifier(self.shadow_cfg))
            v.update(memory, quad, dets)
            self.shadow_ms.append(v.ms[-1])
        except Exception as e:
            self.shadow_errors.append(f'update: {e}')

    def _shadow_done(self, track, memory, record):
        try:
            v = self.shadow_v.pop(track.id, None) or ShadowVerifier(self.shadow_cfg)
            out = dict(box_id=track.id, run=self.run_id, source=self.source.name, **v.summary(memory, record['status']))
            self.shadow_records.append(out)
            SHADOW_DIR.mkdir(exist_ok=True)
            shadow_log(SHADOW_DIR / f'live_{self.run_id}.jsonl', out)
        except Exception as e:
            self.shadow_errors.append(f'summary: {e}')

    def _preview(self):
        return False        # live.py's idle estimate is not used: every full view goes through fusion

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
            conveyor = 'STARTING' if self.phase == 'loading' else 'STOP' if self.phase == 'complete' else base['conveyor']
            status, level = self.banner()
            if status.startswith('FULL BOX') and same:
                status = f"FULL BOX - last counted frame: {a['current']}"
            level = {(0, 140, 0): 'ok', (0, 120, 220): 'warn', (0, 0, 220): 'bad'}.get(level, 'idle')
            memory = self.life.memory.get(box_id)
            fields = dict(
                box_id=box_id, record=record, conveyor=conveyor, status=status, level=level,
                current=a['current'] if same else None,
                confirmed=len(memory.confirmed()) if memory else 0,
                retained=a['retained'] if same else None,
                detections='live inference',
                timing=dict(camera_fps=base['camera_fps'], box_ms=base['box_ms'],
                            capacitor_ms=base['capacitor_ms'], frame_to_overlay_ms=base['processing_latency_ms'],
                            overlay_age_s=round(time.monotonic() - a['wall'], 1) if a else None))
            latest = self.latest[2] if self.latest else None
        return fields, latest, a['image'] if same else None
