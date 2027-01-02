"""Asynchronous live inspection. Simulation only: no conveyor hardware.

capture thread   reads the source at its own pace, keeps only the newest frame
tracker thread   box detector + lifecycle on the newest frame; watchdogs
inspector thread capacitor model on a small per-box buffer of full views
display          the web server draws the newest frame on demand
Anything that cannot be inspected in time becomes UNCERTAIN and latches a stop.
"""
import sys, threading, time, uuid
from collections import Counter, deque
import cv2, numpy as np
import auto_box_replay as A
from box_replay import ReferenceTracker
from roi import RoiModel


class FileSource:
    """Recorded video(s) played as a camera. Several paths are joined by an empty gap."""
    def __init__(self, paths, speed=1.0, gap_seconds=1.5):
        self.paths, self.speed, self.gap = list(paths), float(speed), gap_seconds
        self.name = ' + '.join(p.name for p in self.paths)
        caps = [cv2.VideoCapture(str(p)) for p in self.paths]
        self.fps = caps[0].get(cv2.CAP_PROP_FPS)
        self.lengths = [int(c.get(cv2.CAP_PROP_FRAME_COUNT)) for c in caps]
        for c in caps:
            c.release()
        if not 1 <= self.fps <= 240:
            raise ValueError('Invalid FPS')
        self.total = sum(self.lengths) + int(self.gap * self.fps) * (len(self.paths) - 1)

    def frames(self, stop):
        start, n, last = time.monotonic(), 0, None
        for i, path in enumerate(self.paths):
            cap = cv2.VideoCapture(str(path))
            decoded = 0
            blank = int(self.gap * self.fps) if i else 0
            try:
                while not stop.is_set():
                    if blank:
                        blank -= 1
                        im = np.full_like(last, np.median(last, axis=(0, 1)))
                    else:
                        ok, im = cap.read()
                        if not ok:
                            break
                        decoded += 1
                    n += 1
                    due = start + (n - 1) / self.fps / self.speed
                    if stop.wait(max(0, due - time.monotonic())):
                        return
                    last = im
                    yield n, (n - 1) / self.fps, im
            finally:
                cap.release()
            if not stop.is_set() and decoded < self.lengths[i] - 2:
                raise IOError('Stream interrupted: video ended early or frame decode failed')


class CameraSource:
    """USB/webcam via OpenCV. An industrial camera needs only the same frames() method."""
    speed, total = 1.0, 0

    def __init__(self, index=0):
        """index: a local camera number, or the URL of a network (phone) stream."""
        self.index, self.fps = index, 30.0
        self.network = isinstance(index, str)
        self.name = 'phone camera' if self.network else f'camera {index}'

    def _open(self):
        if self.network:
            return cv2.VideoCapture(self.index, cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000,
                                                                 cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000])
        # DirectShow opens USB cameras on Windows much faster than the default backend.
        cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW if sys.platform == 'win32' else cv2.CAP_ANY)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))   # full frame rate over USB
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        return cap

    def frames(self, stop):
        cap = self._open()
        try:
            if not cap.isOpened():
                raise IOError(f'Could not open {self.name}')
            fps = cap.get(cv2.CAP_PROP_FPS)
            self.fps = fps if 1 <= fps <= 240 else 30.0
            start, n = None, 0
            while not stop.is_set():
                ok, im = cap.read()
                if not ok:
                    raise IOError('Stream interrupted: camera read failed')
                n += 1
                start = start or time.monotonic()   # clock starts at the first frame
                yield n, time.monotonic() - start, im
        finally:
            cap.release()


class Lifecycle(A.Lifecycle):
    """Same tracking rules; the verdict waits until buffered frames are analysed."""
    def __init__(self, gap, on_exit):
        super().__init__(gap)
        self.on_exit, self.fallback_verify = on_exit, None
        self.continuous, self.ignored = False, 0

    ABSENT = 15             # tracked frames without the box before it is given up

    @property
    def stopped(self):
        """Continuous mode never latches: each box gets its own verdict and the belt goes on."""
        return False if self.continuous else super().stopped

    def update(self, frame, found, shape):
        if self.continuous and len(found) > 1:
            # Background shapes: drop any much smaller than the largest. Two real boxes still count as two.
            largest = max(cv2.contourArea(o.quad) for o in found)
            found = [o for o in found if cv2.contourArea(o.quad) >= .4 * largest]
        t = self.track
        if self.continuous and not found and t and not t.exit_seen and t.missed + 1 >= self.ABSENT:
            self.final(frame, 'disappeared')
            self.track = None
            return None
        return super().update(frame, found, shape)

    def final(self, frame, why):
        t = self.track
        if t and t.result is None:
            if self.continuous and not t.full_seen and t.matched < 20:
                self.ignored += 1           # brief glimpse never seen whole: background, not a box
                t.result = dict(status='IGNORED', stop_requested=False)
                return
            t.result = dict(status='PENDING', stop_requested=False)
            self.on_exit(t, frame, why)

    def decide(self, job, failure=None):
        current, t = self.track, job['track']
        self.track, t.result, t.exit_seen = t, None, job['exit_seen']
        t.observations.sort(key=lambda o: o['time'])   # analysed out of order
        # Identity: an unmatched view counts only between appearance-confirmed views of this box.
        sure = [o['time'] for o in t.observations if not o.get('unconfirmed')]
        dropped = [o for o in t.observations if o.get('unconfirmed')
                   and not (sure and sure[0] < o['time'] < sure[-1])]
        t.observations = [o for o in t.observations if o not in dropped]
        verifier = A.verify
        if self.fallback_verify:
            A.verify = self.fallback_verify
        start = time.perf_counter()
        try:
            A.Lifecycle.final(self, job['frame'], job['why'])
        finally:
            A.verify = verifier
        rec = self.records[-1]
        rec['views_confirmed'] = len(sure)
        rec['views_fallback'] = sum(bool(o.get('unconfirmed')) for o in t.observations)
        rec['views_fallback_dropped'] = len(dropped)
        rec['verify_ms'] = round((time.perf_counter() - start) * 1000, 1)
        rec['decision_latency_s'] = round(time.monotonic() - job['exited'], 2)
        if failure:
            rec.update(status='UNCERTAIN', count=None, stop_requested=True, reason=failure)
        self.track = current
        return rec


class Session:
    MAX_BUFFER = 5          # unanalysed full views kept per box
    STRIDE = 3              # minimum source frames between tracked / buffered views
    MAX_BLIND_S = 1.0       # source time the tracker may miss before a box could slip by
    STALL_S = 2.0           # wall time without a new frame
    OPEN_S = 20.0           # wall time allowed for the first frame (cameras open slowly)

    def __init__(self, source, box_model, cap_model, deadline_s=4.0, use_roi=False,
                 on_done=None, screen=False, fallback_verify=None, continuous=None):
        # EXPERIMENT (off unless a registering verify() is passed): use views ORB cannot match.
        self.fallback_verify = fallback_verify
        self.screen = screen        # experimental: drop unalignable views before buffering
        self.source, self.box, self.on_done = source, box_model, on_done
        self.roi = RoiModel(cap_model) if use_roi else None
        self.cap = self.roi or cap_model
        self.raw_cap = cap_model
        self.deadline = deadline_s / source.speed   # a faster belt leaves less time
        if isinstance(source, CameraSource) and not source.network:
            self.STRIDE = 1          # USB cameras often deliver about 10 fps: use every frame
        self.run_id = uuid.uuid4().hex
        self.lock = threading.RLock()
        self.new_frame = threading.Condition()
        self.work = threading.Condition(self.lock)
        self.stop_event = threading.Event()
        self.life = Lifecycle(5, self._on_exit)
        self.life.fallback_verify = fallback_verify
        # Cameras run continuously by default; recorded videos keep the latched stop.
        self.life.continuous = isinstance(source, CameraSource) if continuous is None else continuous
        self.latest = None          # (seq, source_time, image, wall)
        self.capture_gap = 0.0      # longest wait for a frame since the tracker last ran
        self.now_count = None       # (supported, raw, wall): on-screen estimate only
        self.preview_seq = None
        self.overlay = ([], [])     # openings, capacitor candidates
        self.buffers = {}           # box id -> [candidate]
        self.pending = []           # boxes awaiting a verdict
        self.busy = None            # box id being analysed
        self.phase, self.ended, self.stats = 'loading', False, Counter()
        self.times = {k: deque(maxlen=60) for k in ('capture', 'track', 'inspect')}
        self.box_ms, self.cap_ms, self.latency_ms = [], [], []
        self.thread = threading.Thread(target=self._run, daemon=True)

    # ---- control
    def start(self):
        self.thread.start()

    def stop(self):
        with self.lock:
            if self.phase in ('loading', 'running'):
                self._fault('Inspection stopped by operator before completion'
                            if self.life.track or self.pending or not self.life.records else None)
        self.stop_event.set()

    def _fault(self, reason):
        if reason and reason not in self.life.faults:
            self.life.faults.append(reason)

    # ---- threads
    def _run(self):
        try:
            blank = np.zeros((480, 848, 3), np.uint8)   # first inference is slow: warm up
            self.box.predict(blank, imgsz=416, device='cpu', verbose=False)
            self.raw_cap.predict(blank, imgsz=1280, device='cpu', verbose=False)
            self.phase = 'running'
            self.last_wall = time.monotonic()
            workers = [threading.Thread(target=self._guard, args=(f,), daemon=True)
                       for f in (self._capture, self._track, self._inspect)]
            for w in workers:
                w.start()
            while not self.ended and not self.stop_event.is_set():
                self._watchdog()
                time.sleep(.05)
            self._drain()
        except Exception as e:
            with self.lock:
                self._fault(f'Pipeline error: {e}')
            self._drain()
        finally:
            self.stop_event.set()
            self.phase = 'complete'
            if self.on_done:
                self.on_done(self)

    def _guard(self, target):
        try:
            target()
        except Exception as e:
            with self.lock:
                self._fault(str(e))
            self.ended = True

    def _capture(self):
        for seq, t, im in self.source.frames(self.stop_event):
            now = time.monotonic()
            with self.new_frame:
                if self.latest:
                    self.capture_gap = max(self.capture_gap, now - self.last_wall)
                self.latest, self.last_wall = (seq, t, im, now), now
                self.times['capture'].append(now)
                self.new_frame.notify_all()
        self.ended = True

    def _track(self):
        done_seq, done_time = -self.STRIDE, 0.0
        while not self.stop_event.is_set():
            with self.new_frame:
                if not self.latest or self.latest[0] - done_seq < self.STRIDE:
                    if self.ended:
                        return
                    self.new_frame.wait(.1)
                    continue
                seq, t_src, im, wall = self.latest
            if self.life.stopped:       # latched: show video, inspect nothing
                self.overlay = ([], [])
                done_seq, done_time = seq, t_src
                continue
            if t_src - done_time > self.MAX_BLIND_S:
                with self.lock:
                    if self.capture_gap >= .8 * (t_src - done_time):    # frames stopped arriving; the tracker was idle
                        self._fault(f'Camera stream paused for {self.capture_gap:.1f}s (network or camera); '
                                    f'that video was not examined')
                    else:
                        self._fault(f'Tracker overload: {t_src - done_time:.1f}s of video not examined')
                self.capture_gap = 0.0
                done_time = t_src
                continue
            start = time.perf_counter()
            found = A.openings(self.box, im)
            self.box_ms.append((time.perf_counter() - start) * 1000)
            self.times['track'].append(time.monotonic())
            done_seq, done_time = seq, t_src
            self.capture_gap = 0.0
            quad = None
            with self.lock:
                self.stats['tracked_frames'] += 1
                track = self.life.update(seq, found, im.shape)
                self.overlay = (found, self.overlay[1] if found else [])
                o = found[0] if found else None
                usable = bool(track and o and o.full and not track.ambiguous and track.result is None)
            if usable and self.screen:     # alignment runs on this thread only when screening
                quad = self._align(track, im, o)
            with self.lock:
                if usable and self.screen and quad is None:
                    self.stats['alignment_rejected'] += 1
                    usable = False
                if usable and track.result is None:
                    buf = self.buffers.setdefault(track.id, [])
                    buf.append(dict(seq=seq, time=t_src, image=im, opening=o, quad=quad, wall=wall))
                    self._trim(buf)
                    self.work.notify_all()

    def _trim(self, buf):
        if len(buf) > self.MAX_BUFFER:       # keep views spread over time
            gaps = [buf[i + 1]['seq'] - buf[i - 1]['seq'] for i in range(1, len(buf) - 1)]
            buf.pop(1 + int(np.argmin(gaps)))
            self.stats['views_not_analysed'] += 1

    def _on_exit(self, track, frame, why):
        now = time.monotonic()
        self.pending.append(dict(track=track, frame=frame, why=why, exit_seen=track.exit_seen,
                                 exited=now, due=now + self.deadline))
        self.work.notify_all()

    def _next_view(self):
        for job in self.pending:                       # exited boxes first
            if self.buffers.get(job['track'].id):
                return job['track'], self.buffers[job['track'].id].pop(0)
        t = self.life.track
        if t and t.result is None and self.buffers.get(t.id):
            return t, self.buffers[t.id].pop()         # newest; older stay for later
        return None

    def _inspect(self):
        while not self.stop_event.is_set():
            with self.lock:
                item = None if self.life.stopped else self._next_view()
                if item is None:
                    self._settle()
                    if self.ended:
                        return
                    if not self.life.continuous:
                        self.work.wait(.05)
                        continue
            if item is None:                # idle: count what is visible right now
                if not self._preview():
                    time.sleep(.05)
                continue
            with self.lock:
                track, view = item
                self.busy = track.id
            self._analyse(track, view)
            with self.lock:
                self.busy = None
                self._settle()

    def _preview(self):
        """Count the box in view for the screen. Never used for PASS/UNCERTAIN."""
        with self.lock:
            latest, found = self.latest, self.overlay[0]
        if not latest or not found or latest[0] == self.preview_seq:
            return False
        seq, _, im, _ = latest
        o = max(found, key=lambda x: cv2.contourArea(x.quad))
        if self.roi:
            self.roi.quad = o.quad
        sample, cs = A.observation(self.cap, im, o, seq, self.source.fps, 1280, .6)
        self.preview_seq = seq
        with self.lock:
            self.now_count = (sample['supported'], sample['raw'], time.monotonic())
            self.overlay = (self.overlay[0], cs)
        return True

    def _align(self, track, im, o):
        self.align_state = None
        if track.reference is None:
            try:
                track.reference = ReferenceTracker(im, o.quad, True)
                return o.quad
            except ValueError:
                return None
        loc, state, _ = track.reference.locate(im)
        self.align_state = state
        if loc is None or state != 'FULL':
            return None
        inter, _ = cv2.intersectConvexConvex(loc[0], o.quad)
        union = cv2.contourArea(loc[0]) + cv2.contourArea(o.quad) - inter
        return loc[0] if inter / max(1, union) >= .72 else None

    def _analyse(self, track, view):
        im, o = view['image'], view['opening']
        quad = view['quad'] if self.screen else self._align(track, im, o)
        unconfirmed = False
        if quad is None:
            # Only "no match" may fall back; a contradicting match is still rejected.
            if self.fallback_verify and not self.screen and self.align_state == 'NO_MATCH':
                quad, unconfirmed = o.quad, True
            else:
                self.stats['alignment_rejected'] += 1
                return
        refined = A.Opening(quad, o.confidence, True, 'ALIGNED', o.center, o.edge, o.bounds)
        if self.roi:
            c = quad.mean(axis=0)
            self.roi.quad = (c + (quad - c) * 1.035).astype(np.float32)
        start = time.perf_counter()
        sample, cs = A.observation(self.cap, im, refined, view['seq'], self.source.fps, 1280, .6)
        ms = (time.perf_counter() - start) * 1000
        sample['time'], sample['unconfirmed'] = view['time'], unconfirmed
        with self.lock:
            self.cap_ms.append(ms)
            self.latency_ms.append((time.monotonic() - view['wall']) * 1000)
            self.times['inspect'].append(time.monotonic())
            track.observations.append(sample)
            self.overlay = (self.overlay[0], cs)
            self.sample = {k: sample[k] for k in ('frame', 'raw', 'supported')}
            self.stats['capacitor_calls'] += 1

    def _settle(self):
        for job in list(self.pending):
            tid = job['track'].id
            late = time.monotonic() > job['due']
            outstanding = bool(self.buffers.get(tid)) or self.busy == tid
            if self.life.stopped:
                failure = 'Not fully inspected: a stop was already latched'
            elif late:
                failure = 'Inspection deadline missed; verdict not reliable in time'
            elif outstanding:
                continue
            else:
                failure = None
            self.pending.remove(job)
            self.buffers.pop(tid, None)
            self.life.decide(job, failure)

    def _watchdog(self):
        with self.lock:
            limit = self.STALL_S if self.latest else self.OPEN_S
            if time.monotonic() - self.last_wall > limit:
                self._fault('Stream interrupted: no new frame')
                self.ended = True
            self._settle()

    def _drain(self):
        """End of stream: decide every tracked box, then report anything left as a stop."""
        with self.lock:
            if self.life.track:
                self.life.final(self.latest[0] if self.latest else 0, 'end_of_stream')
        while True:
            with self.lock:
                self._settle()
                if not self.pending:
                    break
                self.work.notify_all()
            time.sleep(.05)
        with self.lock:
            if not self.life.records:
                self._fault('No box opening reliably detected')

    # ---- views
    def state(self):
        def rate(d):
            now = time.monotonic()
            recent = [x for x in list(d) if now - x <= 3]
            return round((len(recent) - 1) / (recent[-1] - recent[0]), 1) if len(recent) > 1 else 0.0

        def med(v):
            return round(float(np.median(v)), 1) if v else None
        with self.lock:
            records = [dict(r) for r in self.life.records]
            passed = sum(r['status'] == 'PASS' for r in records)
            stop = self.life.stopped
            return dict(
                run_id=self.run_id, phase=self.phase, source=self.source.name, speed=self.source.speed,
                simulation=True, frame=self.latest[0] if self.latest else 0, total=self.source.total,
                box_id=self.life.track.id if self.life.track else None,
                conveyor='STOP' if stop else 'RUNNING' if self.phase == 'running' else 'IDLE',
                stop_requested=stop, faults=list(self.life.faults)[-5:], records=records,
                continuous=self.life.continuous, glimpses_ignored=self.life.ignored,
                inspected=len(records), passed=passed, uncertain=len(records) - passed,
                pending=len(self.pending), source_fps=round(self.source.fps * self.source.speed, 1),
                camera_fps=rate(self.times['capture']), track_fps=rate(self.times['track']),
                inference_fps=rate(self.times['inspect']), box_ms=med(self.box_ms[-30:]),
                capacitor_ms=med(self.cap_ms[-30:]), processing_latency_ms=med(self.latency_ms[-30:]),
                decision_latency_s=records[-1]['decision_latency_s'] if records else None,
                deadline_s=round(self.deadline, 2), roi=bool(self.roi),
                sample=getattr(self, 'sample', None), **dict(self.stats))

    def banner(self):
        """Plain-language detection status drawn on the video, with its BGR colour."""
        found = self.overlay[0]
        if self.life.stopped:
            return 'STOPPED - not detecting. Press Stop, then Start', (0, 0, 220)
        if not found:
            last = self.life.records[-1] if self.life.records else None
            if last and self.life.continuous:
                return (f"NO BOX - last: box {last['box_id']} {last['status']}",
                        (0, 140, 0) if last['status'] == 'PASS' else (0, 120, 220))
            return 'NO BOX DETECTED', (80, 80, 80)
        if self.life.continuous and self.now_count and time.monotonic() - self.now_count[2] < 3:
            sure, raw, _ = self.now_count
            if found[0].full:
                return f'COUNT NOW: {sure} sure, {raw} possible (estimate)', (0, 140, 0)
            return f'COUNT NOW: {sure} sure, {raw} possible - box not fully in view', (0, 120, 220)
        if len(found) > 1:
            return 'MORE THAN ONE BOX SEEN', (0, 120, 220)
        if not found[0].full:
            return 'BOX SEEN - fit the whole box in view', (0, 120, 220)
        t = self.life.track
        seen = t.observations[-1]['supported'] if t and t.observations else None
        return ('FULL BOX - counting...' if seen is None else f'FULL BOX - last frame count: {seen}'), (0, 140, 0)

    def jpeg(self):
        if not self.latest:
            return None
        v = self.latest[2].copy()
        found, cs = self.overlay
        for op in found:
            cv2.polylines(v, [np.rint(op.quad).astype(np.int32)], True,
                          (60, 210, 60) if op.full else (0, 170, 255), 2)
        for c in cs:
            cv2.circle(v, (round(c.x), round(c.y)), round(c.r),
                       (60, 210, 60) if c.supported else (0, 170, 255), 1)
        if v.shape[1] > 960:
            v = cv2.resize(v, (960, round(v.shape[0] * 960 / v.shape[1])))
        text, colour = self.banner()
        (tw, th), _ = cv2.getTextSize(text, 0, 1, 2)
        scale = min(1.0, (v.shape[1] - 20) / tw)
        cv2.rectangle(v, (0, 0), (v.shape[1], th + 24), colour, -1)
        cv2.putText(v, text, (10, th + 10), 0, scale, (255, 255, 255), 2)
        return cv2.imencode('.jpg', v, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()
