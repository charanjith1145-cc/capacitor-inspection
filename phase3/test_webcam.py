"""Webcam pipeline with a scripted camera and scripted detections (no models, no hardware)."""
import threading, time, unittest
from pathlib import Path
from unittest import mock
import numpy as np
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import demo, webcam, auto_box_replay as A
from types import SimpleNamespace
from test_fusion import GRID, BOX


class Source:
    """30 fps scripted camera. The frame number is written into pixel (0,0)."""
    speed, total, fps, name = 1.0, 0, 30.0, 'scripted'

    def __init__(self, frames=90, end=None, pause_at=None):
        self.n, self.end, self.released = frames, end, threading.Event()
        self.pause_at = pause_at     # (frame, seconds): a camera or network hiccup

    def frames(self, stop):
        start = time.monotonic()        # a camera stamps frames with wall time, so a pause shows
        try:
            for n in range(1, self.n + 1):
                if stop.wait(1 / 30 + (self.pause_at[1] if self.pause_at and n == self.pause_at[0] else 0)):
                    return
                im = np.zeros((600, 600, 3), np.uint8)
                im[0, 0] = n % 256, n // 256, 0
                yield n, time.monotonic() - start, im
            if self.end == 'disconnect':
                raise IOError('Camera disconnected: frame read failed')
            if self.end == 'stall':
                stop.wait(8)
        finally:
            self.released.set()


class Model:
    def predict(self, *a, **k):
        return []


def number(im):
    return int(im[0, 0, 0]) + 256 * int(im[0, 0, 1])


def shift(n):
    """Box rests, then moves down to the exit edge from frame 60."""
    return max(0, n - 60) * 6


def script(last_full=60, vanish=None):
    def openings(model, im):
        n = number(im)
        if (vanish and n > vanish) or n > 90:
            return []
        dy = shift(n)
        quad = BOX + np.float32([0, dy])
        full = n <= last_full
        return [A.Opening(quad, .9, full, 'x', tuple(quad.mean(0)),
                          (False, False, False, not full), (0, 0, 0, 0))]
    return openings


def run(count=50, source=None, openings=None, delay=0, **kw):
    def extract(model, im, *a):
        time.sleep(delay)
        dy = shift(number(im))
        return [SimpleNamespace(x=x, y=y + dy, r=19, supported=True) for x, y in GRID[:count]]
    source = source or Source(100)
    with mock.patch.object(A, 'openings', openings or script()), \
            mock.patch.object(webcam, 'extract', extract), \
            mock.patch.object(webcam, 'dedup', lambda c, strict: (c, None)):
        s = webcam.Session(source, Model(), Model(), draw=demo.draw, **kw)
        s.start()
        s.thread.join(20)
    return s


class WebcamTests(unittest.TestCase):
    def reasons(self, s):
        return ' | '.join(s.life.faults + [r['reason'] for r in s.life.records])

    def test_full_box_passes_and_overlay_is_on_its_own_frame(self):
        s = run(50)
        self.assertEqual([r['status'] for r in s.life.records], ['PASS'], self.reasons(s))
        self.assertFalse(s.life.stopped, self.reasons(s))
        self.assertEqual(number(s.analysed['image']), s.analysed['seq'] % 256 + 256 * (s.analysed['seq'] // 256))

    def test_full_queue_drops_the_stalest_view(self):
        for size in (1, 2):
            s = webcam.Session(Source(), Model(), Model(), draw=demo.draw)
            s.MAX_BUFFER = size
            buf = []
            for n in range(6):
                buf.append(n)
                s._trim(buf)
            self.assertEqual(buf, list(range(6 - size, 6)))
            self.assertEqual(s.stats['views_not_analysed'], 6 - size)
        self.assertEqual(webcam.Session.MAX_BUFFER, 2)

    def test_confirmed_ids_survive_dropped_frames(self):
        seen = []
        real = webcam.BoxMemory.add

        def add(memory, *a):
            out = real(memory, *a)
            seen.append({t['id'] for t in memory.confirmed()})
            return out
        with mock.patch.object(webcam.BoxMemory, 'add', add):
            s = run(50, delay=.25)
        self.assertGreater(s.stats['views_not_analysed'], 0)
        first = next(ids for ids in seen if ids)
        self.assertEqual((len(first), first), (50, seen[-1]))

    def test_phone_address_is_local_http_only(self):
        self.assertEqual(webcam.phone_url('192.168.1.5:8080'), 'http://192.168.1.5:8080/video')
        self.assertEqual(webcam.phone_url('http://10.0.0.7'), 'http://10.0.0.7:8080/video')
        for bad in ('', None, 'example.com', '8.8.8.8:8080', 'https://192.168.1.5', 'http://user:pw@192.168.1.5', 'file:///x'):
            with self.assertRaises(ValueError, msg=bad):
                webcam.phone_url(bad)

    def test_default_latches_after_an_uncertain_box(self):
        s = run(49)
        self.assertFalse(s.life.continuous)
        self.assertTrue(s.life.stopped)

    def test_continuous_keeps_running_but_never_passes_49(self):
        s = run(49, continuous=True)
        self.assertEqual([r['status'] for r in s.life.records], ['UNCERTAIN'], self.reasons(s))
        self.assertFalse(s.life.stopped)

    def test_continuous_full_box_still_passes(self):
        s = run(50, continuous=True)
        self.assertEqual([r['status'] for r in s.life.records], ['PASS'], self.reasons(s))

    def test_continuous_vanishing_box_is_uncertain_without_fault_spam(self):
        s = run(source=Source(80), openings=script(vanish=40), continuous=True)
        self.assertEqual([r['status'] for r in s.life.records], ['UNCERTAIN'])
        self.assertEqual(s.life.faults, [])

    def test_second_box_in_view_stops_and_says_why(self):
        base = script()

        def two(model, im):
            found = base(model, im)
            if found and number(im) > 20:
                q = BOX + np.float32([300, 0])
                found.append(A.Opening(q, .9, True, 'x', tuple(q.mean(0)), (False,) * 4, (0, 0, 0, 0)))
            return found
        s = run(50, openings=two)
        self.assertTrue(s.life.stopped)
        self.assertIn('more than one box-like shape', self.reasons(s))
        self.assertNotIn('PASS', [r['status'] for r in s.life.records])

    def test_network_camera_examines_every_frame(self):
        phone = webcam.Camera('http://192.168.1.5:8080/video')
        self.assertEqual(webcam.Session(phone, Model(), Model(), draw=demo.draw).STRIDE, 1)
        self.assertEqual(webcam.Session(Source(), Model(), Model(), draw=demo.draw).STRIDE, 3)

    def test_stream_pause_stops_and_is_named_as_a_stream_pause(self):
        s = run(50, source=Source(100, pause_at=(30, 1.5)))
        self.assertTrue(s.life.stopped)
        self.assertIn('stream paused', self.reasons(s))
        self.assertNotIn('Tracker overload', self.reasons(s))

    def test_shadow_mode_logs_but_never_changes_the_verdict(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(webcam, 'SHADOW_DIR', Path(tmp)):
            for count in (50, 49):
                off, on = run(count), run(count, shadow=True)
                self.assertEqual([r['status'] for r in off.life.records], [r['status'] for r in on.life.records])
                self.assertEqual(off.life.stopped, on.life.stopped)
                self.assertEqual(len(on.shadow_records), 1, on.shadow_errors)
                rec = on.shadow_records[0]
                self.assertEqual((rec['original_verdict'], rec['original_count']), (on.life.records[0]['status'], count))
                self.assertFalse(on.shadow_errors)
            self.assertEqual(off.shadow_records, [])
            self.assertEqual(len(list(Path(tmp).glob('*.jsonl'))), 2)

    def test_a_crashing_shadow_check_cannot_touch_the_inspection(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(webcam, 'SHADOW_DIR', Path(tmp)), \
                mock.patch.object(webcam.ShadowVerifier, 'update', side_effect=RuntimeError('boom')), \
                mock.patch.object(webcam.ShadowVerifier, 'summary', side_effect=RuntimeError('boom')):
            s = run(50, shadow=True)
        self.assertEqual([r['status'] for r in s.life.records], ['PASS'], self.reasons(s))
        self.assertFalse(s.life.stopped)
        self.assertTrue(s.shadow_errors)

    def test_49_stops(self):
        s = run(49)
        self.assertEqual(s.life.records[0]['status'], 'UNCERTAIN')
        self.assertTrue(s.life.stopped)

    def test_disconnection_stops(self):
        s = run(source=Source(40, 'disconnect'))
        self.assertTrue(s.life.stopped)
        self.assertIn('disconnected', s.life.faults[0])
        self.assertNotIn('PASS', [r['status'] for r in s.life.records])

    def test_frozen_stream_stops(self):
        s = run(source=Source(40, 'stall'))
        self.assertTrue(s.life.stopped)
        self.assertIn('no new frame', s.life.faults[0])

    def test_box_vanishing_without_exit_stops(self):
        s = run(source=Source(80), openings=script(vanish=40))
        self.assertIn('Box left view', s.life.faults[0], self.reasons(s))
        self.assertNotIn('PASS', [r['status'] for r in s.life.records])

    def test_missed_deadline_stops(self):
        s = run(delay=1.0, deadline_s=.2)
        self.assertTrue(s.life.stopped)
        self.assertIn('deadline', self.reasons(s))

    def test_operator_stop_releases_camera(self):
        source = Source(10_000)
        stop = threading.Event()
        threading.Timer(1.0, stop.set).start()
        with mock.patch.object(A, 'openings', lambda m, im: []), mock.patch.object(demo, 'loaded', [Model(), Model()]), \
                mock.patch.object(demo.boxfix, 'apply', lambda: None):
            session = demo.watch(source, stop)
        self.assertTrue(source.released.is_set())
        self.assertEqual((session.phase, demo.current['conveyor']), ('complete', 'STOP'))


if __name__ == '__main__':
    unittest.main()
