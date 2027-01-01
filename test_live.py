"""Deterministic tests of the async pipeline: fake models, synthetic frames."""
import unittest
from types import SimpleNamespace
from unittest import mock
import cv2, numpy as np
import live
import auto_box_replay as A


def box_frames(counts):
    """One frame list per run; each box enters, is fully visible, then exits right."""
    out = []
    for n in counts:
        for x, full, edge, k in [(150, False, (1, 0, 0, 0), 4), (200, True, (0,) * 4, 14),
                                 (300, True, (0,) * 4, 14), (390, True, (0,) * 4, 4), (480, False, (0, 0, 1, 0), 4),
                                 (None, False, None, 24)]:
            out += [(x, full, edge, n)] * k
    return out


class Synthetic:
    speed, fps, name = 1.0, 30.0, 'synthetic'

    def __init__(self, frames):
        self.items, self.total = frames, len(frames)

    def frames(self, stop):
        for i, item in enumerate(self.items):
            if stop.wait(1 / self.fps):
                return
            im = np.zeros((240, 640, 3), np.uint8)
            self.current[i + 1] = item
            im[0, 0, 0], im[0, 0, 1] = (i + 1) % 256, (i + 1) // 256
            yield i + 1, i / self.fps, im


def run(counts, **kw):
    source = Synthetic(box_frames(counts))
    source.current = {}
    index = lambda im: int(im[0, 0, 0]) + 256 * int(im[0, 0, 1])

    def openings(model, im):
        x, full, edge, _ = source.current[index(im)]
        if x is None:
            return []
        q = np.float32([[x - 70, 80], [x + 70, 80], [x + 70, 150], [x - 70, 150]])
        return [A.Opening(q, .95, full, 'FULL' if full else 'EDGE', (x, 115),
                          tuple(map(bool, edge)), (x - 70, 80, x + 70, 150))]

    def observation(model, im, opening, frame, fps, size, conf):
        n = source.current[frame][3]
        pts = [[float(c * 90 + 40), float(r * 90 + 40)] for r in range(5) for c in range(10)][:n]
        return dict(frame=frame, time=0, raw=n, supported=n, points=pts, all_points=pts, radius=30), []

    model = SimpleNamespace(predict=lambda *a, **k: None)
    session = live.Session(source, model, model, **kw)
    session._align = lambda t, im, o: o.quad
    with mock.patch.object(A, 'openings', openings), mock.patch.object(A, 'observation', observation):
        session.start()
        session.thread.join(30)
    assert not session.thread.is_alive()
    return session.state()


class LiveTests(unittest.TestCase):
    def test_consecutive_boxes_get_unique_ids(self):
        s = run([50, 50])
        self.assertEqual([(r['box_id'], r['status']) for r in s['records']], [(1, 'PASS'), (2, 'PASS')])
        self.assertFalse(s['stop_requested'])

    def test_short_box_stops_and_blocks_later_boxes(self):
        s = run([50, 49, 50])
        self.assertEqual([r['status'] for r in s['records']], ['PASS', 'UNCERTAIN'])
        self.assertEqual(s['conveyor'], 'STOP')

    def test_continuous_mode_keeps_inspecting_after_a_short_box(self):
        s = run([50, 49, 50], continuous=True)
        self.assertEqual([r['status'] for r in s['records']], ['PASS', 'UNCERTAIN', 'PASS'])
        self.assertEqual(s['stop_requested'], False)

    def test_continuous_mode_ignores_glimpses_and_small_background_shapes(self):
        life = live.Lifecycle(5, lambda *a: self.fail('glimpse was judged'))
        life.continuous = True
        def shape(x, w, full):
            q = np.float32([[x, 80], [x + w, 80], [x + w, 80 + w / 2], [x, 80 + w / 2]])
            return A.Opening(q, .9, full, '', (x + w / 2, 80 + w / 4), (False,) * 4, (x, 80, x + w, 80 + w / 2))
        for i in range(8):
            life.update(i, [shape(10, 60, False)], (480, 640))
        for i in range(8, 30):
            life.update(i, [], (480, 640))
        self.assertEqual((life.track, life.records, life.ignored), (None, [], 1))
        t = life.update(31, [shape(200, 200, True), shape(20, 40, False)], (480, 640))
        self.assertFalse(t.ambiguous)

    def test_missed_deadline_stops(self):
        s = run([50], deadline_s=-1)
        self.assertEqual(s['records'][0]['status'], 'UNCERTAIN')
        self.assertIn('deadline', s['records'][0]['reason'])

    def test_unbracketed_unmatched_views_are_dropped(self):
        life = live.Lifecycle(5, None)
        pts = [[float(c * 90 + 40), float(r * 90 + 40)] for r in range(5) for c in range(10)]
        obs = [dict(frame=i, time=i * 1.0, raw=50, supported=50, points=pts, all_points=pts,
                    radius=30, unconfirmed=i != 2) for i in range(5)]   # one confirmed view only
        t = A.Track(1, 0, 4, (0, 0), (0, 0), (False,) * 4, (240, 640), observations=obs)
        rec = life.decide(dict(track=t, frame=4, why='test', exit_seen=True, exited=0))
        self.assertEqual((rec['status'], rec['views_fallback_dropped']), ('UNCERTAIN', 4))

    def test_camera_read_failure_is_an_interruption(self):
        class Broken:
            def isOpened(self): return True
            def get(self, _): return 30
            def set(self, *_): return True
            def read(self): return False, None
            def release(self): pass
        with mock.patch.object(cv2, 'VideoCapture', lambda *_: Broken()):
            with self.assertRaises(IOError):
                list(live.CameraSource(0).frames(__import__('threading').Event()))


if __name__ == '__main__':
    unittest.main()
