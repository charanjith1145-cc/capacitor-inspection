import sys, unittest
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fusion import BoxMemory, project

GRID = [(60 + 40 * c, 60 + 40 * r) for r in range(5) for c in range(10)]
BOX = np.float32([[35, 35], [445, 35], [445, 245], [35, 245]])


def feed(memory, points, times=1, H=None, jitter=0.0, seed=0):
    """Frames of the same box, optionally seen under homography H with detection noise."""
    rng = np.random.default_rng(seed)
    for _ in range(times):
        p = np.float32(points) + rng.normal(0, jitter, (len(points), 2))
        quad = BOX
        if H is not None:
            p, quad = project(H, p), project(H, BOX)
        memory.add(quad, [(float(x), float(y), 19.0, True) for x, y in p])


class FusionTests(unittest.TestCase):
    def test_full_box_passes(self):
        m = BoxMemory()
        feed(m, GRID, 10, jitter=1.5)
        self.assertEqual((len(m.confirmed()), m.verdict()[0]), (50, 'PASS'))

    def test_never_seen_together_stops(self):
        # every capacitor is seen in 9 of 10 frames, but no single frame shows all 50
        m = BoxMemory()
        for _ in range(2):
            for k in range(10):
                feed(m, GRID[:k] + GRID[k + 1:])
        self.assertEqual((len(m.confirmed()), m.verdict()[0]), (50, 'UNCERTAIN'))

    def test_confirmed_needs_8_detections_in_10_frames(self):
        def confirmed(seen_in_10):
            m = BoxMemory()
            for k in range(10):
                feed(m, GRID[:49] + ([GRID[49]] if k < seen_in_10 else []))
            return len(m.confirmed())
        self.assertEqual([confirmed(n) for n in (5, 7, 8, 10)], [49, 49, 50, 50])

    def test_scattered_sightings_are_not_confirmed(self):
        m = BoxMemory()
        for k in range(30):       # seen every third frame: 10 of 30, never 8 within 10
            feed(m, GRID[:49] + ([GRID[49]] if k % 3 == 0 else []))
        self.assertEqual(len(m.confirmed()), 49)

    def test_confirmed_stays_while_hidden(self):
        m = BoxMemory()
        feed(m, GRID, 8)
        feed(m, GRID[:49], 20)
        self.assertEqual((len(m.confirmed()), len(m.retained())), (50, 1))

    def test_whole_row_hidden_never_passes(self):
        # Known limitation: a regular grid can register one row off and under-count.
        m = BoxMemory()
        for _ in range(8):
            feed(m, GRID[:40])
            feed(m, GRID[10:])
        self.assertEqual(m.verdict()[0], 'UNCERTAIN')

    def test_hidden_capacitors_are_retained(self):
        m = BoxMemory()
        feed(m, GRID, 10)
        feed(m, GRID[:38], 8)
        self.assertEqual((len(m.confirmed()), len(m.retained())), (50, 12))

    def test_movement_and_perspective_do_not_duplicate(self):
        m = BoxMemory()
        for step in range(20):
            H = cv2.getPerspectiveTransform(BOX, BOX + np.float32([[step * 6, step * 9], [step * 8, step * 7],
                                                                   [step * 5, step * 10], [step * 3, step * 8]]))
            feed(m, GRID, 1, H=H, jitter=1.0, seed=step)
        self.assertEqual(len(m.tracks), 50)

    def test_second_outline_on_same_capacitor_ignored(self):
        m = BoxMemory()
        feed(m, GRID[:49] + [(GRID[0][0] + 9, GRID[0][1])], 12)
        self.assertEqual(len(m.confirmed()), 49)
        self.assertEqual(m.verdict()[0], 'UNCERTAIN')

    def test_single_frame_false_positive_not_confirmed(self):
        m = BoxMemory()
        feed(m, GRID[:49], 5)
        feed(m, GRID, 1)
        feed(m, GRID[:49], 15)
        self.assertEqual((len(m.confirmed()), m.verdict()[0]), (49, 'UNCERTAIN'))

    def test_empty_slot_never_filled(self):
        m = BoxMemory()
        feed(m, GRID[:22] + GRID[23:], 30, jitter=2)
        self.assertEqual(len(m.confirmed()), 49)

    def test_count_not_capped(self):
        m = BoxMemory()
        feed(m, GRID + [(480, 150)], 10)
        self.assertEqual((len(m.confirmed()), m.verdict()[0]), (51, 'UNCERTAIN'))

    def test_new_box_starts_empty(self):
        import demo, auto_box_replay as A
        life = demo.Lifecycle()
        op = lambda x, full, edge: A.Opening(np.float32([[x - 70, 80], [x + 70, 80], [x + 70, 150], [x - 70, 150]]),
                                             .9, full, 'x', (x, 115), edge, (0, 0, 0, 0))
        f = 0
        for expected in (1, 2):
            for o in [op(30, False, (True, False, False, False)), op(150, True, (False,) * 4),
                      op(250, True, (False,) * 4), op(340, True, (False,) * 4), op(480, False, (False,) * 4),
                      op(565, False, (False, False, True, False))]:
                f += 1
                t = life.update(f, [o], (240, 600, 3))
                if o.full:
                    memory = life.memory.setdefault(t.id, BoxMemory())
                    if memory.frames == 0:
                        self.assertEqual((t.id, len(memory.tracks)), (expected, 0))
                        feed(memory, GRID, 10)
            life.records[-1]['status'] == 'PASS' or self.fail(life.records[-1]['reason'])
            for _ in range(6):
                f += 1
                life.update(f, [], (240, 600, 3))
        self.assertEqual([r['box_id'] for r in life.records], [1, 2])


if __name__ == '__main__':
    unittest.main()
