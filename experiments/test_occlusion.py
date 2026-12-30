import sys, unittest
from pathlib import Path
from types import SimpleNamespace
import cv2, numpy as np
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1])]
import variant_occlusion, variant_registered

WHITE, WIRE, DARK = (225, 225, 225), (170, 70, 20), (30, 30, 34)


def scene(last):
    """24 clear caps plus one 25th position described by `last`."""
    im = np.full((300, 500, 3), DARK, np.uint8)
    centres = [(40 + 60 * c, 40 + 55 * r) for r in range(4) for c in range(6)] + [(430, 260)]
    for p in centres[:-1]:
        cv2.circle(im, p, 22, WHITE, -1)
    last(im, centres[-1])
    t = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    polys = [np.float32(np.c_[x + 22 * np.cos(t), y + 22 * np.sin(t)]) for x, y in centres]
    tl = lambda v: SimpleNamespace(tolist=lambda: v)
    res = SimpleNamespace(masks=SimpleNamespace(xy=polys), names={0: 'capacitor_body'},
                          boxes=SimpleNamespace(cls=tl([0] * 25), conf=tl([.9] * 25)))
    model = SimpleNamespace(predict=lambda *a, **k: [res])
    quad = np.float32([[0, 0], [499, 0], [499, 299], [0, 299]])
    return variant_occlusion.extract(model, im, quad)


def stripes(im, p, width, gap, under):
    cv2.circle(im, p, 22, under, -1)
    for x in range(p[0] - 22, p[0] + 23, width + gap):
        cv2.rectangle(im, (x, p[1] - 24), (x + width - 1, p[1] + 24), WIRE, -1)


class RescueTests(unittest.TestCase):
    def count(self, last):
        return sum(c.supported for c in scene(last))

    def test_wire_covered_cap_rescued(self):
        self.assertEqual(self.count(lambda im, p: stripes(im, p, 8, 3, WHITE)), 25)

    def test_wires_over_empty_slot_not_rescued(self):
        self.assertEqual(self.count(lambda im, p: stripes(im, p, 8, 3, DARK)), 24)

    def test_wires_over_cardboard_not_rescued(self):
        self.assertEqual(self.count(lambda im, p: stripes(im, p, 8, 3, (90, 130, 170))), 24)

    def test_fully_hidden_not_rescued(self):
        self.assertEqual(self.count(lambda im, p: cv2.circle(im, p, 22, WIRE, -1)), 24)

    def test_dim_surface_without_wire_not_rescued(self):
        self.assertEqual(self.count(lambda im, p: cv2.circle(im, p, 22, (90, 90, 90), -1)), 24)


def obs(points, supported=None):
    pts = np.float32(points).tolist()
    n = len(pts)
    return dict(frame=1, time=0, raw=n, supported=n, points=pts, all_points=pts, radius=40)


GRID = [[50 + 100 * c, 50 + 100 * r] for r in range(5) for c in range(10)]


class RegistrationTests(unittest.TestCase):
    def test_corner_jitter_removed(self):
        src = np.float32([[0, 0], [1000, 0], [1000, 500], [0, 500]])
        H = cv2.getPerspectiveTransform(src, np.float32([[25, 20], [1000, 0], [1000, 500], [0, 500]]))
        jittered = cv2.perspectiveTransform(np.float32(GRID)[None], H)[0]
        out = variant_registered.register(obs(GRID), obs(jittered))
        self.assertLess(np.linalg.norm(np.float32(out['all_points']) - GRID, axis=1).max(), 4)

    def test_extra_capacitor_survives(self):
        out = variant_registered.register(obs(GRID), obs(np.float32(GRID + [[500, 300]]) + 8))
        self.assertEqual(len(out['all_points']), 51)
        extra = np.float32(out['all_points'][-1])
        self.assertGreater(np.linalg.norm(extra - GRID, axis=1).min(), 40)

    def test_missing_capacitor_stays_missing(self):
        out = variant_registered.register(obs(GRID), obs(np.float32(GRID[:-1]) + 8))
        self.assertEqual(len(out['points']), 49)


if __name__ == '__main__':
    unittest.main()
