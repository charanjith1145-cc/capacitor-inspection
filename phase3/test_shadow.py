import sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fusion import BoxMemory, plane, project
from shadow_verify import ShadowVerifier, circle_overlap, holes, columns, DEFAULTS
from test_fusion import GRID, BOX

D = 38.0          # GRID pitch is 40 and circles have radius 19 (image pixels)
H = plane(BOX)
DP = D * 2.41     # the same diameter in box-plane units (the box is 410 px wide, the plane 1000)
NOSCALE = ('size', 'duplicate', 'holes', 'columns')   # this fixture box is not 10 capacitors long


def on_plane(points):
    return project(H, points)


def run(points, frames=12, extra=None, radii=None, verdict=None, cfg=None):
    m, v = BoxMemory(), ShadowVerifier(cfg or dict(checks=NOSCALE))
    for k in range(frames):
        dets = [(float(x), float(y), 19.0, True) for x, y in points]
        if radii:
            dets = [(x, y, radii.get(i, r), s) for i, (x, y, r, s) in enumerate(dets)]
        if extra:
            dets += extra(k)
        m.add(BOX, dets)
        v.update(m, BOX, dets)
    return m, v, v.summary(m, verdict or m.verdict()[0])


class ShadowTests(unittest.TestCase):
    def test_clean_full_box_has_no_conflicts(self):
        _, _, s = run(GRID)
        self.assertEqual((s['original_count'], s['conflicts'], s['proposed_verdict']), (50, [], 'PASS'))

    def test_touching_neighbours_are_not_duplicates(self):
        tight = [(60 + 34 * c, 60 + 34 * r) for r in range(5) for c in range(10)]      # 0.9 of a diameter apart
        _, _, s = run(tight)
        self.assertNotIn('duplicate', s['conflicts'])

    def test_two_confirmed_positions_closer_than_touching_are_flagged_not_removed(self):
        # Fusion suppresses a second outline within 0.6 D of ANY tracked capacitor, so this shape of
        # double count cannot normally reach the memory; the check is a backstop, tested on a stand-in memory.
        from types import SimpleNamespace
        pts = on_plane(np.float32(GRID[:49]))
        near = pts[0] + [.65 * DP, 0]                      # 0.65 D from the first capacitor, clear of the others
        tracks = [dict(pos=p) for p in np.vstack([pts, near])]
        memory = SimpleNamespace(confirmed=lambda: tracks, radius=DP / 2)
        s = ShadowVerifier(dict(checks=('duplicate',))).summary(memory, 'PASS')
        self.assertEqual((s['dup_tracks'], s['conflicts'], s['original_count'], s['proposed_count']), (1, ['duplicate'], 50, 49))

    def test_second_outline_inside_fusions_own_limit_is_already_handled(self):
        m, _, s = run(GRID[:49], extra=lambda k: [(GRID[0][0] + 20., GRID[0][1], 19.0, True)])
        self.assertEqual(s['original_count'], 49)
        self.assertNotIn('duplicate', s['conflicts'])

    def test_size_outliers_are_flagged_not_dropped(self):
        m, _, s = run(GRID, radii={3: 34.0, 7: 9.0}, verdict='PASS')
        self.assertGreaterEqual(s['frames_with_large'], .5)
        self.assertIn('size', s['conflicts'])
        self.assertEqual(len(m.confirmed()), 50)            # nothing was discarded by size

    def test_size_flag_needs_enough_circles(self):
        _, _, s = run(GRID[:10], radii={0: 34.0})
        self.assertEqual(s['frames_with_large'], 0)

    def test_missing_capacitor_leaves_a_hole_in_a_regular_layout(self):
        pos = np.float32(GRID[:22] + GRID[23:])
        n, radius, _ = holes(on_plane(pos), DP, DEFAULTS)
        self.assertGreaterEqual(n, 1)
        self.assertEqual(columns(on_plane(pos), DP, DEFAULTS)['shortfall'], 1)

    def test_full_layout_has_no_hole(self):
        n, _, _ = holes(on_plane(np.float32(GRID)), DP, DEFAULTS)
        self.assertEqual(n, 0)

    def test_gap_inside_a_column_is_found(self):
        col = [(60 + 40 * c, 60 + 40 * r) for c in range(5) for r in range(5) if not (c == 2 and r == 2)]
        self.assertEqual(columns(on_plane(np.float32(col)), DP, DEFAULTS)['gaps'], 1)

    def test_irregular_layout_is_not_treated_as_a_grid(self):
        rng = np.random.default_rng(1)
        jumble = rng.uniform([60, 60], [440, 240], (40, 2))
        self.assertFalse(columns(on_plane(np.float32(jumble)), DP, DEFAULTS)['regular'])

    def test_empty_space_can_only_doubt_a_pass_never_grant_one(self):
        _, _, s = run(GRID, verdict='UNCERTAIN')
        self.assertEqual((s['conflicts'], s['proposed_verdict']), ([], 'STOP'))
        _, _, s = run(GRID[:49], verdict='PASS')
        self.assertEqual(s['proposed_verdict'], 'STOP')

    def test_a_box_that_looks_full_is_not_proof(self):
        _, _, s = run(GRID[:49], verdict='UNCERTAIN')
        self.assertNotEqual(s['proposed_count'], 50)

    def test_each_box_has_its_own_state(self):
        _, v1, s1 = run(GRID[:49])
        _, v2, s2 = run(GRID)
        self.assertEqual((s1['original_count'], s2['original_count']), (49, 50))
        self.assertEqual(s2['conflicts'], [])
        self.assertIsNot(v1, v2)

    def test_checks_can_be_switched_off(self):
        _, _, s = run(GRID[:49], cfg=dict(checks=()))
        self.assertEqual(s['conflicts'], [])

    def test_overlap_is_zero_apart_and_one_when_concentric(self):
        self.assertEqual(circle_overlap(50, 19, 19), 0.)
        self.assertEqual(circle_overlap(0, 19, 19), 1.)
        self.assertTrue(0 < circle_overlap(26, 19, 19) < 1)


if __name__ == '__main__':
    unittest.main()
