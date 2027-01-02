"""Temporal evidence fusion: a memory of capacitor positions for ONE box.

Detections are mapped to a box-fixed plane (box outline homography), refined by
registering them to the remembered layout, then matched one-to-one. A position
is 'tentative' until seen repeatedly, then 'confirmed' and retained while hidden.
Nothing is created without a detection; no count is targeted or capped.
A PASS also needs the existing verifier to agree on the same registered frames,
so fusion can change the displayed counts but can never add a PASS on its own.
"""
import sys
from pathlib import Path
import cv2, numpy as np
sys.path.append(str(Path(__file__).resolve().parents[1]))
from box_replay import verify

CONFIRM_HITS = 8        # detected (green) in this many ...
CONFIRM_WINDOW = 10     # ... of any 10 consecutive full-box frames; once confirmed it stays confirmed
UNRESOLVED_HITS = 3     # a tentative position seen this often makes the box uncertain
MIN_FRAMES = 8          # full frames needed before any PASS
EXPECTED = 50


def plane(quad):
    q = np.float32(quad)
    w = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
    h = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
    dest = [[0, 500], [0, 0], [1000, 0], [1000, 500]] if h > w else [[0, 0], [1000, 0], [1000, 500], [0, 500]]
    return cv2.getPerspectiveTransform(q, np.float32(dest))


def project(H, pts):
    return cv2.perspectiveTransform(np.float32(pts).reshape(1, -1, 2), H)[0] if len(pts) else np.empty((0, 2), np.float32)


def match(a, b, gate):
    """One-to-one, closest pairs first."""
    if not len(a) or not len(b):
        return []
    d = np.linalg.norm(np.float32(a)[:, None] - np.float32(b)[None], axis=2)
    pairs, ua, ub = [], set(), set()
    for k in np.argsort(d, axis=None):
        i, j = np.unravel_index(k, d.shape)
        if d[i, j] > gate:
            break
        if i not in ua and j not in ub:
            ua.add(i)
            ub.add(j)
            pairs.append((int(i), int(j)))
    return pairs


class BoxMemory:
    def __init__(self):
        self.tracks, self.frames, self.next_id, self.radius = [], 0, 1, None
        self.H = None           # image -> box plane for the last added frame
        self.observations = []  # registered per-frame positions for the existing verifier

    def _register(self, anchors, pts):
        """Best small homography pts -> remembered layout; returns (3x3, inliers)."""
        best = (np.eye(3), len(match(anchors, pts, .65 * self.radius)))
        if len(anchors) < 20 or len(pts) < 20:
            return best
        spread = np.eye(3)
        scale = np.std(anchors, axis=0) / np.maximum(np.std(pts, axis=0), 1)
        spread[0, 0], spread[1, 1] = scale
        spread[:2, 2] = np.mean(anchors, axis=0) - np.mean(pts, axis=0) * scale
        for start in (np.eye(3), spread):
            H = start
            for reach in (1.2, .9, .65):
                moved = project(H, pts)
                pairs = match(anchors, moved, reach * self.radius)
                if len(pairs) < 20:
                    break
                step, _ = cv2.findHomography(np.float32([moved[j] for _, j in pairs]),
                                             np.float32([anchors[i] for i, _ in pairs]), cv2.RANSAC, .3 * self.radius)
                if step is None:
                    break
                H = step @ H
            inliers = len(match(anchors, project(H, pts), .65 * self.radius))
            if inliers > best[1]:
                best = (H, inliers)
        return best

    def add(self, quad, detections, time=None):
        """detections: [(x, y, r, supported)] in image pixels of one FULL-box frame."""
        H = plane(quad)
        self.frames += 1
        xy = [(d[0], d[1]) for d in detections]
        pts = project(H, xy)
        scale = np.sqrt(500000 / max(1, cv2.contourArea(np.float32(quad))))
        if detections and self.radius is None:
            self.radius = float(np.median([d[2] for d in detections]) * scale)
        anchors = [t['pos'] for t in self.tracks if t['confirmed']] or [t['pos'] for t in self.tracks]
        if anchors and len(pts):
            fix, _ = self._register(np.float32(anchors), pts)
            pts = project(fix, pts)
            H = fix @ H
        self.H = H
        if detections:
            solid = [p.tolist() for p, d in zip(pts, detections) if d[3]]
            self.observations.append(dict(
                frame=self.frames, time=self.frames * .1 if time is None else time, raw=len(pts),
                supported=len(solid), points=solid, all_points=pts.tolist(),
                radius=float(np.median([d[2] for d in detections]) * scale)))
        # Circles share one radius here, so a distance gate is an IoU gate:
        # match within .8 r = IoU >= .34; a second circle within 1.2 r = IoU >= .17.
        pairs = match([t['pos'] for t in self.tracks], pts, .8 * (self.radius or 1))
        assigned = {j: self.tracks[i] for i, j in pairs}
        for j, (p, det) in enumerate(zip(pts, detections)):
            if not det[3]:
                continue                     # filtered candidates never build evidence
            t = assigned.get(j)
            if t is None:
                # A second outline on a capacitor already seen in this frame is a duplicate.
                if any(np.linalg.norm(p - o['pos']) < 1.2 * self.radius for o in self.tracks):
                    continue
                t = dict(id=self.next_id, pos=p.copy(), hits=0, first=self.frames, last=0, confirmed=False, seen=[])
                self.next_id += 1
                self.tracks.append(t)
                assigned[j] = t
            t['hits'] += 1
            t['last'] = self.frames
            t['seen'].append(self.frames)
            t['pos'] = t['pos'] + (p - t['pos']) / min(t['hits'], 15)
        for t in list(self.tracks):
            seen = t['seen']
            if not t['confirmed'] and len(seen) >= CONFIRM_HITS:
                t['confirmed'] = any(seen[i + CONFIRM_HITS - 1] - seen[i] < CONFIRM_WINDOW
                                     for i in range(len(seen) - CONFIRM_HITS + 1))
            if t['hits'] < 3 and self.frames - t['last'] > 10:
                self.tracks.remove(t)       # isolated flicker
        return [assigned.get(j) for j in range(len(detections))]

    # ---- counts
    def confirmed(self):
        return [t for t in self.tracks if t['confirmed']]

    def retained(self):
        return [t for t in self.confirmed() if t['last'] < self.frames]

    def unresolved(self):
        return [t for t in self.tracks if not t['confirmed'] and t['hits'] >= UNRESOLVED_HITS]

    def verdict(self):
        n, loose = len(self.confirmed()), len(self.unresolved())
        if self.frames < MIN_FRAMES:
            return 'UNCERTAIN', f'only {self.frames} full-box frames'
        if n != EXPECTED:
            return 'UNCERTAIN', f'{n} confirmed capacitors'
        if loose:
            return 'UNCERTAIN', f'{loose} unresolved extra detections'
        direct = verify(self.observations, 3, .5)
        if direct['status'] != 'PASS':
            return 'UNCERTAIN', 'no repeated single-frame view of exactly the same 50'
        return 'PASS', 'exactly 50 confirmed and seen together repeatedly'
