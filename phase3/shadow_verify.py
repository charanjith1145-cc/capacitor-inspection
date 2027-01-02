"""SHADOW verification checks for one box. They log; they never change a count, a verdict or the conveyor.

Each check reuses what the pipeline already computed (circle centres and radii, the box outline,
the fusion memory's confirmed positions). No model is run. Every check can be switched off in
`checks`; with `shadow` off in the live session none of this code runs.

  size       circle diameter against the frame's median (default +-25%): merged / partial / wire suspects
  duplicate  two circles, or two confirmed capacitor positions, closer than a touching pair can be
  holes      free space in the box opening that could hold one more capacitor (supplementary only)
  columns    for a clearly regular layout: a line shorter than its neighbours, or a gap in a line
  scale      box opening length / typical diameter (about 10 per row here); an implausible ratio
             means the typical size itself is doubtful

Empty-space evidence can only ever be a reason to doubt a PASS. A box that looks full proves nothing,
and nothing here estimates or sets a count.
"""
import json, time
import cv2, numpy as np
from fusion import project

DEFAULTS = dict(
    checks=('size', 'duplicate', 'holes', 'columns', 'scale'),
    size_tol=.25,            # uncertainty threshold, relative to the frame's median diameter
    min_circles=20,          # fewer accepted circles than this: the median is not trusted, no size flags
    size_frame_share=.5,     # a box is size-suspect if this share of its frames has an outlier
    dup_dist=.70,            # centre distance / diameter below which two circles are duplicate suspects
    hole_frac=.45,           # free disc radius (fraction of a diameter) that could hold one more capacitor;
                             # .45 = lowest value that leaves both tune-split 50-boxes unflagged (.40 flagged 50_arranged)
    occupy=.46,              # occupied radius as a fraction of the diameter (touching circles overlap ~8%)
    gap_ratio=1.6,           # spacing within a line / its median spacing that counts as a gap
    scale_range=(9.0, 10.8), # box long side / typical diameter
    grid=.2,                 # free-space grid resolution, plane units -> pixels
)


def circle_overlap(d, r1, r2):
    """Overlap area of two circles at centre distance d, as a fraction of the smaller circle."""
    if d >= r1 + r2:
        return 0.
    small = min(r1, r2)
    if d <= abs(r1 - r2):
        return 1.
    a = r1 * r1 * np.arccos((d * d + r1 * r1 - r2 * r2) / (2 * d * r1))
    b = r2 * r2 * np.arccos((d * d + r2 * r2 - r1 * r1) / (2 * d * r2))
    c = .5 * np.sqrt((-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2))
    return float((a + b - c) / (np.pi * small * small))


def pair_distances(pts):
    d = np.linalg.norm(pts[:, None] - pts[None], axis=2)
    np.fill_diagonal(d, np.inf)
    return d


def holes(pos, diameter, cfg):
    """Free discs that could hold one more capacitor: (count, largest radius in diameters, coverage)."""
    g = cfg['grid']
    occ = np.zeros((int(500 * g), int(1000 * g)), np.uint8)
    for x, y in pos:
        cv2.circle(occ, (round(x * g), round(y * g)), max(1, round(cfg['occupy'] * diameter * g)), 1, -1)
    free = (1 - occ).astype(np.uint8)
    free[0, :] = free[-1, :] = 0
    free[:, 0] = free[:, -1] = 0                      # the box wall limits a disc like a capacitor does
    dt = cv2.distanceTransform(free, cv2.DIST_L2, 3) / g / diameter
    n = cv2.connectedComponents((dt >= cfg['hole_frac']).astype(np.uint8))[0] - 1
    cover = float(occ.mean())
    return int(n), float(dt.max()), cover


def columns(pos, diameter, cfg):
    """Regular layout only. Lines of capacitors run along the box's long axis (x) and are stacked across
    it (y): per-line counts, shortfall against the fullest line, and gaps inside a line."""
    order = np.argsort(pos[:, 1])
    cut = np.where(np.diff(pos[order, 1]) > .5 * diameter)[0]
    groups = np.split(order, cut + 1)
    spans = [np.ptp(pos[g, 1]) for g in groups]
    if not 3 <= len(groups) <= 8 or max(spans) > .45 * diameter:
        return dict(regular=False)
    counts = [len(g) for g in groups]
    gaps = 0
    for g in groups:
        x = np.sort(pos[g, 0])
        if len(x) > 2:
            step = np.diff(x)
            gaps += int(np.sum(step >= cfg['gap_ratio'] * np.median(step)))
    return dict(regular=True, lines=len(groups), counts=counts, shortfall=int(max(counts) * len(counts) - sum(counts)),
                gaps=gaps)


class ShadowVerifier:
    """State for ONE box. Create a new one for every box, exactly like the fusion memory."""

    def __init__(self, cfg=None):
        self.cfg = {**DEFAULTS, **(cfg or {})}
        self.frames, self.ms = [], []

    def update(self, memory, quad, dets):
        """Call after memory.add() for the same frame. dets: [(x, y, r, supported)] in image pixels."""
        t0 = time.perf_counter()
        cfg, on, rec = self.cfg, set(self.cfg['checks']), {}
        sup = [d for d in dets if d[3]]
        if sup and memory.H is not None:
            scale = np.sqrt(500000 / max(1., cv2.contourArea(np.float32(quad))))
            pts = project(memory.H, [(d[0], d[1]) for d in sup])
            diam = np.float32([2 * d[2] * scale for d in sup])
            typical = float(np.median(diam))
            if 'size' in on and len(sup) >= cfg['min_circles']:
                ratio = diam / typical
                rec.update(large=int(np.sum(ratio > 1 + cfg['size_tol'])), small=int(np.sum(ratio < 1 - cfg['size_tol'])))
            if 'scale' in on and len(sup) >= cfg['min_circles']:
                rec['scale_ratio'] = 1000. / typical
            if 'duplicate' in on and len(sup) > 1:
                d = pair_distances(pts)
                i, j = np.where(np.triu(d < cfg['dup_dist'] * typical))
                rec['dup_pairs'] = len(i)
                rec['dup_overlap'] = max([circle_overlap(d[a, b], diam[a] / 2, diam[b] / 2) for a, b in zip(i, j)] or [0.])
        rec['n'] = len(sup)
        self.frames.append(rec)
        self.ms.append((time.perf_counter() - t0) * 1000)

    def summary(self, memory, verdict):
        """One dict per box for the log. `verdict` is the existing system's verdict for this box."""
        t0 = time.perf_counter()
        cfg, on = self.cfg, set(self.cfg['checks'])
        tracks = memory.confirmed()
        out = dict(original_verdict=verdict, original_count=len(tracks), frames=len(self.frames), conflicts=[])
        share = lambda key: float(np.mean([f.get(key, 0) > 0 for f in self.frames])) if self.frames else 0.
        if tracks and memory.radius:
            pos, diameter = np.float32([t['pos'] for t in tracks]), 2 * memory.radius
            if 'size' in on:
                out.update(frames_with_large=round(share('large'), 3), frames_with_small=round(share('small'), 3))
                if max(share('large'), share('small')) >= cfg['size_frame_share']:
                    out['conflicts'].append('size')
            if 'scale' in on:
                ratios = [f['scale_ratio'] for f in self.frames if 'scale_ratio' in f]
                out['scale_ratio'] = round(float(np.median(ratios)), 2) if ratios else None
                if ratios and not cfg['scale_range'][0] <= out['scale_ratio'] <= cfg['scale_range'][1]:
                    out['conflicts'].append('scale')
            dup_tracks = 0
            if len(pos) > 1:
                nn = pair_distances(pos).min(1) / diameter
                out['min_neighbour'] = round(float(nn.min()), 3)
                if 'duplicate' in on:
                    i, j = np.where(np.triu(pair_distances(pos) < cfg['dup_dist'] * diameter))
                    dup_tracks = len(set(j.tolist()))
                    out['dup_tracks'] = dup_tracks
                    out['dup_frames'] = round(share('dup_pairs'), 3)
                    if dup_tracks:
                        out['conflicts'].append('duplicate')
            if 'holes' in on:
                n, biggest, cover = holes(pos, diameter, cfg)
                out.update(hole_count=n, hole_radius=round(biggest, 3), coverage=round(cover, 3))
                if n:
                    out['conflicts'].append('holes')
            if 'columns' in on:
                col = columns(pos, diameter, cfg)
                out['layout'] = col
                if col['regular'] and (col['shortfall'] or col['gaps']):
                    out['conflicts'].append('columns')
            out['proposed_count'] = len(tracks) - dup_tracks        # diagnostic only, never used as the count
        else:
            out['proposed_count'] = 0
        out['proposed_verdict'] = 'PASS' if verdict == 'PASS' and not out['conflicts'] else 'STOP'
        out['agrees'] = (out['proposed_verdict'] == 'PASS') == (verdict == 'PASS')
        out['confidence'] = round(1 - len(out['conflicts']) / max(1, len(on)), 2)
        ms = np.array(self.ms or [0.])
        out.update(check_ms_median=round(float(np.median(ms)), 2), check_ms_p95=round(float(np.percentile(ms, 95)), 2),
                   check_ms_max=round(float(ms.max()), 2), summary_ms=round((time.perf_counter() - t0) * 1000, 2))
        return out


def log(path, record):
    with open(path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(record) + '\n')
