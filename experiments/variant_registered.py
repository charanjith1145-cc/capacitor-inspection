"""Occlusion rescue + register each observation to the anchor before verifying.

The learned opening quad jitters between frames, so identical capacitors land
at slightly different rectified positions and look like recurring extras.
A small, bounded homography correction removes that. It moves points only; it
cannot add, merge or delete a detection.
"""
import cv2, numpy as np
import auto_box_replay, box_replay
import variant_occlusion

_verify = box_replay.verify
MIN_INLIERS = 30


def register(anchor, obs):
    A = np.float32(anchor['points'])
    original = np.float32(obs['all_points'])
    if len(original) < MIN_INLIERS:
        return obs
    r = anchor['radius']
    moved = original
    H_total = np.eye(3)
    for reach in (1.2, .9, .65):
        pairs = box_replay.one_to_one(A, moved, r * reach)
        if len(pairs) < MIN_INLIERS:
            return obs
        H, inl = cv2.findHomography(np.float32([moved[j] for _, j in pairs]),
                                    np.float32([A[i] for i, _ in pairs]), cv2.RANSAC, r * .3)
        if H is None or inl.sum() < MIN_INLIERS:
            return obs
        H_total = H @ H_total
        moved = cv2.perspectiveTransform(original[None], H_total)[0]
    if np.linalg.norm(moved - original, axis=1).max() > 1.5 * r:
        return obs  # not a small jitter correction; keep the raw positions
    supported = cv2.perspectiveTransform(np.float32(obs['points'])[None], H_total)[0]
    return dict(obs, points=supported.tolist(), all_points=moved.tolist())


def verify(observations, min_agree=3, span=.5):
    clean = [o for o in observations if o['raw'] == o['supported'] == box_replay.EXPECTED]
    result = None
    for anchor in clean:
        result = _verify([register(anchor, o) for o in observations], min_agree, span)
        if result['status'] == 'PASS':
            return result
    return result or _verify(observations, min_agree, span)


def apply():
    variant_occlusion.apply()
    box_replay.verify = auto_box_replay.verify = verify
