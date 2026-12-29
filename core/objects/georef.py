"""Place first-frame (``ref``) coordinates on the stored orthomosaic.

The vehicle pipeline expresses every position in the first processed frame's pixels
(``H_cur_to_ref``). Matching one keyframe to the orthomosaic gives ``H_key_to_map``; chaining it
with the keyframe's own ``H_cur_to_ref`` gives a single ``H_ref_to_map`` for the whole run::

    H_ref_to_map = Sm^-1 . H_small_to_map_small . S . inv(H_cur_to_ref)

where ``S`` scales full frames to the keyframe copy and ``Sm`` the orthomosaic to its matching
copy. Features are SIFT when OpenCV has it, else ORB; matches pass Lowe's ratio test, then RANSAC.
The keyframe with the most inliers wins. A result is refused (None) when it has too few inliers or
the transform is degenerate (flipped, or scaling far outside the plausible range), so positions are
never guessed.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Iterable, Optional

import numpy as np

logger = logging.getLogger("core.objects")

MIN_INLIERS = 25
MAP_MAX_EDGE = 4000


def _features(img: np.ndarray):
    import cv2  # noqa: PLC0415

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    if hasattr(cv2, "SIFT_create"):
        det, norm = cv2.SIFT_create(nfeatures=4000), cv2.NORM_L2
    else:  # pragma: no cover - SIFT is in OpenCV >= 4.4
        det, norm = cv2.ORB_create(4000), cv2.NORM_HAMMING
    kp, des = det.detectAndCompute(gray, None)
    return kp, des, norm


def _scaled(img: np.ndarray, max_edge: int):
    import cv2  # noqa: PLC0415

    h, w = img.shape[:2]
    s = min(1.0, max_edge / float(max(h, w)))
    if s >= 1.0:
        return img, 1.0
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA), s


def _plausible(H: np.ndarray) -> bool:
    A = H[:2, :2]
    det = float(np.linalg.det(A))
    if not np.isfinite(H).all() or det <= 0:
        return False
    sv = np.linalg.svd(A, compute_uv=False)
    return 0.01 < sv[1] and sv[0] < 100 and sv[0] / max(sv[1], 1e-9) < 4 and abs(H[2, 0]) + abs(H[2, 1]) < 0.01


def match(img: np.ndarray, map_img: np.ndarray, map_feats=None, ratio: float = 0.75):
    """Homography from ``img`` to ``map_img`` pixels and its inlier count, or ``(None, n)``."""
    import cv2  # noqa: PLC0415

    kp1, des1, norm = _features(img)
    kp2, des2, _ = map_feats or _features(map_img)
    if des1 is None or des2 is None or len(kp1) < 4 or len(kp2) < 4:
        return None, 0
    pairs = cv2.BFMatcher(norm).knnMatch(des1, des2, k=2)
    good = [m for m, *rest in (p for p in pairs if p) if not rest or m.distance < ratio * rest[0].distance]
    if len(good) < 4:
        return None, len(good)
    src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    n = int(mask.sum()) if mask is not None else 0
    return (H if H is not None else None), n


def register(keyframes: Iterable[Any], map_img: np.ndarray,
             min_inliers: int = MIN_INLIERS) -> Optional[Dict[str, Any]]:
    """``{"H_ref_to_map", "inliers", "keyframe_t", "map_size"}`` for the best keyframe, or None.

    ``keyframes`` are :class:`core.objects.collect.Keyframe` (``image``, ``scale``,
    ``H_cur_to_ref``, ``t``).
    """
    if map_img is None or map_img.size == 0:
        return None
    small_map, ms = _scaled(map_img, MAP_MAX_EDGE)
    feats = _features(small_map)
    best = None
    for kf in keyframes:
        try:
            H_small, n = match(kf.image, small_map, feats)
        except Exception as exc:  # noqa: BLE001 - one bad keyframe never stops the others
            logger.info("georef: keyframe %.1fs failed: %s", kf.t, exc)
            continue
        if H_small is None or n < min_inliers:
            continue
        S = np.diag([kf.scale, kf.scale, 1.0])
        Sm_inv = np.diag([1.0 / ms, 1.0 / ms, 1.0])
        H = Sm_inv @ H_small @ S @ np.linalg.inv(np.asarray(kf.H_cur_to_ref, dtype=np.float64))
        H = H / H[2, 2]
        if not _plausible(H):
            continue
        if best is None or n > best["inliers"]:
            best = {"H_ref_to_map": H, "inliers": n, "keyframe_t": round(float(kf.t), 3)}
    if best is None:
        return None
    best["map_size"] = [int(map_img.shape[1]), int(map_img.shape[0])]
    return best


def apply(H: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Apply a 3x3 transform to (N, 2) points."""
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    p = np.hstack([xy, np.ones((len(xy), 1))]) @ np.asarray(H, dtype=np.float64).T
    return p[:, :2] / p[:, 2:3]
