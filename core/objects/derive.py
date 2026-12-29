"""Per-track figures for the object store, computed from a track's sightings.

A *point* is a dict ``{t, box, ref_x, ref_y, map_x, map_y, state, speed_bl_s}``: ``t`` in seconds
from the start of the processed range, ``box`` the frame box (xyxy) or None, ``ref_*`` the position
in first-frame pixels, ``map_*`` the position on the orthomosaic (None when not registered).

Headings are degrees clockwise from "up" in the coordinate space used (map when registered, else
first frame): 0 = up, 90 = right, 180 = down, 270 = left.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

MOVING, STATIONARY, UNKNOWN = "MOVING", "STATIONARY", "UNKNOWN"
MIN_STOP_S = 0.5
SMOOTH_BIN_S = 0.5


def _xy(points: Sequence[Dict[str, Any]], space: str) -> Optional[np.ndarray]:
    kx, ky = f"{space}_x", f"{space}_y"
    if not points or any(p.get(kx) is None or p.get(ky) is None for p in points):
        return None
    return np.array([[float(p[kx]), float(p[ky])] for p in points])


def smooth_path(ts: np.ndarray, xy: np.ndarray, bin_s: float = SMOOTH_BIN_S) -> np.ndarray:
    """Median position per ``bin_s`` window: raw sums over every frame mostly measure jitter."""
    if len(xy) == 0:
        return xy
    bins = np.floor((ts - ts[0]) / bin_s).astype(int)
    return np.array([np.median(xy[bins == b], axis=0) for b in np.unique(bins)])


def heading_deg(dx: float, dy: float) -> float:
    """Clockwise from up (image y grows downwards)."""
    return round(math.degrees(math.atan2(dx, -dy)) % 360.0, 1)


def angle_diff(a: float, b: float) -> float:
    """Smallest absolute difference between two headings, in degrees."""
    d = abs((a - b) % 360.0)
    return min(d, 360.0 - d)


def stops(points: Sequence[Dict[str, Any]], min_s: float = MIN_STOP_S) -> List[List[float]]:
    """``[start, end]`` of each run of STATIONARY sightings lasting at least ``min_s``.

    A run lasts from its first stationary sighting to the next sighting that is not stationary (or
    the run's last sighting when the track ends stopped).
    """
    out: List[List[float]] = []
    start = None
    last_t = None
    for p in points:
        t = float(p["t"])
        if p.get("state") == STATIONARY:
            if start is None:
                start = t
            last_t = t
        elif start is not None:
            if t - start >= min_s:
                out.append([round(start, 3), round(t, 3)])
            start = None
    if start is not None and last_t is not None and last_t - start >= min_s:
        out.append([round(start, 3), round(last_t, 3)])
    return out


def state_durations(points: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    """Seconds per state, each sighting credited until the next one (the last gets the median step)."""
    d = {MOVING: 0.0, STATIONARY: 0.0, UNKNOWN: 0.0}
    if not points:
        return d
    ts = np.array([float(p["t"]) for p in points])
    steps = np.diff(ts)
    default = float(np.median(steps)) if len(steps) else 0.0
    for i, p in enumerate(points):
        dt = float(steps[i]) if i < len(steps) else default
        d[p.get("state") or UNKNOWN] = d.get(p.get("state") or UNKNOWN, 0.0) + dt
    return d


def dominant_state(points: Sequence[Dict[str, Any]]) -> str:
    known = [p.get("state") for p in points if p.get("state") in (MOVING, STATIONARY)]
    return max(set(known), key=known.count) if known else UNKNOWN


def body_length(points: Sequence[Dict[str, Any]]) -> Optional[float]:
    """Median longer box side of the sightings (frame px); None without boxes."""
    sides = [max(b[2] - b[0], b[3] - b[1]) for b in (p.get("box") for p in points) if b]
    return float(np.median(sides)) if sides else None


def summarize(points: Sequence[Dict[str, Any]], body_len_px: Optional[float]) -> Dict[str, Any]:
    """Stops, heading, path, size, speeds and extents of one track's ``points`` (sorted by t)."""
    pts = sorted(points, key=lambda p: float(p["t"]))
    ts = np.array([float(p["t"]) for p in pts]) if pts else np.zeros(0)
    ref = _xy(pts, "ref")
    mp = _xy(pts, "map")
    out: Dict[str, Any] = {"stops": stops(pts)}
    out["longest_stop_s"] = round(max((b - a for a, b in out["stops"]), default=0.0), 3)
    bl = float(body_len_px) if body_len_px else None
    out["size_bl_px"] = round(bl, 2) if bl else None
    path = net = None
    if ref is not None and len(ref) > 1:
        sm = smooth_path(ts, ref)
        if len(sm) > 1:
            path = float(np.linalg.norm(np.diff(sm, axis=0), axis=1).sum())
            net = float(np.linalg.norm(sm[-1] - sm[0]))
    out["path_length_bl"] = round(path / bl, 2) if (bl and path is not None) else None
    out["net_displacement_bl"] = round(net / bl, 2) if (bl and net is not None) else None
    # Heading on the map when every point is registered, otherwise in first-frame pixels.
    head_xy = mp if mp is not None else ref
    out["heading_deg"] = None
    if head_xy is not None and len(head_xy) > 1 and net is not None and (not bl or net >= 0.5 * bl):
        sm = smooth_path(ts, head_xy)
        if len(sm) > 1:
            dx, dy = sm[-1] - sm[0]
            if abs(dx) + abs(dy) > 1e-9:
                out["heading_deg"] = heading_deg(float(dx), float(dy))
    speeds = [float(p["speed_bl_s"]) for p in pts if p.get("speed_bl_s") is not None]
    out["mean_speed_bl_s"] = round(float(np.mean(speeds)), 4) if speeds else None
    out["max_speed_bl_s"] = round(float(np.max(speeds)), 4) if speeds else None
    out["ref_bbox"] = _bbox(ref)
    out["map_bbox"] = _bbox(mp)
    return out


def _bbox(xy: Optional[np.ndarray]) -> Optional[List[float]]:
    if xy is None or len(xy) == 0:
        return None
    return [round(float(v), 2) for v in (*xy.min(axis=0), *xy.max(axis=0))]


def speeds_from_positions(points: List[Dict[str, Any]], body_len_px: Optional[float],
                          window_s: float = 1.0, stationary_bl_s: float = 0.15) -> None:
    """Fill ``speed_bl_s`` and ``state`` from positions alone (for trackers without states).

    Speed is the displacement over about ``window_s`` around each sighting, in body lengths per
    second; under ``stationary_bl_s`` the sighting is STATIONARY. Without a body length or time the
    state stays UNKNOWN.
    """
    if not points:
        return
    ts = np.array([float(p["t"]) for p in points])
    xy = np.array([[float(p["ref_x"]), float(p["ref_y"])] for p in points])
    for i, p in enumerate(points):
        lo = int(np.searchsorted(ts, ts[i] - window_s / 2, side="left"))
        hi = int(np.searchsorted(ts, ts[i] + window_s / 2, side="right")) - 1
        dt = ts[hi] - ts[lo]
        if not body_len_px or hi <= lo or dt <= 0:
            p.setdefault("speed_bl_s", None)
            p.setdefault("state", UNKNOWN)
            continue
        v = float(np.linalg.norm(xy[hi] - xy[lo]) / dt / body_len_px)
        p["speed_bl_s"] = round(v, 4)
        p["state"] = STATIONARY if v < stationary_bl_s else MOVING


# -- colour ---------------------------------------------------------------------------------------
def color_name(bgr: Iterable[float]) -> str:
    """A coarse colour name for one BGR colour."""
    import cv2  # noqa: PLC0415

    b, g, r = (int(round(float(v))) for v in bgr)
    h, s, v = (int(x) for x in cv2.cvtColor(np.uint8([[[b, g, r]]]), cv2.COLOR_BGR2HSV)[0, 0])
    if v < 60:
        return "black"
    if s < 45:
        return "white" if v > 185 else "gray"
    if h < 8 or h >= 165:
        return "red"
    if h < 20:
        return "orange" if v > 150 else "brown"
    if h < 34:
        return "yellow"
    if h < 85:
        return "green"
    if h < 130:
        return "blue"
    return "purple"


def crop_colors(crop_bgr: Optional[np.ndarray], k: int = 3) -> Dict[str, Any]:
    """Top-``k`` colours of the crop's centre (the box edges are mostly road) and a colour name."""
    if crop_bgr is None or crop_bgr.size == 0:
        return {"colors": [], "color_name": ""}
    from apps.analytics.routines.histograms import dominant_colors  # noqa: PLC0415

    h, w = crop_bgr.shape[:2]
    cy, cx = h // 5, w // 5
    centre = crop_bgr[cy:h - cy or h, cx:w - cx or w]
    if centre.size < 3 * k:
        centre = crop_bgr
    n = max(1, min(k, centre.shape[0] * centre.shape[1]))
    found = dominant_colors(centre, k=n)
    colors = [{"hex": "#{2:02x}{1:02x}{0:02x}".format(*c["color_bgr"]), "share": round(c["fraction"], 3),
               "name": color_name(c["color_bgr"])} for c in found]
    return {"colors": colors, "color_name": colors[0]["name"] if colors else ""}
