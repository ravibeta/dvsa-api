"""Area and line filters on a track's path (essay §2: scene filters on the ground, not the image).

Every function takes the path as arrays ``ts`` (seconds) and ``xy`` (N, 2) in one coordinate space
(map or first frame) and shapes in the same space. Polygons are lists of ``[x, y]`` (at least 3);
lines are lists of ``[x, y]`` (at least 2, a polyline).

Line direction: walking along the line from its first point to its last, with image y pointing
down, ``left_to_right`` is a crossing from the walker's left-hand side to the right-hand side.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

from .derive import angle_diff, heading_deg, smooth_path

MAX_GAP_S = 2.0  # time between sightings credited to dwell at most
TURN_DEG = 45.0


def polygon(coords):
    from shapely.geometry import Polygon  # noqa: PLC0415

    return Polygon([(float(x), float(y)) for x, y in coords])


def inside(coords, xy: np.ndarray) -> np.ndarray:
    import shapely  # noqa: PLC0415

    if len(xy) == 0:
        return np.zeros(0, dtype=bool)
    poly = polygon(coords)
    return np.asarray(shapely.contains_xy(poly, xy[:, 0], xy[:, 1])) | np.asarray(
        shapely.intersects_xy(poly.boundary, xy[:, 0], xy[:, 1]))


def enters(coords, ts, xy, t_from: Optional[float] = None, t_to: Optional[float] = None) -> bool:
    m = inside(coords, xy)
    if t_from is not None:
        m &= ts >= t_from
    if t_to is not None:
        m &= ts <= t_to
    return bool(m.any())


def avoids(coords, ts, xy) -> bool:
    return not bool(inside(coords, xy).any())


def dwell(coords, ts, xy, max_gap_s: float = MAX_GAP_S) -> float:
    """Seconds inside the polygon: each consecutive pair of sightings both inside adds its gap."""
    m = inside(coords, xy)
    if len(ts) < 2:
        return 0.0
    dt = np.minimum(np.diff(ts), max_gap_s)
    return round(float(dt[m[:-1] & m[1:]].sum()), 3)


def _side(a, b, p) -> float:
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def crossings(line_coords, ts, xy) -> List[dict]:
    """Every crossing of the path over the polyline: ``{"t", "direction"}``."""
    from shapely.geometry import LineString  # noqa: PLC0415

    out: List[dict] = []
    if len(xy) < 2:
        return out
    pts = [(float(x), float(y)) for x, y in line_coords]
    for i in range(len(xy) - 1):
        p, q = xy[i], xy[i + 1]
        if np.allclose(p, q):
            continue
        seg = LineString([tuple(p), tuple(q)])
        for a, b in zip(pts, pts[1:]):
            edge = LineString([a, b])
            if not seg.intersects(edge):
                continue
            sp, sq = _side(a, b, p), _side(a, b, q)
            if sp == 0 and sq == 0:
                continue  # moving along the line
            direction = "left_to_right" if sp < sq else "right_to_left"
            out.append({"t": round(float(ts[i + 1]), 3), "direction": direction})
            break
    return out


def crosses(line_coords, ts, xy, direction: str = "any") -> bool:
    found = crossings(line_coords, ts, xy)
    return any(direction in ("any", c["direction"]) for c in found)


def sequence(zones: Sequence, ts, xy) -> bool:
    """Whether the path enters each polygon in ``zones`` in that order."""
    masks = [inside(z, xy) for z in zones]
    k = 0
    for i in range(len(xy)):
        while k < len(masks) and masks[k][i]:
            k += 1
        if k == len(masks):
            return True
    return k == len(masks)


def turns(ts, xy, body_len: Optional[float] = None, turn_deg: float = TURN_DEG) -> List[str]:
    """Turn events along the smoothed path: ``"left"`` / ``"right"`` each time the heading has
    changed by ``turn_deg`` in one direction. Steps shorter than half a body length are skipped."""
    sm = smooth_path(np.asarray(ts, dtype=float), np.asarray(xy, dtype=float))
    min_step = 0.5 * body_len if body_len else 1.0
    heads: List[float] = []
    last = sm[0] if len(sm) else None
    for p in sm[1:]:
        d = p - last
        if float(np.hypot(*d)) >= min_step:
            heads.append(heading_deg(float(d[0]), float(d[1])))
            last = p
    events: List[str] = []
    acc = 0.0
    for a, b in zip(heads, heads[1:]):
        change = ((b - a + 180.0) % 360.0) - 180.0  # + clockwise = right turn (y down)
        if acc and np.sign(change) != np.sign(acc) and change != 0:
            acc = 0.0
        acc += change
        if abs(acc) >= turn_deg:
            events.append("right" if acc > 0 else "left")
            acc = 0.0
    # merge repeats: one long bend counts once
    merged: List[str] = []
    for e in events:
        if not merged or merged[-1] != e:
            merged.append(e)
    return merged


def matches_turns(pattern: str, events: List[str]) -> bool:
    """``pattern`` like ``"left"`` or ``"left_then_right"``: the events contain it in order."""
    want = [w for w in pattern.lower().split("_then_") if w]
    k = 0
    for e in events:
        if k < len(want) and e == want[k]:
            k += 1
    return k == len(want)


def frechet(xy_a: np.ndarray, xy_b: np.ndarray) -> float:
    import shapely  # noqa: PLC0415
    from shapely.geometry import LineString, Point  # noqa: PLC0415

    def geom(xy):
        xy = np.asarray(xy, dtype=float)
        return Point(*xy[0]) if len(xy) == 1 else LineString(xy)

    return float(shapely.frechet_distance(geom(xy_a), geom(xy_b)))


def heading_matches(h: Optional[float], want: float, tol: float) -> bool:
    return h is not None and angle_diff(h, want) <= tol
