"""Filters, ordering, stats and heatmaps over the object store.

Shared by the ``/videos/objects/`` endpoints and the chat. Cheap filters run in the database
(class, colour, state, speed, duration, stop, size, time, recorded date, rectangle); path filters
(areas, lines, sequences, turns, path similarity) and heading run in Python over the candidates'
points, capped at ``DVSA_OBJECTS_MAX_SCAN`` tracks per request.

``space`` picks the coordinates path filters use: ``map`` (orthomosaic pixels; tracks not
registered to the map never match) or ``ref`` (first-frame pixels).
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from django.conf import settings

from core.objects import heatmap as heat
from core.objects import scene

ORDERINGS = {
    "speed": "mean_speed_bl_s", "max_speed": "max_speed_bl_s", "duration": "duration_s",
    "first_t": "first_t", "last_t": "last_t", "recorded_at": "recorded_at", "size": "size_bl_px",
    "stop": "longest_stop_s", "track": "track_no",
}
GROUPS = ("class", "color", "state", "video", "minute")
DIRECTIONS = ("any", "left_to_right", "right_to_left")


class QueryError(ValueError):
    """A bad parameter; the message is safe to show the caller."""


@dataclass
class Shape:
    kind: str  # polygon | line
    coords: List[List[float]]
    space: Optional[str] = None  # from a saved zone; None = the request's space


@dataclass
class ObjectQuery:
    classes: List[str] = field(default_factory=list)
    colors: List[str] = field(default_factory=list)
    states: List[str] = field(default_factory=list)
    min_speed: Optional[float] = None
    max_speed: Optional[float] = None
    min_duration: Optional[float] = None
    max_duration: Optional[float] = None
    min_stop: Optional[float] = None
    max_stop: Optional[float] = None
    min_size: Optional[float] = None
    max_size: Optional[float] = None
    heading: Optional[float] = None
    heading_tol: float = 30.0
    t_from: Optional[float] = None
    t_to: Optional[float] = None
    recorded_from: Optional[dt.datetime] = None
    recorded_to: Optional[dt.datetime] = None
    bbox: Optional[List[float]] = None
    space: str = "map"
    enters: Optional[Shape] = None
    avoids: Optional[Shape] = None
    in_area: Optional[Shape] = None
    crosses: Optional[Shape] = None
    direction: str = "any"
    dwell_in: Optional[Shape] = None
    min_dwell: Optional[float] = None
    max_dwell: Optional[float] = None
    sequence: List[Shape] = field(default_factory=list)
    turn: Optional[str] = None
    similar_path_to: Optional[int] = None
    max_frechet: Optional[float] = None
    ordering: List[str] = field(default_factory=list)

    @property
    def needs_points(self) -> bool:
        return any([self.enters, self.avoids, self.in_area, self.crosses, self.dwell_in, self.sequence,
                    self.turn, self.similar_path_to is not None])


# -- parsing --------------------------------------------------------------------------------------
def _float(params, name) -> Optional[float]:
    raw = params.get(name)
    if raw in (None, ""):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise QueryError(f"{name} must be a number")
    if not math.isfinite(value):
        raise QueryError(f"{name} must be a number")
    return value


def _list(params, name) -> List[str]:
    raw = params.get(name)
    return [v.strip().lower() for v in str(raw).split(",") if v.strip()] if raw not in (None, "") else []


def _date(params, name, end: bool = False) -> Optional[dt.datetime]:
    raw = params.get(name)
    if raw in (None, ""):
        return None
    try:
        value = dt.datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    except ValueError:
        raise QueryError(f"{name} must be an ISO date or date-time")
    if len(str(raw)) == 10 and end:
        value = value + dt.timedelta(days=1) - dt.timedelta(microseconds=1)
    return value if value.tzinfo else value.replace(tzinfo=dt.timezone.utc)


def _coords(raw: str, name: str) -> List[List[float]]:
    """``x1,y1;x2,y2;...`` (or a JSON list) into ``[[x, y], ...]``."""
    import json  # noqa: PLC0415

    try:
        if str(raw).strip().startswith("["):
            pts = [[float(a), float(b)] for a, b in json.loads(raw)]
        else:
            pts = [[float(v) for v in pair.split(",")] for pair in str(raw).split(";") if pair.strip()]
            if any(len(p) != 2 for p in pts):
                raise ValueError
    except (ValueError, TypeError):
        raise QueryError(f"{name} must be a zone id or points as x1,y1;x2,y2;...")
    if not all(math.isfinite(v) for p in pts for v in p):
        raise QueryError(f"{name} has a non-finite coordinate")
    return pts


def _shape(params, name: str, kind: str, zone_lookup) -> Optional[Shape]:
    raw = params.get(name)
    if raw in (None, ""):
        return None
    raw = str(raw).strip()
    if raw.isdigit():
        zone = zone_lookup(int(raw))
        if zone is None:
            raise QueryError(f"{name}: zone {raw} not found")
        if zone.kind != kind:
            raise QueryError(f"{name}: zone {raw} is a {zone.kind}, not a {kind}")
        return Shape(zone.kind, zone.coords, zone.space)
    pts = _coords(raw, name)
    need = 3 if kind == "polygon" else 2
    if len(pts) < need:
        raise QueryError(f"{name} needs at least {need} points")
    return Shape(kind, pts)


def parse(params, zone_lookup=lambda pk: None) -> ObjectQuery:
    q = ObjectQuery()
    q.classes = _list(params, "class")
    q.colors = _list(params, "color")
    q.states = [s.upper() for s in _list(params, "state")]
    for name in ("min_speed", "max_speed", "min_duration", "max_duration", "min_stop", "max_stop",
                 "min_size", "max_size", "heading", "t_from", "t_to", "min_dwell", "max_dwell", "max_frechet"):
        setattr(q, name, _float(params, name))
    tol = _float(params, "heading_tol")
    if tol is not None:
        q.heading_tol = max(0.0, min(180.0, tol))
    if q.heading is not None:
        q.heading %= 360.0
    q.recorded_from = _date(params, "recorded_from")
    q.recorded_to = _date(params, "recorded_to", end=True)
    if params.get("bbox") not in (None, ""):
        try:
            box = [float(v) for v in str(params.get("bbox")).split(",")]
        except ValueError:
            box = []
        if len(box) != 4 or box[0] > box[2] or box[1] > box[3]:
            raise QueryError("bbox must be min_x,min_y,max_x,max_y")
        q.bbox = box
    q.space = str(params.get("space") or "map").lower()
    if q.space not in ("map", "ref"):
        raise QueryError("space must be map or ref")
    q.enters = _shape(params, "enters", "polygon", zone_lookup)
    q.avoids = _shape(params, "avoids", "polygon", zone_lookup)
    q.in_area = _shape(params, "in_area", "polygon", zone_lookup)
    q.dwell_in = _shape(params, "dwell_in", "polygon", zone_lookup)
    q.crosses = _shape(params, "crosses", "line", zone_lookup)
    q.direction = str(params.get("direction") or "any").lower()
    if q.direction not in DIRECTIONS:
        raise QueryError(f"direction must be one of {', '.join(DIRECTIONS)}")
    if params.get("sequence") not in (None, ""):
        ids = [v.strip() for v in str(params.get("sequence")).split(",") if v.strip()]
        if len(ids) < 2 or not all(v.isdigit() for v in ids):
            raise QueryError("sequence must be two or more zone ids, comma-separated")
        q.sequence = [_shape({"z": v}, "z", "polygon", zone_lookup) for v in ids]
    turn = str(params.get("turn") or "").lower().strip()
    if turn:
        if not all(w in ("left", "right") for w in turn.split("_then_")):
            raise QueryError("turn must be left, right or a chain like left_then_right")
        q.turn = turn
    sim = params.get("similar_path_to")
    if sim not in (None, ""):
        if not str(sim).isdigit():
            raise QueryError("similar_path_to must be a track id")
        q.similar_path_to = int(sim)
    order = _list(params, "ordering")
    for o in order:
        if o.lstrip("-") not in ORDERINGS:
            raise QueryError(f"ordering must use {', '.join(sorted(ORDERINGS))} (prefix - for descending)")
    q.ordering = order
    return q


# -- database filters -----------------------------------------------------------------------------
def apply_db(qs, q: ObjectQuery):
    from django.db.models import Q  # noqa: PLC0415

    if q.classes:
        qs = qs.filter(object_class__in=q.classes)
    if q.colors:
        qs = qs.filter(color_name__in=q.colors)
    if q.states:
        qs = qs.filter(dominant_state__in=q.states)
    for lo, hi, col in ((q.min_speed, q.max_speed, "mean_speed_bl_s"), (q.min_duration, q.max_duration, "duration_s"),
                        (q.min_stop, q.max_stop, "longest_stop_s"), (q.min_size, q.max_size, "size_bl_px")):
        if lo is not None:
            qs = qs.filter(**{f"{col}__gte": lo})
        if hi is not None:
            qs = qs.filter(**{f"{col}__lte": hi})
    if q.t_from is not None:
        qs = qs.filter(last_t__gte=q.t_from)
    if q.t_to is not None:
        qs = qs.filter(first_t__lte=q.t_to)
    if q.recorded_from is not None:
        qs = qs.filter(recorded_at__gte=q.recorded_from)
    if q.recorded_to is not None:
        qs = qs.filter(recorded_at__lte=q.recorded_to)
    if q.bbox is not None:
        p = q.space
        x0, y0, x1, y1 = q.bbox
        qs = qs.filter(Q(**{f"{p}_max_x__gte": x0, f"{p}_min_x__lte": x1,
                            f"{p}_max_y__gte": y0, f"{p}_min_y__lte": y1}))
    if q.ordering:
        cols = []
        for o in q.ordering:
            col = ORDERINGS[o.lstrip("-")]
            cols.append(f"-{col}" if o.startswith("-") else col)
        from django.db.models import F  # noqa: PLC0415

        qs = qs.order_by(*[F(c.lstrip("-")).desc(nulls_last=True) if c.startswith("-")
                           else F(c).asc(nulls_last=True) for c in cols], "id")
    return qs


# -- path filters ---------------------------------------------------------------------------------
def max_scan() -> int:
    return int(getattr(settings, "DVSA_OBJECTS_MAX_SCAN", 2000) or 2000)


def path_of(track, space: str) -> Optional[Tuple[np.ndarray, np.ndarray, List[str]]]:
    """``(ts, xy, states)`` of a track in ``space``; None if a map position is missing."""
    pts = list(track.points.all())
    if not pts:
        return None
    if space == "map":
        if any(p.map_x is None or p.map_y is None for p in pts):
            return None
        xy = np.array([[p.map_x, p.map_y] for p in pts], dtype=float)
    else:
        xy = np.array([[p.ref_x, p.ref_y] for p in pts], dtype=float)
    return np.array([p.t for p in pts], dtype=float), xy, [p.state for p in pts]


def _space_ok(shape: Optional[Shape], space: str) -> bool:
    return shape is None or shape.space in (None, space)


def path_matches(track, q: ObjectQuery, reference: Optional[np.ndarray] = None) -> bool:
    path = path_of(track, q.space)
    if path is None:
        return False
    ts, xy, _ = path
    if q.enters and not scene.enters(q.enters.coords, ts, xy):
        return False
    if q.avoids and not scene.avoids(q.avoids.coords, ts, xy):
        return False
    if q.in_area and not scene.enters(q.in_area.coords, ts, xy, q.t_from, q.t_to):
        return False
    if q.crosses and not scene.crosses(q.crosses.coords, ts, xy, q.direction):
        return False
    if q.dwell_in:
        d = scene.dwell(q.dwell_in.coords, ts, xy)
        if d <= 0 or (q.min_dwell is not None and d < q.min_dwell) or (q.max_dwell is not None and d > q.max_dwell):
            return False
    if q.sequence and not scene.sequence([s.coords for s in q.sequence], ts, xy):
        return False
    if q.turn and not scene.matches_turns(q.turn, scene.turns(ts, xy, track.size_bl_px)):
        return False
    if reference is not None:
        limit = q.max_frechet if q.max_frechet is not None else 3.0 * (track.size_bl_px or 20.0)
        if scene.frechet(xy, reference) > limit:
            return False
    return True


def run(qs, q: ObjectQuery) -> Tuple[List[Any], Dict[str, Any]]:
    """Matching tracks (a list) and notes: ``{"scanned", "capped", "space"}``."""
    for shape in [q.enters, q.avoids, q.in_area, q.crosses, q.dwell_in, *q.sequence]:
        if not _space_ok(shape, q.space):
            raise QueryError(f"a zone drawn in '{shape.space}' space can't be used with space={q.space}")
    reference = None
    if q.similar_path_to is not None:
        ref_track = qs.filter(pk=q.similar_path_to).first()  # qs is already the caller's own tracks
        if ref_track is None:
            raise QueryError("similar_path_to: track not found")
        ref_path = path_of(ref_track, q.space)
        if ref_path is None:
            raise QueryError("similar_path_to: that track has no positions in this space")
        reference = ref_path[1]
        qs = qs.exclude(pk=ref_track.pk)
    qs = apply_db(qs, q)
    notes: Dict[str, Any] = {"space": q.space}
    if not q.needs_points and q.heading is None:
        return qs, notes
    cap = max_scan()
    candidates = list(qs.prefetch_related("points")[:cap + 1]) if q.needs_points else list(qs[:cap + 1])
    notes["capped"] = len(candidates) > cap
    candidates = candidates[:cap]
    notes["scanned"] = len(candidates)
    out = []
    for track in candidates:
        if q.heading is not None and not scene.heading_matches(track.heading_deg, q.heading, q.heading_tol):
            continue
        if q.needs_points and not path_matches(track, q, reference):
            continue
        out.append(track)
    return out, notes


# -- stats ----------------------------------------------------------------------------------------
def _peak(intervals: List[Tuple[float, float]]) -> Tuple[int, Optional[float]]:
    events = sorted([(a, 1) for a, _ in intervals] + [(b, -1) for _, b in intervals], key=lambda e: (e[0], -e[1]))
    best, at, cur = 0, None, 0
    for t, d in events:
        cur += d
        if cur > best:
            best, at = cur, t
    return best, at


def stats(tracks, group_by: str, q: ObjectQuery) -> Dict[str, Any]:
    if group_by not in GROUPS:
        raise QueryError(f"group_by must be one of {', '.join(GROUPS)}")
    tracks = list(tracks)
    groups: Dict[Any, Dict[str, Any]] = {}

    def bucket(key):
        return groups.setdefault(key, {"key": key, "count": 0, "total_duration_s": 0.0, "moving_s": 0.0,
                                       "stationary_s": 0.0})

    for tr in tracks:
        if group_by == "minute":
            times = None
            if q.in_area is not None:
                path = path_of(tr, q.space)
                if path is not None:
                    ts, xy, _ = path
                    times = ts[scene.inside(q.in_area.coords, xy)]
            minutes = (sorted({int(t // 60) for t in times}) if times is not None
                       else list(range(int(tr.first_t // 60), int(tr.last_t // 60) + 1)))
            for m in minutes:
                b = bucket(m)
                b["count"] += 1
            continue
        key = {"class": tr.object_class, "color": tr.color_name or "unknown", "state": tr.dominant_state,
               "video": tr.video_id or f"upload-{tr.upload_id}"}[group_by]
        b = bucket(key)
        b["count"] += 1
        b["total_duration_s"] += tr.duration_s or 0.0
        b["moving_s"] += tr.moving_s or 0.0
        b["stationary_s"] += tr.stationary_s or 0.0
    rows = list(groups.values())
    for r in rows:
        for k in ("total_duration_s", "moving_s", "stationary_s"):
            r[k] = round(r[k], 2)
    if group_by == "minute":
        rows = [{"minute": r["key"], "count": r["count"]} for r in sorted(rows, key=lambda r: r["key"])]
    else:
        rows.sort(key=lambda r: (-r["count"], str(r["key"])))
    per_video: Dict[Any, List[Tuple[float, float]]] = {}
    for tr in tracks:
        per_video.setdefault(tr.video_id or f"u{tr.upload_id}", []).append((tr.first_t, tr.last_t))
    peak, peak_at, peak_video = 0, None, None
    for vid, iv in per_video.items():
        n, at = _peak(iv)
        if n > peak:
            peak, peak_at, peak_video = n, at, vid
    return {"group_by": group_by, "total": len(tracks), "groups": rows,
            "peak_simultaneous": peak, "peak_at_t": peak_at, "peak_video": peak_video}


# -- heatmaps -------------------------------------------------------------------------------------
def heatmap(tracks, kind: str, space: str, cell: float) -> Dict[str, Any]:
    paths = []
    map_size = None
    for tr in tracks:
        p = path_of(tr, space)
        if p is None:
            continue
        paths.append(p)
        if space == "map" and not map_size:
            map_size = (tr.quality or {}).get("map_size")
    if not paths:
        return {"tracks": 0}
    if map_size:
        extent = (0.0, 0.0, float(map_size[0]), float(map_size[1]))
    else:
        allxy = np.vstack([xy for _, xy, _ in paths])
        lo, hi = allxy.min(axis=0) - cell, allxy.max(axis=0) + cell
        extent = (float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]))
    grid = heat.build(kind, paths, extent, cell)
    out_size = (int(round(extent[2] - extent[0])), int(round(extent[3] - extent[1])))
    return {"tracks": len(paths), "grid": grid, "extent": [round(v, 2) for v in extent], "cell": cell,
            "out_size": out_size, "hotspots": heat.summary(grid, extent, cell)}
