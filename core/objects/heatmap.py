"""Activity, dwell and common-path grids (essay §3), sized to the map they are laid over.

- ``activity``: sightings per cell;
- ``dwell``: stationary seconds per cell (each stationary sighting credited until the next one);
- ``paths``: distinct tracks whose path passes through the cell, so common routes stand out.

Input tracks are ``(ts, xy, states)`` in one coordinate space; ``extent`` is
``(min_x, min_y, max_x, max_y)`` of that space (the orthomosaic size, or the paths' extent).
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

KINDS = ("activity", "dwell", "paths")
MAX_GAP_S = 2.0


def grid_shape(extent, cell: float) -> Tuple[int, int]:
    x0, y0, x1, y1 = extent
    return max(1, int(np.ceil((y1 - y0) / cell))), max(1, int(np.ceil((x1 - x0) / cell)))


def _cells(xy: np.ndarray, extent, cell: float, shape) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x0, y0 = extent[0], extent[1]
    cx = np.floor((xy[:, 0] - x0) / cell).astype(int)
    cy = np.floor((xy[:, 1] - y0) / cell).astype(int)
    ok = (cx >= 0) & (cy >= 0) & (cx < shape[1]) & (cy < shape[0])
    return cy, cx, ok


def build(kind: str, tracks: Iterable[Tuple[np.ndarray, np.ndarray, Sequence[str]]], extent,
          cell: float = 16.0) -> np.ndarray:
    import cv2  # noqa: PLC0415

    if kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}")
    shape = grid_shape(extent, cell)
    grid = np.zeros(shape, dtype=np.float64)
    for ts, xy, states in tracks:
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        if len(xy) == 0:
            continue
        cy, cx, ok = _cells(xy, extent, cell, shape)
        if kind == "activity":
            np.add.at(grid, (cy[ok], cx[ok]), 1.0)
        elif kind == "dwell":
            ts = np.asarray(ts, dtype=np.float64)
            steps = np.diff(ts)
            default = float(np.median(steps)) if len(steps) else 0.0
            dt = np.minimum(np.append(steps, default), MAX_GAP_S)
            st = np.array([s == "STATIONARY" for s in states], dtype=bool)
            sel = ok & st
            np.add.at(grid, (cy[sel], cx[sel]), dt[sel])
        else:
            mask = np.zeros(shape, dtype=np.uint8)
            pts = np.stack([np.clip(cx, 0, shape[1] - 1), np.clip(cy, 0, shape[0] - 1)], 1).astype(np.int32)
            if len(pts) == 1:
                mask[pts[0, 1], pts[0, 0]] = 1
            else:
                cv2.polylines(mask, [pts.reshape(-1, 1, 2)], False, 1, 1)
            grid += mask
    return grid


def to_png(grid: np.ndarray, out_size: Optional[Tuple[int, int]] = None) -> bytes:
    """A colour PNG (transparent where the grid is zero), resized to ``out_size`` (w, h)."""
    import cv2  # noqa: PLC0415

    peak = float(grid.max()) if grid.size else 0.0
    norm = np.zeros(grid.shape, dtype=np.uint8) if peak <= 0 else \
        np.clip(np.sqrt(grid / peak) * 255.0, 0, 255).astype(np.uint8)
    rgb = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
    alpha = np.where(grid > 0, 170, 0).astype(np.uint8)
    img = np.dstack([rgb, alpha])
    if out_size:
        img = cv2.resize(img, (int(out_size[0]), int(out_size[1])), interpolation=cv2.INTER_NEAREST)
    ok, buf = cv2.imencode(".png", img)
    if not ok:  # pragma: no cover
        raise RuntimeError("PNG encoding failed")
    return buf.tobytes()


def summary(grid: np.ndarray, extent, cell: float, top: int = 5) -> List[dict]:
    """The ``top`` hottest cells as ``{"x", "y", "value"}`` (cell centres in the map space)."""
    if grid.size == 0:
        return []
    flat = np.argsort(grid, axis=None)[::-1][:top]
    out = []
    for f in flat:
        r, c = np.unravel_index(f, grid.shape)
        if grid[r, c] <= 0:
            break
        out.append({"x": round(extent[0] + (c + 0.5) * cell, 1), "y": round(extent[1] + (r + 0.5) * cell, 1),
                    "value": round(float(grid[r, c]), 3)})
    return out
