"""Camera position priors for the OpenDroneMap orthomosaic, from a DJI flight record.

OpenDroneMap's own image matching fails on many forward-tilted drone videos (fragments, smeared
triangles). Given each frame's GPS position (``geo.txt``) and masks that hide the distant,
near-horizon part of oblique frames, it builds one clean map instead (video 3 of account 5:
5 matching features with the 3D map's top-down view before, 23 after).

A flight record does not say when the video was recording, so the video is placed in the flight
by fitting its SLAM camera track (from ``/vggt-slam``) to the GPS track: a similarity transform at
every candidate start time, keeping the best fit.

:func:`priors` returns ``(priors, None)`` or ``(None, reason)``. Every reason means: build the
orthomosaic with OpenDroneMap alone, as before. Never raises.
"""

from __future__ import annotations

import json
import logging
import math
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
from django.conf import settings

logger = logging.getLogger("apps.videos")

FLIGHT_LOG = "flight_record.txt"
_EARTH_RADIUS_M = 6378137.0
# The fit's RMS error over the track's spread. A wrong placement is far above this.
MAX_RELATIVE_ERROR = 0.08
# A camera tilted less than this below the horizon sees distant ground near the top of its frames.
OBLIQUE_PITCH_DEG = -60.0
# Start times whose fit error is within this share of the best count as equally good.
FLAT_TOLERANCE = 0.0005


def flight_log_blob_name(account_id, video_pk) -> str:
    return f"{account_id}/images/{video_pk}/{FLIGHT_LOG}"


def _setting(name: str, default):
    return getattr(settings, name, default)


def mask_keep_bottom() -> float:
    return float(_setting("DVSA_ORTHOMOSAIC_MASK_KEEP_BOTTOM", 0.55))


def gps_accuracy_m() -> float:
    return float(_setting("DVSA_ORTHOMOSAIC_GPS_ACCURACY_M", 10))


def _local_enu(fixes, lat0: float, lon0: float) -> np.ndarray:
    k = math.cos(math.radians(lat0))
    return np.array([[math.radians(f["lon"] - lon0) * _EARTH_RADIUS_M * k,
                      math.radians(f["lat"] - lat0) * _EARTH_RADIUS_M, f["h"]] for f in fixes])


def _similarity_error(src: np.ndarray, dst: np.ndarray) -> float:
    """RMS error of the best similarity transform (Umeyama) taking ``src`` onto ``dst``."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    u, s, vt = np.linalg.svd(b.T @ a / len(src))
    d = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        d[2, 2] = -1
    rot = u @ d @ vt
    var = (a ** 2).sum(1).mean()
    if var <= 0:
        return math.inf
    scale = np.trace(np.diag(s) @ d) / var
    res = b - scale * (rot @ a.T).T
    return math.sqrt((res ** 2).sum(1).mean())


def align(track: Dict[str, Any], centers: np.ndarray, times: np.ndarray,
          coarse_s: float = 1.0, fine_s: float = 0.1) -> Optional[Dict[str, float]]:
    """Where the video starts in the flight: ``{"start_s", "rms_m", "relative"}`` or ``None``.

    ``centers`` are the SLAM camera centres at video times ``times`` (seconds). Every start time
    is tried ``coarse_s`` apart, then ``fine_s`` apart around the best one. Near the answer the
    error is often flat over about a second (video 3 of account 5: 9.74 m from 304.6 to 305.4 s),
    yet the orthomosaic is not: 304.2 s gave 7 matching features with the 3D view, 304.6 s gave
    31. So the middle of the flat stretch is returned, not its first point.
    """
    fixes = track["fixes"]
    t = np.array([f["t"] for f in fixes])
    enu = _local_enu(fixes, fixes[0]["lat"], fixes[0]["lon"])
    last = t[-1] - float(times[-1] - times[0])

    def fit(start: float) -> Optional[Tuple[float, float, float]]:
        """``(start, rms, relative)``, unrounded so near-equal fits compare correctly."""
        g = np.stack([np.interp(start + times, t, enu[:, i]) for i in range(3)], 1)
        spread = math.sqrt(((g - g.mean(0)) ** 2).sum(1).mean())
        if spread < 20:  # hovering: no shape to fit
            return None
        rms = _similarity_error(centers, g)
        return float(start), rms, rms / spread

    def scan(starts):
        return [f for f in map(fit, starts) if f]

    coarse = scan(np.arange(t[0], last + 1e-9, coarse_s))
    if not coarse:
        return None
    best = min(coarse, key=lambda f: f[2])
    lo, hi = max(t[0], best[0] - coarse_s), min(last, best[0] + coarse_s)
    fine = scan(np.arange(lo, hi + 1e-9, fine_s)) or [best]
    i = min(range(len(fine)), key=lambda k: fine[k][2])
    limit = fine[i][2] * (1 + FLAT_TOLERANCE)
    a = b = i
    while a > 0 and fine[a - 1][2] <= limit:
        a -= 1
    while b < len(fine) - 1 and fine[b + 1][2] <= limit:
        b += 1
    start, rms, rel = fine[(a + b) // 2]
    return {"start_s": round(start, 2), "rms_m": round(rms, 2), "relative": round(rel, 4),
            "flat_from_s": round(fine[a][0], 2), "flat_to_s": round(fine[b][0], 2)}


def position_at(track: Dict[str, Any], start_s: float) -> Callable[[float], Tuple[float, float, float]]:
    """``video seconds -> (longitude, latitude, height above take-off)``."""
    fixes = track["fixes"]
    t = np.array([f["t"] for f in fixes])
    cols = {k: np.array([f[k] for f in fixes]) for k in ("lon", "lat", "h")}

    def at(seconds: float) -> Tuple[float, float, float]:
        x = start_s + seconds
        return tuple(float(np.interp(x, t, cols[k])) for k in ("lon", "lat", "h"))  # type: ignore[return-value]
    return at


def median_pitch(track: Dict[str, Any], start_s: float, end_s: float) -> Optional[float]:
    vals = [p for t, p in track["gimbal"] if start_s <= t <= end_s]
    return float(np.median(vals)) if vals else None


def priors(account_id, video_pk, config=None) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Camera priors for the video's orthomosaic, or ``(None, why not)``."""
    try:
        return _priors(account_id, video_pk, config)
    except Exception as exc:  # noqa: BLE001 - priors are optional; never break the job
        logger.warning("orthomosaic priors for video %s failed: %s", video_pk, exc)
        return None, f"the flight record could not be used ({str(exc)[:200]})"


def _priors(account_id, video_pk, config):
    from apps.videos import vggt_slam  # noqa: PLC0415
    from core.azure import dji_flight_log  # noqa: PLC0415

    if not vggt_slam.allowed():
        return None, "3D reconstruction is not enabled on this server"
    config = config or vggt_slam.AzureEnvironmentConfig.from_settings()
    manifest = vggt_slam.load_manifest(config, str(account_id), int(video_pk))
    stages = (manifest or {}).get("stages") or {}
    rec = stages.get("reconstruct") or {}
    if rec.get("status") != vggt_slam.COMPLETED:
        return None, "the video has no completed 3D reconstruction"
    if (rec.get("summary") or {}).get("engine") != "slam":
        return None, "the video's 3D reconstruction did not use the slam engine"
    cam_file = next((f for f in rec.get("files") or [] if f.endswith("cameras.json")), None)
    interval = ((stages.get("keyframes") or {}).get("summary") or {}).get("interval_s")
    if not cam_file or not interval:
        return None, "the video's 3D reconstruction has no camera positions"
    container = vggt_slam._container_client(config)
    log_blob = container.get_blob_client(flight_log_blob_name(account_id, video_pk))
    if not log_blob.exists():
        return None, "no flight record was uploaded for this video"
    track = dji_flight_log.track(log_blob.download_blob().readall())
    cams = (vggt_slam._read_blob_json(config, f"{vggt_slam.blob_prefix(str(account_id), int(video_pk))}/{cam_file}")
            or {}).get("cameras") or []
    if len(cams) < 10:
        return None, "the video's 3D reconstruction has too few camera positions"
    cams = sorted(cams, key=lambda c: c["frame"])
    centers = np.array([c["center"] for c in cams], dtype=float)
    times = np.array([(int("".join(ch for ch in c["frame"] if ch.isdigit())) - 1) * float(interval) for c in cams])
    fit = align(track, centers, times)
    if fit is None or fit["relative"] > MAX_RELATIVE_ERROR:
        return None, ("the video's camera track does not match the flight record"
                      + (f" (best fit error {fit['relative']:.0%} of the track)" if fit else ""))
    pitch = median_pitch(track, fit["start_s"], fit["start_s"] + float(times[-1]))
    keep = mask_keep_bottom() if pitch is not None and pitch > OBLIQUE_PITCH_DEG else None
    info = {"source": "flight-record", **fit, "gimbal_pitch_deg": pitch, "mask_keep_bottom": keep,
            "gps_accuracy_m": gps_accuracy_m()}
    logger.info("orthomosaic priors for video %s: %s", video_pk, json.dumps(info))
    return {**info, "position_at": position_at(track, fit["start_s"])}, None
