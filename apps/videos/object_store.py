"""Write tracked objects into the object store (:class:`ObjectTrack`, :class:`TrackPoint`).

Two writers:

- :func:`save_vehicle_run`: after ``PUT /videos/vehicles/`` processes a whole video, from the
  pipeline's tracks and the :class:`core.objects.collect.ObjectCollector` that watched it. Points
  are placed on the stored orthomosaic when a keyframe registers to it. Thumbnails go to
  ``{account}/images/{video}/vehicles/thumbs/track_NNN.jpg`` in blob storage.
- :func:`save_sort_run`: after an ``Analysis`` ran the generic ``trajectory_reconstruction``
  (SORT) routine on an upload. No camera-motion compensation there, so positions are frame pixels
  and the tracks say ``ground_compensated = false``. Thumbnails go to Django's default storage.

A re-run replaces that video's (or upload's) rows for that source. Both writers return a short
summary and never raise: the store is an addition, and a failure here must not fail the run that
produced the tracks.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import subprocess
from typing import Any, Callable, Dict, List, Optional

import numpy as np
from django.conf import settings
from django.db import transaction

logger = logging.getLogger("apps.videos")

THUMB_BLOB = "{account}/images/{video}/vehicles/thumbs/track_{no:03d}.jpg"
UPLOAD_THUMB = "uploads/{upload}/objects/thumbs/track_{no:03d}.jpg"
ODM_ORTHO = "{account}/images/{video}/orthomosaic.jpg"
VGGT_ORTHO = "{account}/images/{video}/vggt/output/orthomosaic_approx.png"


def _setting(name: str, default):
    value = getattr(settings, name, default)
    return default if value in (None, "") else value


def enabled() -> bool:
    return str(_setting("DVSA_OBJECTS_STORE", "true")).strip().lower() in ("1", "true", "yes", "on")


def georef_enabled() -> bool:
    return str(_setting("DVSA_OBJECTS_GEOREF", "true")).strip().lower() in ("1", "true", "yes", "on")


# -- building records -----------------------------------------------------------------------------
def vehicle_points(track, state_log: List[tuple], t_first: float) -> List[Dict[str, Any]]:
    """The track's sightings as store points (``t`` relative to the first processed frame)."""
    by_t = {float(t): (s, v) for t, s, v in state_log}
    pts = []
    for o in track.obs:
        state, speed = by_t.get(float(o.t), ("UNKNOWN", None))
        br = np.asarray(o.box_ref, dtype=float)
        bi = np.asarray(o.box_img, dtype=float)
        pts.append({"t": round(float(o.t) - t_first, 4),
                    "box": [round(float(v), 1) for v in bi],
                    "ref_x": round(float((br[0] + br[2]) / 2), 2), "ref_y": round(float((br[1] + br[3]) / 2), 2),
                    "map_x": None, "map_y": None,
                    "state": state, "speed_bl_s": None if speed is None else round(float(speed), 4)})
    return pts


def vehicle_records(report: Dict[str, Any], collector) -> List[Dict[str, Any]]:
    """One record per reported track: the report's figures plus points and the clearest crop."""
    from core.objects import derive  # noqa: PLC0415

    by_id = {r.get("id"): r for r in report.get("tracks") or []}
    out = []
    for tr in collector.tracks:
        rec = by_id.get(tr.id)
        if tr.id is None or rec is None:
            continue
        pts = vehicle_points(tr, collector.state_log.get(tr.uid, []), collector.t_first)
        if not pts:
            continue
        durs = rec.get("durations_s") or {}
        unc = rec.get("uncertainty") or {}
        out.append({
            "track_no": int(tr.id), "object_class": rec.get("class") or tr.class_name,
            "first_t": float(rec.get("first_t", pts[0]["t"])), "last_t": float(rec.get("last_t", pts[-1]["t"])),
            "duration_s": float(rec.get("duration_s") or 0.0),
            "dominant_state": rec.get("dominant_state") or derive.dominant_state(pts),
            "moving_s": float(durs.get("moving", 0.0)), "stationary_s": float(durs.get("stationary", 0.0)),
            "unknown_s": float(durs.get("unknown", 0.0)),
            "body_len": rec.get("body_length_ref_px"),
            "points": pts, "crop": collector.crop_for(tr.uid),
            "quality": {"observed_fraction": rec.get("observed_fraction"),
                        "interruptions": unc.get("interruptions"), "mean_conf": unc.get("mean_conf"),
                        "refinds": unc.get("refinds"), "end_reason": unc.get("end_reason"),
                        "ground_compensated": True},
        })
    return out


def georeference(records: List[Dict[str, Any]], H_ref_to_map: Optional[np.ndarray]) -> None:
    from core.objects.georef import apply  # noqa: PLC0415

    for rec in records:
        if H_ref_to_map is None:
            continue
        pts = rec["points"]
        xy = apply(H_ref_to_map, np.array([[p["ref_x"], p["ref_y"]] for p in pts]))
        for p, (mx, my) in zip(pts, xy):
            p["map_x"], p["map_y"] = round(float(mx), 2), round(float(my), 2)


def _finish(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Derived figures (stops, heading, path, size, colour) for a record with its points."""
    from core.objects import derive  # noqa: PLC0415

    summary = derive.summarize(rec["points"], rec.get("body_len"))
    colors = derive.crop_colors(rec.get("crop")) if rec.get("crop") is not None else {"colors": [], "color_name": ""}
    return {**summary, **colors}


# -- writing --------------------------------------------------------------------------------------
def _track_fields(rec: Dict[str, Any], derived: Dict[str, Any]) -> Dict[str, Any]:
    ref, mp = derived.get("ref_bbox") or [None] * 4, derived.get("map_bbox") or [None] * 4
    path_bl = derived.get("path_length_bl")
    net_bl = derived.get("net_displacement_bl")
    return {
        "track_no": rec["track_no"], "object_class": rec["object_class"],
        "first_t": rec["first_t"], "last_t": rec["last_t"], "duration_s": rec["duration_s"],
        "dominant_state": rec["dominant_state"], "moving_s": rec["moving_s"],
        "stationary_s": rec["stationary_s"], "unknown_s": rec["unknown_s"],
        "longest_stop_s": derived["longest_stop_s"], "stops": derived["stops"],
        "heading_deg": derived.get("heading_deg"), "net_displacement_bl": net_bl, "path_length_bl": path_bl,
        "size_bl_px": derived.get("size_bl_px"),
        "mean_speed_bl_s": derived.get("mean_speed_bl_s"), "max_speed_bl_s": derived.get("max_speed_bl_s"),
        "colors": derived.get("colors") or [], "color_name": derived.get("color_name") or "",
        "ref_min_x": ref[0], "ref_min_y": ref[1], "ref_max_x": ref[2], "ref_max_y": ref[3],
        "map_min_x": mp[0], "map_min_y": mp[1], "map_max_x": mp[2], "map_max_y": mp[3],
        "quality": rec.get("quality") or {},
    }


def _encode_jpeg(crop) -> Optional[bytes]:
    import cv2  # noqa: PLC0415

    if crop is None:
        return None
    ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return buf.tobytes() if ok else None


def write_tracks(owner: Dict[str, Any], source: str, records: List[Dict[str, Any]],
                 recorded_at: Optional[dt.datetime], extra_quality: Dict[str, Any],
                 put_thumb: Callable[[int, bytes], Optional[str]]) -> Dict[str, int]:
    """Replace ``owner``'s ``source`` rows with ``records``; returns counts."""
    from .models import ObjectTrack, TrackPoint  # noqa: PLC0415

    rows = []
    for rec in records:
        derived = _finish(rec)
        fields = _track_fields(rec, derived)
        fields["quality"] = {**fields["quality"], **extra_quality}
        thumb = None
        data = _encode_jpeg(rec.get("crop"))
        if data:
            try:
                thumb = put_thumb(rec["track_no"], data)
            except Exception as exc:  # noqa: BLE001 - a missing thumbnail is not worth failing over
                logger.info("object store: thumbnail %s not saved: %s", rec["track_no"], type(exc).__name__)
        rows.append((fields, thumb or "", rec["points"]))

    n_points = 0
    with transaction.atomic():
        ObjectTrack.objects.filter(source=source, **owner).delete()
        for fields, thumb, pts in rows:
            track = ObjectTrack.objects.create(source=source, recorded_at=recorded_at, thumbnail_blob=thumb,
                                               **owner, **fields)
            objs = []
            for p in pts:
                box = p.get("box") or [None] * 4
                objs.append(TrackPoint(track=track, t=p["t"], x1=box[0], y1=box[1], x2=box[2], y2=box[3],
                                       ref_x=p["ref_x"], ref_y=p["ref_y"], map_x=p.get("map_x"),
                                       map_y=p.get("map_y"), state=p.get("state") or "UNKNOWN",
                                       speed_bl_s=p.get("speed_bl_s")))
            TrackPoint.objects.bulk_create(objs, batch_size=2000)
            n_points += len(objs)
    return {"tracks": len(rows), "points": n_points}


# -- vehicle runs ---------------------------------------------------------------------------------
def recorded_time(video_path: str) -> Optional[dt.datetime]:
    """The video's ``creation_time`` tag (drones write the recording start), or None."""
    from core.vehicles.ffmpeg import find_ffprobe  # noqa: PLC0415

    probe = find_ffprobe()
    if not probe or not video_path:
        return None
    try:
        out = subprocess.run([probe, "-v", "error", "-show_entries", "format_tags=creation_time",
                              "-of", "json", video_path], capture_output=True, text=True, timeout=30)
        tag = (json.loads(out.stdout or "{}").get("format") or {}).get("tags", {}).get("creation_time")
        if not tag:
            return None
        value = dt.datetime.fromisoformat(tag.replace("Z", "+00:00"))
        if value.year < 2000:  # cameras with an unset clock write 1904/1970
            return None
        return value if value.tzinfo else value.replace(tzinfo=dt.timezone.utc)
    except Exception as exc:  # noqa: BLE001
        logger.info("object store: no creation time: %s", type(exc).__name__)
        return None


def load_map_image(config, account_id, video_pk):
    """The stored orthomosaic as a BGR image and its source (``odm`` / ``vggt``), or ``(None, None)``."""
    import cv2  # noqa: PLC0415

    from core.azure import blob as azure_blob  # noqa: PLC0415

    for source, pattern in (("odm", ODM_ORTHO), ("vggt", VGGT_ORTHO)):
        name = pattern.format(account=account_id, video=video_pk)
        try:
            client = azure_blob.service_client(config).get_blob_client(container=config.input_container, blob=name)
            if not client.exists():
                continue
            data = client.download_blob().readall()
            img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                return img, source
        except Exception as exc:  # noqa: BLE001 - storage down => no map, not a failure
            logger.info("object store: map %s not read: %s", source, type(exc).__name__)
    return None, None


def save_vehicle_run(account_id, video_pk, report: Dict[str, Any], collector, config,
                     recorded_at: Optional[dt.datetime] = None) -> Dict[str, Any]:
    """Store the tracks of one vehicle pipeline run. Never raises."""
    try:
        from .models import VideoEntity  # noqa: PLC0415

        entity = VideoEntity.objects.filter(pk=video_pk, account_id=str(account_id)).first()
        if entity is None:
            return {"saved": False, "reason": "video not found"}
        records = vehicle_records(report, collector)
        geo, map_source = None, None
        if records and georef_enabled():
            map_img, map_source = load_map_image(config, account_id, video_pk)
            if map_img is not None:
                from core.objects.georef import register  # noqa: PLC0415

                geo = register(collector.keyframes, map_img)
        georeference(records, None if geo is None else geo["H_ref_to_map"])
        extra = {"map_registered": geo is not None}
        if geo is not None:
            extra.update({"map_source": map_source, "map_size": geo["map_size"], "map_inliers": geo["inliers"],
                          "H_ref_to_map": [[round(float(v), 8) for v in row] for row in geo["H_ref_to_map"]]})
        recorded_at = recorded_at or entity.created

        def put_thumb(no: int, data: bytes) -> str:
            from core.azure import blob as azure_blob  # noqa: PLC0415

            name = THUMB_BLOB.format(account=account_id, video=video_pk, no=no)
            azure_blob.put_blob_and_sas(config, name, data, content_type="image/jpeg")
            return name

        counts = write_tracks({"video": entity, "account_id": str(account_id)}, "vehicles", records,
                              recorded_at, extra, put_thumb)
        from . import ledger, snapshots  # noqa: PLC0415

        try:
            snapshot, state = snapshots.snapshot_tracks(account_id, video_pk, config), "ready"
        except Exception as exc:  # noqa: BLE001 - the tracks are stored; the catalog marks the copy missing
            logger.warning("object store: tracks snapshot for %s/%s failed: %s", account_id, video_pk,
                           type(exc).__name__)
            snapshot, state = None, "failed"
        depends = ("orthomosaic", "reconstruction") if geo is not None else ()
        ledger.record(account_id, video_pk, "tracks", "videos_objecttrack", store="db", producer="vehicles",
                      items=counts.get("tracks"), params={"points": counts.get("points"), "snapshot": snapshot,
                                                          "map_source": map_source if geo else None},
                      depends_on=depends, state=state)
        ledger.record(account_id, video_pk, "thumbnails", THUMB_BLOB.format(
            account=account_id, video=video_pk, no=0).rsplit("/", 1)[0] + "/", producer="vehicles",
            items=counts.get("tracks"))
        return {"saved": True, **counts, "mapRegistered": geo is not None, "mapSource": map_source if geo else None}
    except Exception as exc:  # noqa: BLE001
        logger.warning("object store: vehicle run for %s/%s not saved: %s", account_id, video_pk, exc,
                       exc_info=True)
        return {"saved": False, "reason": str(exc)[:300]}


# -- generic SORT runs (uploads) ------------------------------------------------------------------
def sort_records(result: Dict[str, Any], fps: Optional[float], frame_step: int) -> List[Dict[str, Any]]:
    """Records from a ``trajectory_reconstruction`` result (frame-pixel positions)."""
    from core.objects import derive  # noqa: PLC0415

    out = []
    for tr in result.get("trajectories") or []:
        pts = []
        for p in tr.get("points") or []:
            t = p.get("t")
            if t is None:
                t = (p.get("frame", 0) * frame_step / fps) if fps else float(p.get("frame", 0))
            x, y, w, h = (float(v) for v in p.get("bbox", (0, 0, 0, 0)))
            cx, cy = p.get("centroid") or (x + w / 2, y + h / 2)
            pts.append({"t": round(float(t), 4), "frame": int(p.get("frame", 0)), "score": p.get("score"),
                        "box": [x, y, x + w, y + h], "ref_x": float(cx), "ref_y": float(cy),
                        "map_x": None, "map_y": None})
        if not pts:
            continue
        pts.sort(key=lambda p: p["t"])
        bl = derive.body_length(pts)
        derive.speeds_from_positions(pts, bl)
        durs = derive.state_durations(pts)
        out.append({
            "track_no": int(tr.get("track_id", len(out) + 1)), "object_class": tr.get("label") or "object",
            "first_t": pts[0]["t"], "last_t": pts[-1]["t"], "duration_s": round(pts[-1]["t"] - pts[0]["t"], 3),
            "dominant_state": derive.dominant_state(pts),
            "moving_s": round(durs["MOVING"], 3), "stationary_s": round(durs["STATIONARY"], 3),
            "unknown_s": round(durs["UNKNOWN"], 3), "body_len": bl, "points": pts, "crop": None,
            "quality": {"ground_compensated": False, "map_registered": False, "time_from_fps": bool(fps),
                        "mean_conf": round(float(np.mean([p["score"] for p in pts if p.get("score") is not None]
                                                         or [0.0])), 3)},
        })
    return out


def _sort_crops(records: List[Dict[str, Any]], video_path: str, frame_step: int, max_frames: int) -> None:
    """Fill each record's ``crop`` from its clearest box, in one pass over the sampled frames."""
    from apps.analytics.routines import iter_frames  # noqa: PLC0415
    from core.objects.collect import crop_box  # noqa: PLC0415

    want: Dict[int, List[tuple]] = {}
    for rec in records:
        best = max(rec["points"], key=lambda p: (p["box"][2] - p["box"][0]) * (p["box"][3] - p["box"][1])
                   * float(p.get("score") or 1.0))
        want.setdefault(best["frame"], []).append((rec, best["box"]))
    if not want:
        return
    last = max(want)
    for ordinal, (_, frame) in enumerate(iter_frames(video_path, step=frame_step, max_frames=max_frames)):
        for rec, box in want.get(ordinal, []):
            rec["crop"] = crop_box(frame, box)
        if ordinal >= last:
            break


def save_sort_run(upload, result: Dict[str, Any], video_path: Optional[str] = None, fps: Optional[float] = None,
                  frame_step: int = 30, max_frames: int = 300) -> Dict[str, Any]:
    """Store a SORT ``trajectory_reconstruction`` result for an upload. Never raises."""
    try:
        from django.core.files.base import ContentFile  # noqa: PLC0415
        from django.core.files.storage import default_storage  # noqa: PLC0415

        records = sort_records(result, fps, frame_step)
        if records and video_path:
            try:
                _sort_crops(records, video_path, frame_step, max_frames)
            except Exception as exc:  # noqa: BLE001 - colours and thumbnails are optional
                logger.info("object store: SORT crops skipped: %s", type(exc).__name__)

        def put_thumb(no: int, data: bytes) -> str:
            name = UPLOAD_THUMB.format(upload=upload.pk, no=no)
            if default_storage.exists(name):
                default_storage.delete(name)
            return default_storage.save(name, ContentFile(data))

        counts = write_tracks({"upload": upload, "account_id": ""}, "sort", records,
                              getattr(upload, "created_at", None), {"map_registered": False}, put_thumb)
        return {"saved": True, **counts}
    except Exception as exc:  # noqa: BLE001
        logger.warning("object store: SORT run for upload %s not saved: %s", getattr(upload, "pk", None), exc,
                       exc_info=True)
        return {"saved": False, "reason": str(exc)[:300]}
