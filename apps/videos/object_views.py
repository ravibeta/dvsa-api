"""Object store endpoints: query tracked objects, count them, map them, and draw zones.

- ``GET /videos/objects/``: tracks matching filters (see :mod:`apps.videos.object_query`).
- ``GET /videos/objects/stats/``: the same filters, grouped (``group_by=class|color|state|video|minute``).
- ``GET /videos/objects/heatmap/``: activity / dwell / paths heatmap of one video's matching tracks.
- ``/videos/zones/`` and ``/videos/zones/<id>/``: saved polygons and lines for the filters.

Every request names its scope: ``account_id`` (the caller's own account, optionally one
``video_id``) or ``upload_id`` (one of the caller's own uploads, tracked by the generic tracker).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

from rest_framework import permissions, serializers, status
from rest_framework.exceptions import APIException
from rest_framework.response import Response
from rest_framework.views import APIView

from core.permissions import IsAccountOwner

from . import object_query as oq
from .models import ObjectTrack, Video, VideoEntity, Zone

logger = logging.getLogger("apps.videos")

DEFAULT_LIMIT, MAX_LIMIT = 50, 500
NOTE = ("Objects are model estimates, not validated against ground truth: one object can have several "
        "tracks when it is lost and found again. Speeds and sizes are in body lengths (no metric scale), "
        "colours are coarse.")


def _error(message: str, code=status.HTTP_400_BAD_REQUEST) -> Response:
    return Response({"error": message}, status=code)


def _scope(request) -> Tuple[Any, Optional[Dict[str, Any]], Optional[Response]]:
    """``(queryset, scope, error)`` for the request's account/video or upload."""
    params = request.query_params
    account_id, video_id, upload_id = params.get("account_id"), params.get("video_id"), params.get("upload_id")
    user = request.user
    if upload_id not in (None, ""):
        if not str(upload_id).isdigit():
            return None, None, _error("upload_id must be a number")
        upload = Video.objects.filter(pk=upload_id, user=user).first()
        if upload is None:
            return None, None, _error("upload not found", status.HTTP_404_NOT_FOUND)
        return ObjectTrack.objects.filter(upload=upload), {"upload": upload}, None
    if account_id in (None, ""):
        return None, None, _error("account_id or upload_id is required")
    qs = ObjectTrack.objects.filter(account_id=str(user.pk), video__isnull=False)
    scope: Dict[str, Any] = {"account_id": str(user.pk)}
    if video_id not in (None, ""):
        if not str(video_id).isdigit():
            return None, None, _error("video_id must be a number")
        entity = VideoEntity.objects.filter(pk=video_id, account_id=str(user.pk)).first()
        if entity is None:
            return None, None, _error("video not found", status.HTTP_404_NOT_FOUND)
        qs = qs.filter(video=entity)
        scope["video"] = entity
    return qs, scope, None


def _zone_lookup(user):
    return lambda pk: Zone.objects.filter(pk=pk, user=user).first()


def _query(request):
    qs, scope, error = _scope(request)
    if error is not None:
        return None, None, None, error
    try:
        q = oq.parse(request.query_params, _zone_lookup(request.user))
        tracks, notes = oq.run(qs, q)
    except oq.QueryError as exc:
        return None, None, None, _error(str(exc))
    notes = {**notes, **{k: (v.pk if hasattr(v, "pk") else v) for k, v in scope.items()}}
    if scope.get("video") is not None:
        from . import ledger  # noqa: PLC0415

        notes.update(ledger.freshness(scope["account_id"], scope["video"].pk, "tracks"))
    return tracks, q, notes, None


class ObjectStoreOff(APIException):
    """Raised by :class:`_StoreOn`; answered by its ``handle_exception``."""
    status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    default_code = "object_store_off"


class _StoreOn:
    """503 for every request (after authentication) while ``DVSA_OBJECTS_STORE`` is off."""

    def initial(self, request, *args, **kwargs):
        super().initial(request, *args, **kwargs)
        from . import object_store  # noqa: PLC0415

        if not object_store.enabled():
            raise ObjectStoreOff()

    def handle_exception(self, exc):
        # Answered here, not by the project's exception handler, so the body has the same
        # ``unavailable`` / ``reason`` shape as the other 503s (/vehicles, /vggt-slam).
        if isinstance(exc, ObjectStoreOff):
            return Response({"state": "failed", "unavailable": True,
                             "reason": "the object store is turned off on this server (DVSA_OBJECTS_STORE)"},
                            status=status.HTTP_503_SERVICE_UNAVAILABLE)
        return super().handle_exception(exc)


class _Thumbs:
    """Thumbnail URLs: read-SAS for blobs, the storage URL for uploads. Missing config => None."""

    def __init__(self):
        self._config = None
        self._tried = False

    def url(self, track: ObjectTrack) -> Optional[str]:
        if not track.thumbnail_blob:
            return None
        try:
            if track.upload_id:
                from django.core.files.storage import default_storage  # noqa: PLC0415

                return default_storage.url(track.thumbnail_blob)
            if not self._tried:
                self._tried = True
                from core.azure.config import AzureEnvironmentConfig  # noqa: PLC0415

                self._config = AzureEnvironmentConfig.from_settings()
            if self._config is None:
                return None
            from core.azure import blob as azure_blob  # noqa: PLC0415

            return azure_blob.read_sas_for_blob(self._config, track.thumbnail_blob, ttl_hours=2)
        except Exception as exc:  # noqa: BLE001
            logger.info("objects: thumbnail URL unavailable: %s", type(exc).__name__)
            return None


def track_json(track: ObjectTrack, thumbs: _Thumbs, points: bool = False) -> Dict[str, Any]:
    q = track.quality or {}
    out = {
        "id": track.pk, "source": track.source, "track_no": track.track_no,
        "video_id": track.video_id, "upload_id": track.upload_id, "class": track.object_class,
        "first_t": track.first_t, "last_t": track.last_t, "duration_s": track.duration_s,
        "recorded_at": track.recorded_at.isoformat() if track.recorded_at else None,
        "state": track.dominant_state, "moving_s": track.moving_s, "stationary_s": track.stationary_s,
        "longest_stop_s": track.longest_stop_s, "stops": track.stops, "heading_deg": track.heading_deg,
        "path_length_bl": track.path_length_bl, "net_displacement_bl": track.net_displacement_bl,
        "size_bl_px": track.size_bl_px, "size_m": track.size_m,
        "mean_speed_bl_s": track.mean_speed_bl_s, "max_speed_bl_s": track.max_speed_bl_s,
        "mean_speed_m_s": track.mean_speed_m_s, "max_speed_m_s": track.max_speed_m_s,
        "color": track.color_name or None, "colors": track.colors,
        "ref_bbox": [track.ref_min_x, track.ref_min_y, track.ref_max_x, track.ref_max_y]
        if track.ref_min_x is not None else None,
        "map_bbox": [track.map_min_x, track.map_min_y, track.map_max_x, track.map_max_y]
        if track.map_min_x is not None else None,
        "map_registered": bool(q.get("map_registered")),
        "ground_compensated": q.get("ground_compensated", True),
        "quality": {k: v for k, v in q.items() if k != "H_ref_to_map"},
        "thumbnailUrl": thumbs.url(track),
    }
    if points:
        out["points"] = [{"t": p.t, "box": [p.x1, p.y1, p.x2, p.y2] if p.x1 is not None else None,
                          "ref": [p.ref_x, p.ref_y],
                          "map": [p.map_x, p.map_y] if p.map_x is not None else None,
                          "state": p.state, "speed_bl_s": p.speed_bl_s} for p in track.points.all()]
    return out


def _int(params, name, default, lo, hi):
    raw = params.get(name)
    if raw in (None, ""):
        return default
    if not str(raw).isdigit():
        raise oq.QueryError(f"{name} must be a whole number")
    return max(lo, min(hi, int(raw)))


class ObjectListAPIView(_StoreOn, APIView):
    """``GET`` tracked objects matching the filters, paginated (``limit``, ``offset``)."""

    permission_classes = [permissions.IsAuthenticated, IsAccountOwner]

    def get(self, request, format=None):
        tracks, q, notes, error = _query(request)
        if error is not None:
            return error
        try:
            limit = _int(request.query_params, "limit", DEFAULT_LIMIT, 1, MAX_LIMIT)
            offset = _int(request.query_params, "offset", 0, 0, 10 ** 9)
        except oq.QueryError as exc:
            return _error(str(exc))
        include = {v.strip() for v in str(request.query_params.get("include") or "").split(",")}
        if isinstance(tracks, list):
            total, page = len(tracks), tracks[offset:offset + limit]
        else:
            total = tracks.count()
            page = list((tracks.prefetch_related("points") if "points" in include else tracks)[offset:offset + limit])
        thumbs = _Thumbs()
        return Response({"count": total, "limit": limit, "offset": offset, **notes, "note": NOTE,
                         "results": [track_json(t, thumbs, "points" in include) for t in page]})


class ObjectStatsAPIView(_StoreOn, APIView):
    """``GET`` counts of matching objects grouped by ``group_by`` (default ``class``)."""

    permission_classes = [permissions.IsAuthenticated, IsAccountOwner]

    def get(self, request, format=None):
        tracks, q, notes, error = _query(request)
        if error is not None:
            return error
        try:
            result = oq.stats(tracks, str(request.query_params.get("group_by") or "class").lower(), q)
        except oq.QueryError as exc:
            return _error(str(exc))
        return Response({**notes, **result, "note": NOTE})


class ObjectHeatmapAPIView(_StoreOn, APIView):
    """``GET`` a heatmap (``kind=activity|dwell|paths``, ``cell`` px) of one video or upload.

    The PNG (transparent where empty, sized to the orthomosaic in ``map`` space) is stored at
    ``{account}/images/{video}/objects/heatmap_{kind}.png`` (uploads: Django storage) and returned as
    ``pngUrl``; ``hotspots`` lists the hottest cells. ``include=grid`` adds the raw grid.
    """

    permission_classes = [permissions.IsAuthenticated, IsAccountOwner]

    def get(self, request, format=None):
        params = request.query_params
        if params.get("upload_id") in (None, "") and params.get("video_id") in (None, ""):
            return _error("video_id or upload_id is required for a heatmap")
        kind = str(params.get("kind") or "activity").lower()
        if kind not in ("activity", "dwell", "paths"):
            return _error("kind must be activity, dwell or paths")
        try:
            cell = float(params.get("cell") or 16)
        except ValueError:
            return _error("cell must be a number")
        if not 2 <= cell <= 256:
            return _error("cell must be between 2 and 256")
        tracks, q, notes, error = _query(request)
        if error is not None:
            return error
        if not isinstance(tracks, list):
            tracks = list(tracks.prefetch_related("points")[:oq.max_scan()])
        result = oq.heatmap(tracks, kind, q.space, cell)
        body: Dict[str, Any] = {**notes, "kind": kind, "tracks": result.get("tracks", 0)}
        if not result.get("tracks"):
            return Response({**body, "pngUrl": None, "hotspots": [],
                             "reason": "no matching tracks have positions in this space"})
        from core.objects import heatmap as heat  # noqa: PLC0415

        png = heat.to_png(result["grid"], result["out_size"])
        body.update({"extent": result["extent"], "cell": cell, "hotspots": result["hotspots"],
                     "pngUrl": self._store(notes, kind, png)})
        if "grid" in str(params.get("include") or ""):
            body["grid"] = [[round(float(v), 3) for v in row] for row in result["grid"]]
        return Response(body)

    @staticmethod
    def _store(notes, kind: str, png: bytes) -> Optional[str]:
        try:
            if notes.get("upload"):
                from django.core.files.base import ContentFile  # noqa: PLC0415
                from django.core.files.storage import default_storage  # noqa: PLC0415

                name = f"uploads/{notes['upload']}/objects/heatmap_{kind}.png"
                if default_storage.exists(name):
                    default_storage.delete(name)
                return default_storage.url(default_storage.save(name, ContentFile(png)))
            from core.azure import blob as azure_blob  # noqa: PLC0415
            from core.azure.config import AzureEnvironmentConfig  # noqa: PLC0415

            from . import ledger  # noqa: PLC0415

            name = f"{notes['account_id']}/images/{notes['video']}/objects/heatmap_{kind}.png"
            url = azure_blob.put_blob_and_sas(AzureEnvironmentConfig.from_settings(), name, png,
                                              content_type="image/png", ttl_hours=24)
            ledger.record(notes["account_id"], notes["video"], "heatmap", name, producer="objects-heatmap",
                          variant=kind, size_bytes=len(png), depends_on=("tracks",))
            return url
        except Exception as exc:  # noqa: BLE001 - the hotspots still answer the question
            logger.warning("objects: heatmap PNG not stored: %s", type(exc).__name__)
            return None


# -- zones ----------------------------------------------------------------------------------------
class ZoneSerializer(serializers.ModelSerializer):
    video_id = serializers.IntegerField(required=False, allow_null=True)
    upload_id = serializers.IntegerField(required=False, allow_null=True)

    class Meta:
        model = Zone
        fields = ["id", "name", "kind", "space", "coords", "video_id", "upload_id", "created", "modified"]
        read_only_fields = ["id", "created", "modified"]

    def validate_coords(self, value):
        try:
            pts = [[float(a), float(b)] for a, b in value]
        except (TypeError, ValueError):
            raise serializers.ValidationError("coords must be a list of [x, y] points")
        if len(pts) > 500:
            raise serializers.ValidationError("coords has more than 500 points")
        return pts

    def validate(self, attrs):
        kind = attrs.get("kind", getattr(self.instance, "kind", None))
        coords = attrs.get("coords", getattr(self.instance, "coords", None)) or []
        need = 3 if kind == Zone.KIND_POLYGON else 2
        if len(coords) < need:
            raise serializers.ValidationError({"coords": f"a {kind} needs at least {need} points"})
        if kind == Zone.KIND_POLYGON:
            from core.objects.scene import polygon  # noqa: PLC0415

            if not polygon(coords).is_valid:
                raise serializers.ValidationError({"coords": "the polygon crosses itself"})
        user = self.context["request"].user
        vid = attrs.pop("video_id", None)
        upl = attrs.pop("upload_id", None)
        if vid is not None:
            video = VideoEntity.objects.filter(pk=vid, account_id=str(user.pk)).first()
            if video is None:
                raise serializers.ValidationError({"video_id": "video not found"})
            attrs["video"] = video
        if upl is not None:
            upload = Video.objects.filter(pk=upl, user=user).first()
            if upload is None:
                raise serializers.ValidationError({"upload_id": "upload not found"})
            attrs["upload"] = upload
        return attrs


def _snapshot_zones(*videos) -> None:
    """Rewrite the zones snapshot of each video touched, and its catalog row. Never raises."""
    from . import ledger, snapshots  # noqa: PLC0415

    for video in {v for v in videos if v is not None}:
        try:
            name, state = snapshots.snapshot_zones(video.account_id, video.pk), "ready"
        except Exception as exc:  # noqa: BLE001 - the zone is saved; the catalog marks the copy missing
            logger.warning("zones: snapshot for video %s failed: %s", video.pk, type(exc).__name__)
            name, state = None, "failed"
        ledger.record(video.account_id, video.pk, "zones", "videos_zone", store="db", producer="zones",
                      items=Zone.objects.filter(video=video).count(), params={"snapshot": name}, state=state)


class ZoneListCreateAPIView(_StoreOn, APIView):
    """``GET`` the caller's zones (``?video_id=`` / ``?upload_id=``); ``POST`` a new one."""

    permission_classes = [permissions.IsAuthenticated]

    def get(self, request, format=None):
        qs = Zone.objects.filter(user=request.user)
        for name, col in (("video_id", "video_id"), ("upload_id", "upload_id")):
            raw = request.query_params.get(name)
            if raw not in (None, ""):
                if not str(raw).isdigit():
                    return _error(f"{name} must be a number")
                qs = qs.filter(**{col: int(raw)})
        return Response(ZoneSerializer(qs, many=True, context={"request": request}).data)

    def post(self, request, format=None):
        ser = ZoneSerializer(data=request.data, context={"request": request})
        if not ser.is_valid():
            return Response(ser.errors, status=status.HTTP_400_BAD_REQUEST)
        zone = ser.save(user=request.user)
        _snapshot_zones(zone.video)
        return Response(ZoneSerializer(zone, context={"request": request}).data, status=status.HTTP_201_CREATED)


class ZoneDetailAPIView(_StoreOn, APIView):
    """``GET`` / ``PATCH`` / ``DELETE`` one of the caller's zones."""

    permission_classes = [permissions.IsAuthenticated]

    def _zone(self, request, pk):
        return Zone.objects.filter(pk=pk, user=request.user).first()

    def get(self, request, pk, format=None):
        zone = self._zone(request, pk)
        if zone is None:
            return _error("zone not found", status.HTTP_404_NOT_FOUND)
        return Response(ZoneSerializer(zone, context={"request": request}).data)

    def patch(self, request, pk, format=None):
        zone = self._zone(request, pk)
        if zone is None:
            return _error("zone not found", status.HTTP_404_NOT_FOUND)
        ser = ZoneSerializer(zone, data=request.data, partial=True, context={"request": request})
        if not ser.is_valid():
            return Response(ser.errors, status=status.HTTP_400_BAD_REQUEST)
        before = zone.video
        zone = ser.save()
        _snapshot_zones(before, zone.video)
        return Response(ZoneSerializer(zone, context={"request": request}).data)

    def delete(self, request, pk, format=None):
        zone = self._zone(request, pk)
        if zone is None:
            return _error("zone not found", status.HTTP_404_NOT_FOUND)
        video = zone.video
        zone.delete()
        _snapshot_zones(video)
        return Response(status=status.HTTP_204_NO_CONTENT)


# ----- catalog (docs/object_store_plan.md §3.1, step 4) ------------------------------------------

CATALOG_LINK_HOURS = 24
_DB_KINDS = ("tracks", "zones")  # rows in the object store, left out while it is off


def _is_file(row) -> bool:
    """A single blob (a link can be made), not a folder such as ``vggt/`` or the ``frame`` prefix."""
    import re  # noqa: PLC0415

    return row.store == "blob" and bool(re.search(r"\.[A-Za-z0-9]{2,5}$", row.location or ""))


class VideoCatalogAPIView(APIView):
    """``GET /videos/<id>/catalog/``: every artifact one of the caller's videos has.

    One entry per artifact: kind, variant, state (ready / stale / failed), when it was built, why
    it is stale, where it is stored, and a read link for a single stored file. ``<id>`` is the
    account video's id (the ``video_id`` of the other endpoints). Another account's video is not
    found. With the object store off, its tracks and zones are left out.
    """

    permission_classes = [permissions.IsAuthenticated, IsAccountOwner]

    def get(self, request, pk):
        from . import ledger, object_store  # noqa: PLC0415

        entity = VideoEntity.objects.filter(pk=pk, account_id=str(request.user.pk)).first()
        if entity is None:
            return _error("video not found", status.HTTP_404_NOT_FOUND)
        store_on = object_store.enabled()
        rows = sorted(ledger.artifacts(entity.account_id, entity.pk), key=lambda r: (r.kind, r.variant))
        links = _Links()
        items = []
        for row in rows:
            if row.kind in ("snapshot",) or (not store_on and row.kind in _DB_KINDS):
                continue
            item = {"kind": row.kind, "variant": row.variant,
                    "name": ledger.NAMES.get(row.kind, row.kind.replace("_", " ")), "state": row.state,
                    "store": row.store, "location": row.location, "items": row.items, "sizeBytes": row.size_bytes,
                    "builtAt": row.built_at.isoformat() if row.built_at else None, "producer": row.producer,
                    "dependsOn": sorted(ledger._inputs(row)), "stale": False}  # what staleness follows
            item.update(ledger.freshness(entity.account_id, entity.pk, row.kind, row.variant))
            if _is_file(row):
                item["url"] = links.url(row.location)
            items.append(item)
        return Response({"account_id": str(entity.account_id), "video_id": entity.pk, "objectStore": store_on,
                         "count": len(items), "stale": sum(1 for i in items if i["stale"]), "artifacts": items})


class _Links:
    """Read links for catalog files; None when storage isn't configured."""

    def __init__(self):
        self._config, self._tried = None, False

    def url(self, blob_name: str) -> Optional[str]:
        try:
            if not self._tried:
                self._tried = True
                from core.azure.config import AzureEnvironmentConfig  # noqa: PLC0415

                self._config = AzureEnvironmentConfig.from_settings()
            if self._config is None:
                return None
            from core.azure import blob as azure_blob  # noqa: PLC0415

            return azure_blob.read_sas_for_blob(self._config, blob_name, ttl_hours=CATALOG_LINK_HOURS)
        except Exception as exc:  # noqa: BLE001
            logger.info("catalog: link unavailable: %s", type(exc).__name__)
            return None
