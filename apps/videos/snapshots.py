"""Blob snapshots of a video's database-only data: blob storage as the full record.

Step 2 of the artifact ledger (``docs/object_store_plan.md`` §3.1). Tracks, zones and frame
documents live in databases for querying; each also gets a JSON Lines snapshot under the video's
folder, so the tables and indexes are caches that ``manage.py ledger_restore`` can rebuild:

* ``objects/tracks.jsonl``: every ``ObjectTrack`` of the video, its points nested;
* ``objects/zones.jsonl``: the zones drawn on it;
* ``search/frame_docs_local.jsonl``: the pgvector keyframe documents, embeddings included;
* ``search/frame_docs_azure.jsonl``: the documents sent to the account's search index.

Every file starts with a header line (``snapshot``, ``version``, ``count``, ``written_at`` and, for
embeddings, ``model``), then one record per line. The purge deletes them with the rest of the
video's folder. Restores run only by command, never on their own.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
from typing import Any, Dict, List, Optional, Tuple

from django.core.serializers.json import DjangoJSONEncoder
from django.db import transaction

logger = logging.getLogger("apps.videos")

VERSION = 1
TRACKS = "objects/tracks.jsonl"
ZONES = "objects/zones.jsonl"
LOCAL_DOCS = "search/frame_docs_local.jsonl"
AZURE_DOCS = "search/frame_docs_azure.jsonl"
NAMES = (TRACKS, ZONES, LOCAL_DOCS, AZURE_DOCS)

_TRACK_SKIP = {"id", "video", "upload", "created"}
_POINT_SKIP = {"id", "track"}


class SnapshotMissing(LookupError):
    pass


def path(account_id, video_pk, name: str) -> str:
    from .ledger import blob_prefix  # noqa: PLC0415

    return blob_prefix(account_id, video_pk) + name


def _config(config=None):
    if config is not None:
        return config
    from core.azure.config import AzureEnvironmentConfig  # noqa: PLC0415

    return AzureEnvironmentConfig.from_settings()


def _container(config):
    from core.azure import blob as azure_blob  # noqa: PLC0415

    return azure_blob.service_client(config).get_container_client(config.input_container)


def _write(config, blob_name: str, kind: str, rows: List[Dict[str, Any]], **header) -> str:
    from azure.storage.blob import ContentSettings  # noqa: PLC0415

    head = {"snapshot": kind, "version": VERSION, "count": len(rows),
            "written_at": dt.datetime.now(dt.timezone.utc).isoformat(), **header}
    lines = [json.dumps(head, cls=DjangoJSONEncoder)] + [json.dumps(r, cls=DjangoJSONEncoder) for r in rows]
    _container(config).get_blob_client(blob_name).upload_blob(
        ("\n".join(lines) + "\n").encode("utf-8"), overwrite=True,
        content_settings=ContentSettings(content_type="application/x-ndjson"))
    return blob_name


def read(config, blob_name: str) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """``(header, rows)`` of a snapshot; :class:`SnapshotMissing` when there is none."""
    from azure.core.exceptions import ResourceNotFoundError  # noqa: PLC0415

    try:
        raw = _container(config).get_blob_client(blob_name).download_blob().readall()
    except ResourceNotFoundError as exc:
        raise SnapshotMissing(blob_name) from exc
    lines = [ln for ln in raw.decode("utf-8").splitlines() if ln.strip()]
    if not lines:
        raise SnapshotMissing(blob_name)
    head = json.loads(lines[0])
    if head.get("version") != VERSION:
        raise ValueError(f"{blob_name}: snapshot version {head.get('version')} is not {VERSION}")
    return head, [json.loads(ln) for ln in lines[1:]]


def exists(config, blob_name: str) -> bool:
    from azure.core.exceptions import ResourceNotFoundError  # noqa: PLC0415

    try:
        _container(config).get_blob_client(blob_name).get_blob_properties()
        return True
    except ResourceNotFoundError:
        return False


def _entity(account_id, video_pk):
    from .models import VideoEntity  # noqa: PLC0415

    entity = VideoEntity.objects.filter(pk=video_pk, account_id=str(account_id)).first()
    if entity is None:
        raise LookupError(f"video {account_id}/{video_pk} not found")
    return entity


# --------------------------------------------------------------------------- tracks


def track_rows(video_pk) -> List[Dict[str, Any]]:
    from .models import ObjectTrack, TrackPoint  # noqa: PLC0415

    tfields = [f for f in ObjectTrack._meta.concrete_fields if f.name not in _TRACK_SKIP]
    pfields = [f for f in TrackPoint._meta.concrete_fields if f.name not in _POINT_SKIP]
    out = []
    for track in ObjectTrack.objects.filter(video_id=video_pk).prefetch_related("points").order_by(
            "source", "track_no"):
        row = {f.attname: getattr(track, f.attname) for f in tfields}
        row["points"] = [{f.attname: getattr(p, f.attname) for f in pfields}
                         for p in sorted(track.points.all(), key=lambda p: p.t)]
        out.append(row)
    return out


def snapshot_tracks(account_id, video_pk, config=None) -> str:
    rows = track_rows(video_pk)
    return _write(_config(config), path(account_id, video_pk, TRACKS), "tracks", rows,
                  points=sum(len(r["points"]) for r in rows))


def restore_tracks(account_id, video_pk, config=None) -> Dict[str, Any]:
    from .models import ObjectTrack, TrackPoint  # noqa: PLC0415

    entity = _entity(account_id, video_pk)
    _head, rows = read(_config(config), path(account_id, video_pk, TRACKS))
    points = 0
    with transaction.atomic():
        ObjectTrack.objects.filter(video_id=entity.pk).delete()
        for row in rows:
            row = dict(row)
            pts = row.pop("points", [])
            track = ObjectTrack.objects.create(video=entity, **row)
            TrackPoint.objects.bulk_create([TrackPoint(track=track, **p) for p in pts])
            points += len(pts)
    return {"tracks": len(rows), "points": points}


# --------------------------------------------------------------------------- zones


def zone_rows(video_pk) -> List[Dict[str, Any]]:
    from .models import Zone  # noqa: PLC0415

    return [{"user_id": z.user_id, "name": z.name, "kind": z.kind, "space": z.space, "coords": z.coords}
            for z in Zone.objects.filter(video_id=video_pk).order_by("pk")]


def snapshot_zones(account_id, video_pk, config=None) -> str:
    return _write(_config(config), path(account_id, video_pk, ZONES), "zones", zone_rows(video_pk))


def restore_zones(account_id, video_pk, config=None) -> Dict[str, Any]:
    from django.contrib.auth import get_user_model  # noqa: PLC0415

    from .models import Zone  # noqa: PLC0415

    entity = _entity(account_id, video_pk)
    _head, rows = read(_config(config), path(account_id, video_pk, ZONES))
    users = set(get_user_model().objects.filter(pk__in={r["user_id"] for r in rows}).values_list("pk", flat=True))
    kept = [r for r in rows if r["user_id"] in users]
    with transaction.atomic():
        Zone.objects.filter(video_id=entity.pk).delete()
        Zone.objects.bulk_create([Zone(video=entity, **r) for r in kept])
    return {"zones": len(kept), "skipped_no_user": len(rows) - len(kept)}


# --------------------------------------------------------------------------- frame documents


def snapshot_local_docs(account_id, video_pk, docs: List[Dict[str, Any]], model: str, config=None) -> str:
    rows = [{"frame": d["frame"], "t": d.get("t"), "content": d["content"], "embedding": list(d["embedding"])}
            for d in docs]
    return _write(_config(config), path(account_id, video_pk, LOCAL_DOCS), "frame_docs_local", rows, model=model)


def restore_local_docs(account_id, video_pk, config=None) -> Dict[str, Any]:
    from core.local_rag import indexer, setting, store  # noqa: PLC0415

    _entity(account_id, video_pk)
    if not str(setting("DVSA_PGVECTOR_URL", "")):
        return {"skipped": "pgvector is not configured"}
    head, rows = read(_config(config), path(account_id, video_pk, LOCAL_DOCS))
    if head.get("model") != indexer.model_id():
        return {"skipped": f"built with {head.get('model')}, the server now uses {indexer.model_id()}"}
    store.delete_video(account_id, video_pk)
    return {"documents": store.upsert(account_id, video_pk, rows, head["model"])}


def snapshot_azure_docs(account_id, video_pk, docs: List[Dict[str, Any]], config=None) -> str:
    return _write(_config(config), path(account_id, video_pk, AZURE_DOCS), "frame_docs_azure", list(docs))


def restore_azure_docs(account_id, video_pk, config=None) -> Dict[str, Any]:
    from . import ledger  # noqa: PLC0415

    _entity(account_id, video_pk)
    client = ledger._search_client(account_id)
    if client is None:
        return {"skipped": "search is not configured"}
    _head, rows = read(_config(config), path(account_id, video_pk, AZURE_DOCS))
    for i in range(0, len(rows), 100):
        client.upload_documents(documents=rows[i:i + 100])
    return {"documents": len(rows)}


RESTORERS = {"tracks": restore_tracks, "zones": restore_zones, "frame_docs_local": restore_local_docs,
             "frame_docs_azure": restore_azure_docs}


def restore(account_id, video_pk, only: Optional[str] = None, config=None) -> Dict[str, Any]:
    """Rebuild a video's database copies from its snapshots. Missing snapshots are reported, not errors."""
    config = _config(config)
    out: Dict[str, Any] = {}
    for name, fn in RESTORERS.items():
        if only and not name.startswith(only):
            continue
        try:
            out[name] = fn(account_id, video_pk, config)
        except SnapshotMissing:
            out[name] = {"skipped": "no snapshot"}
    return out
