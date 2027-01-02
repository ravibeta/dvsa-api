"""The artifact ledger: one catalog of everything a video has, and the delete that removes it all.

See ``docs/object_store_plan.md`` §3.1.1.

* :func:`record` is called by every producer after it writes an artifact. It never raises.
* :func:`request_delete` is the only way a video goes away. It marks the video ``Deleting`` at once
  (the default manager then hides it everywhere), then :func:`purge` removes its blobs, frame
  documents, pgvector rows, object-store rows, local work folders and source file, and finally the
  row itself. Every step treats "already gone" as done, so a pass can repeat or restart safely;
  a failed pass is retried in the background, by calling delete again, or by
  ``manage.py ledger_purge --pending``.

Users delete a video id, never a file: nothing here deletes a source file except as part of its
video's delete, and only a blob under the account's own folder that no other live video uses.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import threading
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.parse import unquote, urlparse

from django.conf import settings
from django.db import close_old_connections, transaction

logger = logging.getLogger("apps.videos")

_purging: set = set()
_purging_guard = threading.Lock()

RETRY_DELAYS_S = (30, 120, 600, 1800)


class PurgeIncomplete(RuntimeError):
    """A purge step could not finish; the video stays ``Deleting`` and the pass is retried."""


# --------------------------------------------------------------------------- catalog


def record(account_id, video_pk, kind: str, location: str, *, store: str = "blob", producer: str = "",
           variant: str = "", params: Optional[Dict[str, Any]] = None, items: Optional[int] = None,
           size_bytes: Optional[int] = None, depends_on: Iterable[str] = (), state: str = "ready",
           built_at=None, rebuilt: bool = True):
    """Create or update the catalog row for one artifact. Never raises; returns the row or None.

    ``rebuilt`` (producers): the artifact was just made, so it is fresh and everything built from
    an earlier version of it is marked stale (:func:`mark_dependents`). The backfill passes
    ``rebuilt=False``: it only describes what is there, keeps a stale mark and marks nothing.
    """
    try:
        if not account_id or not video_pk or int(video_pk) <= 0:
            return None
        from django.utils import timezone  # noqa: PLC0415

        from .models import VideoArtifact  # noqa: PLC0415

        key = dict(account_id=str(account_id), video_pk=int(video_pk), kind=kind, variant=variant or "")
        defaults = {"store": store, "location": location, "producer": producer, "params": params or {},
                    "items": items, "size_bytes": size_bytes, "state": state}
        existing = VideoArtifact.objects.filter(**key).first()
        if rebuilt:
            defaults.update(built_at=built_at or timezone.now(), stale_because={})
        else:
            if built_at is not None and (existing is None or existing.built_at is None):
                defaults["built_at"] = built_at
            if existing is not None and existing.state == VideoArtifact.State.STALE and state == "ready":
                defaults["state"] = existing.state  # describing it again doesn't make it fresh
        row, _ = VideoArtifact.objects.update_or_create(**key, defaults=defaults)
        kinds = set(depends_on or ()) | set(inputs_of(kind, variant))
        # Always set, so a link the table no longer lists is dropped.
        row.depends_on.set(VideoArtifact.objects.filter(
            account_id=str(account_id), video_pk=int(video_pk), kind__in=kinds).exclude(pk=row.pk) if kinds else [])
        if rebuilt:
            mark_dependents(row)
        return row
    except Exception as exc:  # noqa: BLE001 - the catalog must never fail a producer
        logger.warning("ledger: %s for %s/%s not recorded: %s", kind, account_id, video_pk, exc)
        return None


# --------------------------------------------------------------------------- staleness

# What each artifact is built from, by kind (``kind:variant`` when the variants differ). One table,
# so producers and the backfill agree, and a dependent recorded before its input existed (tracks
# made before the reconstruction) is still marked when that input appears.
# (The reconstruction is built from its own keyframes, under vggt/; the corner frames are a side
# stage nothing reads.)
INPUTS: Dict[str, Tuple[str, ...]] = {
    "orthomosaic": ("flight_log",),
    "tracks": ("orthomosaic", "reconstruction"),
    "heatmap": ("tracks",),
    "frame_docs:local": ("reconstruction",),
    "frame_docs:frames": ("keyframes",),  # the local index of the extracted frames (no 3D needed)
    "frame_docs:azure": ("keyframes",),
}

# How a kind is named to users (endpoints and chat).
NAMES = {"reconstruction": "3D reconstruction", "orthomosaic": "stitched map", "corners": "survey corners",
         "flight_log": "flight record", "tracks": "vehicle tracks", "keyframes": "key frames",
         "heatmap": "heatmap", "frame_docs": "keyframe search index"}


def inputs_of(kind: str, variant: str = "") -> Tuple[str, ...]:
    return INPUTS.get(f"{kind}:{variant}") or INPUTS.get(kind) or ()


def _inputs(row) -> set:
    """Kinds ``row`` is built from: the table, plus any links its producer gave."""
    linked = {d.kind for d in row.depends_on.all()} if row.pk else set()
    return set(inputs_of(row.kind, row.variant)) | linked


def _mark(row, because: Dict[str, Any]) -> bool:
    from .models import VideoArtifact  # noqa: PLC0415

    if row.state == VideoArtifact.State.STALE and (
            because.get("outOfDate") or not (row.stale_because or {}).get("outOfDate")):
        return False  # already stale; only a direct cause replaces an inherited one
    VideoArtifact.objects.filter(pk=row.pk).update(state=VideoArtifact.State.STALE, stale_because=because)
    row.state, row.stale_because = VideoArtifact.State.STALE, because
    logger.info("ledger: %s is stale (%s)", row, because)
    return True


def _cascade(rows: List[Any], start: List[Any]) -> List[Any]:
    """Mark stale everything built, directly or not, from the rows in ``start`` (already stale)."""
    marked, queue = [], list(start)
    while queue:
        source = queue.pop(0)
        for row in rows:
            if row.pk != source.pk and source.kind in _inputs(row) and _mark(
                    row, {"input": source.kind, "variant": source.variant, "outOfDate": True,
                          "at": source.stale_because.get("at")}):
                marked.append(row)
                queue.append(row)
    return marked


def mark_dependents(rebuilt) -> List[Any]:
    """After ``rebuilt`` was made: mark stale each artifact built from it earlier, then theirs."""
    try:
        rows = [r for r in artifacts(rebuilt.account_id, rebuilt.video_pk) if r.pk != rebuilt.pk]
        at = rebuilt.built_at
        direct = []
        for row in rows:
            made = row.built_at or row.created_at
            if rebuilt.kind in _inputs(row) and (at is None or made is None or made <= at) and _mark(
                    row, {"input": rebuilt.kind, "variant": rebuilt.variant, "at": at.isoformat() if at else None}):
                direct.append(row)
        return direct + _cascade(rows, direct)
    except Exception as exc:  # noqa: BLE001
        logger.warning("ledger: dependents of %s not marked: %s", rebuilt, exc)
        return []


def reconcile(account_id, video_pk) -> List[Any]:
    """Mark stale each artifact older than one of its inputs, by build time (used by the backfill)."""
    rows = artifacts(account_id, video_pk)
    by_kind: Dict[str, List[Any]] = {}
    for row in rows:
        by_kind.setdefault(row.kind, []).append(row)
    direct = []
    for row in rows:
        if row.built_at is None:
            continue
        for kind in sorted(_inputs(row)):
            newer = [i for i in by_kind.get(kind, ()) if i.built_at and i.built_at > row.built_at]
            if newer:
                latest = max(newer, key=lambda i: i.built_at)
                if _mark(row, {"input": kind, "variant": latest.variant, "at": latest.built_at.isoformat()}):
                    direct.append(row)
                break
    return direct + _cascade(rows, direct)


def _when(iso: Optional[str]) -> str:
    return f" on {iso[:16].replace('T', ' ')} UTC" if iso else ""


def freshness(account_id, video_pk, kind: str, variant: Optional[str] = None) -> Dict[str, Any]:
    """``{"stale": True, "staleBecause": "..."}`` when the artifact is stale, else ``{}``. Never raises."""
    try:
        from .models import VideoArtifact  # noqa: PLC0415

        qs = VideoArtifact.objects.filter(account_id=str(account_id), video_pk=int(video_pk), kind=kind,
                                          state=VideoArtifact.State.STALE)
        if variant is not None:
            qs = qs.filter(variant=variant)
        row = qs.first()
        if row is None:
            return {}
        why = row.stale_because or {}
        name = NAMES.get(why.get("input"), why.get("input") or "an input")
        text = (f"the {name} it was built from is out of date" if why.get("outOfDate")
                else f"the {name} changed{_when(why.get('at'))} after this was made")
        return {"stale": True, "staleBecause": text}
    except Exception as exc:  # noqa: BLE001
        logger.info("ledger: freshness of %s for %s/%s unknown: %s", kind, account_id, video_pk, exc)
        return {}


# What a user re-runs to refresh each kind.
REFRESH = {"tracks": "re-run vehicle tracking", "frame_docs": "re-run the 3D reconstruction",
           "reconstruction": "re-run the 3D reconstruction", "orthomosaic": "rebuild the orthomosaic",
           # Chat rebuilds a stale local index by itself (core/azure/agents._local_rag_hits).
           "frame_docs:local": "ask again in a few minutes", "frame_docs:frames": "ask again in a few minutes"}


def stale_note(account_id, video_pk, kinds: Iterable[str]) -> Optional[str]:
    """One sentence for a chat answer that rests on stale artifacts, or None."""
    if not video_pk:
        return None
    parts = []
    for spec in kinds:
        kind, _, variant = spec.partition(":")
        fresh = freshness(account_id, video_pk, kind, variant or None)
        if fresh.get("stale"):
            refresh = REFRESH.get(spec) or REFRESH.get(kind, "rebuild it")
            parts.append(f"the {NAMES.get(kind, kind)} may be out of date ({fresh['staleBecause']}); "
                         f"{refresh} for current results")
    if not parts:
        return None
    return "Note: " + "; ".join(parts) + "."


def forget(account_id, video_pk, kind: str, variant: str) -> None:
    """Drop one catalog row whose artifact was replaced by another variant. Never raises."""
    try:
        from .models import VideoArtifact  # noqa: PLC0415

        VideoArtifact.objects.filter(account_id=str(account_id), video_pk=int(video_pk), kind=kind,
                                     variant=variant).delete()
    except Exception as exc:  # noqa: BLE001
        logger.info("ledger: %s:%s for %s/%s not dropped: %s", kind, variant, account_id, video_pk, exc)


def artifacts(account_id, video_pk) -> List[Any]:
    from .models import VideoArtifact  # noqa: PLC0415

    return list(VideoArtifact.objects.filter(account_id=str(account_id), video_pk=int(video_pk)))


def blob_prefix(account_id, video_pk) -> str:
    """Every derived blob of a video lives under this prefix (trailing slash: 6 never matches 60)."""
    return f"{account_id}/images/{video_pk}/"


# --------------------------------------------------------------------------- running jobs


def busy(account_id, video_pk) -> List[str]:
    """Names of jobs still running for this video; the row is not deleted while any is."""
    key = (str(account_id), str(video_pk))
    running = []
    from . import orthomosaic_jobs, vehicles, vggt_slam  # noqa: PLC0415

    for name, module in (("orthomosaic", orthomosaic_jobs), ("reconstruction", vggt_slam),
                         ("vehicles", vehicles)):
        with module._guard:
            if key in module._active:
                running.append(name)
    try:
        from core.local_rag import indexer  # noqa: PLC0415

        if indexer.get_state(account_id, video_pk).get("state") == indexer.RUNNING:
            running.append("local_rag")
    except Exception as exc:  # noqa: BLE001
        logger.info("ledger: local rag state unreadable: %s", exc)
    return running


# --------------------------------------------------------------------------- delete


def _source_blob(config, source_url: str) -> Tuple[Optional[str], Optional[str]]:
    """``(container, blob_name)`` when ``source_url`` is a blob in our own storage account."""
    if not source_url:
        return None, None
    parsed = urlparse(source_url)
    account = getattr(config, "storage_account", None)
    if parsed.scheme not in ("http", "https") or not account \
            or parsed.hostname != f"{account}.blob.core.windows.net":
        return None, None
    container, _, name = unquote(parsed.path).lstrip("/").partition("/")
    return (container, name) if container and name else (None, None)


def request_delete(entity, *, wait: bool = False):
    """Mark ``entity`` ``Deleting`` and start its purge. Safe to call again: it retries."""
    from .models import VideoEntity, VideoPurge  # noqa: PLC0415

    with transaction.atomic():
        VideoEntity.all_objects.filter(pk=entity.pk).update(status=VideoEntity.Status.DELETING)
        purge, created = VideoPurge.objects.get_or_create(
            account_id=str(entity.account_id), video_pk=entity.pk,
            defaults={"source_url": entity.sas_url or entity.video_url or ""})
        if not created and purge.state == VideoPurge.State.DONE:
            # The same id was deleted before and somehow came back; start over.
            VideoPurge.objects.filter(pk=purge.pk).update(
                state=VideoPurge.State.PENDING, steps={}, last_error="",
                source_url=entity.sas_url or entity.video_url or "")
            purge.refresh_from_db()
    if wait:
        return run_purge(purge.pk)
    _spawn(purge.pk)
    purge.refresh_from_db()
    return purge


def _spawn(purge_pk: int) -> None:
    threading.Thread(target=_run_with_retries, args=(purge_pk,), daemon=True,
                     name=f"video-purge-{purge_pk}").start()


def _run_with_retries(purge_pk: int) -> None:
    try:
        for delay in (0, *RETRY_DELAYS_S):
            if delay:
                time.sleep(delay)
            purge = run_purge(purge_pk)
            if purge is None or purge.state == purge.State.DONE:
                return
    finally:
        close_old_connections()


def run_purge(purge_pk: int):
    """One purge pass for one video. Never raises; returns the updated ``VideoPurge``."""
    from .models import VideoPurge  # noqa: PLC0415

    with _purging_guard:
        if purge_pk in _purging:
            return VideoPurge.objects.filter(pk=purge_pk).first()
        _purging.add(purge_pk)
    try:
        purge = VideoPurge.objects.filter(pk=purge_pk).first()
        if purge is None or purge.state == VideoPurge.State.DONE:
            return purge
        VideoPurge.objects.filter(pk=purge_pk).update(state=VideoPurge.State.RUNNING,
                                                      attempts=purge.attempts + 1)
        purge.refresh_from_db()
        try:
            steps = purge_pass(purge)
            VideoPurge.objects.filter(pk=purge_pk).update(state=VideoPurge.State.DONE, steps=steps,
                                                          last_error="")
            logger.info("ledger: video %s/%s deleted", purge.account_id, purge.video_pk)
        except PurgeIncomplete as exc:
            steps = exc.args[1] if len(exc.args) > 1 else {}
            VideoPurge.objects.filter(pk=purge_pk).update(state=VideoPurge.State.PENDING, steps=steps,
                                                          last_error=str(exc.args[0])[:2000])
            logger.warning("ledger: delete of video %s/%s incomplete: %s", purge.account_id,
                           purge.video_pk, exc.args[0])
        purge.refresh_from_db()
        return purge
    finally:
        with _purging_guard:
            _purging.discard(purge_pk)


def purge_pass(purge) -> Dict[str, Any]:
    """Run every step for ``purge``'s video. Raises :class:`PurgeIncomplete` if any step failed.

    Every step runs on every pass (they are all idempotent), so output a job wrote after an
    earlier pass is removed too. The row goes only when every other step succeeded and no job for
    the video is still running.
    """
    from core.azure.config import AzureEnvironmentConfig  # noqa: PLC0415

    account_id, video_pk = purge.account_id, purge.video_pk
    config = AzureEnvironmentConfig.from_settings()
    steps: Dict[str, Any] = {}
    errors: List[str] = []
    for name, step in (("blobs", lambda: _delete_blobs(config, account_id, video_pk)),
                       ("frame_docs", lambda: _delete_index_docs(account_id, video_pk)),
                       ("pgvector", lambda: _delete_pgvector(account_id, video_pk)),
                       ("object_store", lambda: _delete_object_rows(account_id, video_pk)),
                       ("work_dirs", lambda: _delete_work_dirs(account_id, video_pk)),
                       ("source", lambda: _delete_source(config, account_id, video_pk, purge.source_url))):
        try:
            steps[name] = step()
        except Exception as exc:  # noqa: BLE001 - recorded and retried
            steps[name] = {"error": f"{type(exc).__name__}: {exc}"[:500]}
            errors.append(f"{name}: {type(exc).__name__}")
    running = busy(account_id, video_pk)
    if running:
        errors.append(f"still running: {', '.join(running)}")
    if errors:
        steps["row"] = {"waiting": True}
        raise PurgeIncomplete("; ".join(errors), steps)
    steps["row"] = _delete_row(account_id, video_pk)
    return steps


def _delete_blobs(config, account_id, video_pk) -> Dict[str, Any]:
    from azure.core.exceptions import ResourceNotFoundError  # noqa: PLC0415

    from core.azure import blob as azure_blob  # noqa: PLC0415

    container = azure_blob.service_client(config).get_container_client(config.input_container)
    deleted = 0
    for blob in container.list_blobs(name_starts_with=blob_prefix(account_id, video_pk)):
        try:
            container.delete_blob(blob.name, delete_snapshots="include")
            deleted += 1
        except ResourceNotFoundError:
            pass
    return {"deleted": deleted}


def index_filter(account_id, video_pk) -> str:
    """The same scope the chat's search uses for one video (``core/azure/agents.py``)."""
    a, v = str(account_id).replace("'", "''"), str(video_pk).replace("'", "''")
    return f"account_id eq '{a}' and (startswith(path, '{a}/images/{v}/') or video_id eq '{v}')"


def _search_client(account_id):
    from core.azure import create_session_azure_environment  # noqa: PLC0415

    return create_session_azure_environment(f"account-{account_id}")._search_client_or_none()


def _delete_index_docs(account_id, video_pk) -> Dict[str, Any]:
    client = _search_client(account_id)
    if client is None:
        return {"skipped": "search is not configured"}
    deleted = 0
    for _ in range(1000):  # pages of up to 1000; bounded so a misbehaving service can't loop forever
        ids = [d["id"] for d in client.search(search_text="*", filter=index_filter(account_id, video_pk),
                                              select=["id"], top=1000)]
        if not ids:
            break
        client.delete_documents(documents=[{"id": i} for i in ids])
        deleted += len(ids)
    return {"deleted": deleted}


def _delete_pgvector(account_id, video_pk) -> Dict[str, Any]:
    from core.local_rag import setting  # noqa: PLC0415

    if not str(setting("DVSA_PGVECTOR_URL", "")):
        return {"skipped": "pgvector is not configured"}
    from core.local_rag import store  # noqa: PLC0415

    store.delete_video(account_id, video_pk)
    return {"deleted": True}


def _delete_object_rows(account_id, video_pk) -> Dict[str, Any]:
    from .models import ObjectTrack, Zone  # noqa: PLC0415

    tracks, _ = ObjectTrack.objects.filter(video_id=video_pk).delete()
    zones, _ = Zone.objects.filter(video_id=video_pk).delete()
    return {"tracks": tracks, "zones": zones}


def _delete_work_dirs(account_id, video_pk) -> Dict[str, Any]:
    removed = []
    for setting_name in ("DVSA_ORTHOMOSAIC_WORK_DIR", "DVSA_VGGT_WORK_DIR"):
        root = str(getattr(settings, setting_name, "") or "")
        if not root:
            continue
        path = os.path.join(root, f"{account_id}-{video_pk}")
        if os.path.isdir(path):
            shutil.rmtree(path)
            removed.append(setting_name)
    return {"removed": removed}


def _delete_source(config, account_id, video_pk, source_url: str) -> Dict[str, Any]:
    from azure.core.exceptions import ResourceNotFoundError  # noqa: PLC0415

    from core.azure import blob as azure_blob  # noqa: PLC0415

    from .models import VideoEntity  # noqa: PLC0415

    container, name = _source_blob(config, source_url)
    if not name:
        return {"skipped": "not a blob in this storage account"}
    if container != config.input_container or not name.startswith(f"{account_id}/"):
        return {"skipped": "outside the account's folder"}
    for other in VideoEntity.objects.filter(account_id=str(account_id)).exclude(pk=video_pk):
        if _source_blob(config, other.sas_url or other.video_url or "")[1] == name:
            return {"kept": f"also the source of video {other.pk}"}
    try:
        azure_blob.service_client(config).get_container_client(container).delete_blob(
            name, delete_snapshots="include")
        return {"deleted": name}
    except ResourceNotFoundError:
        return {"deleted": name, "already_gone": True}


def _delete_row(account_id, video_pk) -> Dict[str, Any]:
    from .models import VideoArtifact, VideoEntity  # noqa: PLC0415

    rows, _ = VideoEntity.all_objects.filter(pk=video_pk, account_id=str(account_id)).delete()
    VideoArtifact.objects.filter(account_id=str(account_id), video_pk=video_pk).delete()
    return {"deleted": bool(rows)}


def source_missing(config, entity) -> Optional[bool]:
    """True only on a definite "blob not found"; None when it can't be told (auth, network, not ours)."""
    from azure.core.exceptions import ResourceNotFoundError  # noqa: PLC0415

    from core.azure import blob as azure_blob  # noqa: PLC0415

    container, name = _source_blob(config, entity.sas_url or entity.video_url or "")
    if not name:
        return None
    try:
        azure_blob.service_client(config).get_container_client(container).get_blob_client(
            name).get_blob_properties()
        return False
    except ResourceNotFoundError:
        return True
    except Exception as exc:  # noqa: BLE001 - never treat an auth or network error as missing
        logger.info("ledger: source of video %s not checked: %s", entity.pk, type(exc).__name__)
        return None


# --------------------------------------------------------------------------- backfill

_BLOB_KINDS = (
    # (test on the path relative to the video's prefix, kind, variant from the path)
    (lambda r: r.startswith("corners/"), "corners", lambda r: ""),
    (lambda r: r.startswith("vggt/"), "reconstruction", lambda r: ""),
    (lambda r: r.startswith("vehicles/thumbs/"), "thumbnails", lambda r: ""),
    (lambda r: r.startswith("vehicles/vehicles_tracked") and r.endswith(".mp4"), "tracked_video",
     lambda r: r[len("vehicles/vehicles_tracked"):-len(".mp4")].lstrip("_")),
    (lambda r: r.startswith("vehicles/vehicles_tracking") and r.endswith(".json"), "tracking_report",
     lambda r: r[len("vehicles/vehicles_tracking"):-len(".json")].lstrip("_")),
    (lambda r: r.startswith("objects/heatmap_") and r.endswith(".png"), "heatmap",
     lambda r: r[len("objects/heatmap_"):-len(".png")]),
    (lambda r: r == "orthomosaic.jpg", "orthomosaic", lambda r: ""),
    (lambda r: r == "flight_record.txt", "flight_log", lambda r: ""),
    (lambda r: r.startswith("frame") and "/" not in r, "keyframes", lambda r: ""),
)

_FOLDER_KINDS = {"corners": "corners/", "reconstruction": "vggt/", "thumbnails": "vehicles/thumbs/",
                 "keyframes": "frame"}


def classify(rel: str) -> Tuple[str, str]:
    """``(kind, variant)`` for a blob path relative to ``{account}/images/{video}/``."""
    from . import snapshots  # noqa: PLC0415

    if rel in snapshots.NAMES:
        return "snapshot", rel
    for test, kind, variant in _BLOB_KINDS:
        if test(rel):
            return kind, variant(rel)
    return "other", rel.split("/", 1)[0]


def backfill(config, entity) -> Dict[str, Any]:
    """Fill the catalog for one existing video from its blob folder, rows and frame documents.

    A video whose source file is definitely gone is deleted (it can't stay active without it).
    """
    from core.azure import blob as azure_blob  # noqa: PLC0415

    from .models import ObjectTrack, VideoArtifact  # noqa: PLC0415

    account_id, video_pk = str(entity.account_id), entity.pk
    if source_missing(config, entity):
        purge = request_delete(entity)
        return {"video": video_pk, "source_missing": True, "delete": purge.state}
    prefix = blob_prefix(account_id, video_pk)
    container = azure_blob.service_client(config).get_container_client(config.input_container)
    found: Dict[Tuple[str, str], Dict[str, int]] = {}
    for blob in container.list_blobs(name_starts_with=prefix):
        rel = blob.name[len(prefix):]
        key = classify(rel)
        agg = found.setdefault(key, {"items": 0, "size": 0, "name": blob.name, "at": None})
        agg["items"] += 1
        agg["size"] += int(getattr(blob, "size", 0) or 0)
        modified = getattr(blob, "last_modified", None)
        if rel.endswith("orthomosaic_choice.json") or rel == "vggt/vggt_slam.json" or re.match(
                r"vggt/output/[^/]+/", rel):
            modified = None  # a read cache, the manifest, a map search: written after the map was built
        if modified is not None and (agg["at"] is None or modified > agg["at"]):
            agg["at"] = modified  # built when its last file was written
    kinds = []
    for (kind, variant), agg in found.items():
        if kind == "snapshot":
            continue
        location = prefix + _FOLDER_KINDS[kind] if kind in _FOLDER_KINDS else (
            prefix + variant + "/" if kind == "other" else agg["name"])
        record(account_id, video_pk, kind, location, producer="backfill", variant=variant,
               items=agg["items"], size_bytes=agg["size"], built_at=agg["at"], rebuilt=False)
        kinds.append(kind if not variant else f"{kind}:{variant}")
    from . import snapshots  # noqa: PLC0415

    have = {variant for (kind, variant) in found if kind == "snapshot"}
    written = []

    def snap(name, write):
        """The snapshot's path, writing it first when missing; ``(path, state)``."""
        if name in have:
            return snapshots.path(account_id, video_pk, name), "ready"
        try:
            out = write()
            written.append(name)
            return out, "ready"
        except Exception as exc:  # noqa: BLE001 - the row is kept, marked failed
            logger.warning("ledger backfill: %s snapshot for %s failed: %s", name, video_pk, type(exc).__name__)
            return None, "failed"

    tracks = ObjectTrack.objects.filter(video_id=video_pk).count()
    if tracks:
        path, state = snap(snapshots.TRACKS, lambda: snapshots.snapshot_tracks(account_id, video_pk, config))
        # Tracks carry no build time; the same vehicle run wrote their thumbnails and report.
        run = [agg["at"] for (kind, _), agg in found.items()
               if kind in ("thumbnails", "tracking_report") and agg["at"] is not None]
        record(account_id, video_pk, "tracks", "videos_objecttrack", store="db", producer="backfill", items=tracks,
               params={"snapshot": path}, state=state, built_at=max(run) if run else None, rebuilt=False)
        kinds.append("tracks")
    from .models import Zone  # noqa: PLC0415

    zones = Zone.objects.filter(video_id=video_pk).count()
    if zones:
        path, state = snap(snapshots.ZONES, lambda: snapshots.snapshot_zones(account_id, video_pk, config))
        record(account_id, video_pk, "zones", "videos_zone", store="db", producer="backfill", items=zones,
               params={"snapshot": path}, state=state, rebuilt=False)
        kinds.append("zones")
    try:
        from core.local_rag import indexer, setting, store  # noqa: PLC0415

        if str(setting("DVSA_PGVECTOR_URL", "")):
            n = store.count(account_id, video_pk)
            if n:
                try:  # which frames the rows were built from: 3D keyframes or extracted frames
                    variant = indexer.source_of(store.frame_ids(account_id, video_pk))
                except Exception as exc:  # noqa: BLE001
                    logger.info("ledger backfill: pgvector frames for %s unread: %s", video_pk, type(exc).__name__)
                    variant = indexer.LOCAL

                def write_local():
                    rows = store.rows(account_id, video_pk)
                    model = rows[0]["model"] if rows else indexer.model_id()
                    return snapshots.snapshot_local_docs(account_id, video_pk, rows, model, config)

                path, state = snap(snapshots.LOCAL_DOCS, write_local)
                record(account_id, video_pk, "frame_docs", store.TABLE, store="pgvector", variant=variant,
                       producer="backfill", items=n, params={"snapshot": path}, state=state, rebuilt=False)
                kinds.append(f"frame_docs:{variant}")
    except Exception as exc:  # noqa: BLE001
        logger.info("ledger backfill: pgvector count for %s failed: %s", video_pk, type(exc).__name__)
    try:
        client = _search_client(account_id)
        if client is not None:
            results = client.search(search_text="*", filter=index_filter(account_id, video_pk),
                                    select=["id"], top=0, include_total_count=True)
            n = results.get_count() or 0
            if n:
                # The index's vectors can't be read back reliably, so a missing snapshot stays missing
                # until the next ingest writes one.
                path = snapshots.path(account_id, video_pk, snapshots.AZURE_DOCS) \
                    if snapshots.AZURE_DOCS in have else None
                record(account_id, video_pk, "frame_docs", getattr(client, "_index_name", "") or "search index",
                       store="index", variant="azure", producer="backfill", items=n, params={"snapshot": path},
                       rebuilt=False)
                kinds.append("frame_docs:azure")
    except Exception as exc:  # noqa: BLE001
        logger.info("ledger backfill: index count for %s failed: %s", video_pk, type(exc).__name__)
    stale = [str(r) for r in reconcile(account_id, video_pk)]
    return {"video": video_pk, "kinds": sorted(kinds), "snapshots_written": written, "stale": stale,
            "catalog": VideoArtifact.objects.filter(account_id=account_id, video_pk=video_pk).count()}
