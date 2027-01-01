"""Build a video's pgvector index: caption keyframes, add their tags and times, embed, store.

One document per VGGT keyframe::

    Keyframe 117 at 92.8 s into the flight: <caption>. Tags: parking garage, truck, office building.

A video is indexed in a background thread (one at a time: captioning uses the GPU through Ollama),
started from the chat the first time a video without an index is asked about, or with
``python manage.py local_rag_index``. State lives in the Django cache, like the other jobs.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from typing import Any, Dict, Optional

from django.core.cache import cache

from . import caption_model, embed_model

logger = logging.getLogger("apps.azure")

NONE, RUNNING, COMPLETED, FAILED = "none", "running", "completed", "failed"
TOP_TAGS = 5
_STATE_TTL = 24 * 3600
_slot = threading.BoundedSemaphore(1)
_guard = threading.Lock()
_active: set = set()


def model_id() -> str:
    """Identifies what a stored row was built with; a change re-indexes the video."""
    return f"{embed_model()}|{caption_model()}"


def _key(account_id, video_id) -> str:
    return f"local_rag:{account_id}:{video_id}"


def get_state(account_id, video_id) -> Dict[str, Any]:
    return cache.get(_key(account_id, video_id)) or {"state": NONE}


def _set_state(account_id, video_id, state: str, **extra) -> Dict[str, Any]:
    value = {"state": state, "updated": time.time(), **extra}
    cache.set(_key(account_id, video_id), value, _STATE_TTL)
    return value


def _frame_number(frame: str) -> Optional[int]:
    digits = re.findall(r"\d+", frame)
    return int(digits[-1]) if digits else None


def build_documents(manifest: Dict, frame_tags: Optional[Dict], captions: Dict[str, str]):
    from apps.videos import vggt_slam  # noqa: PLC0415

    interval = (((manifest.get("stages") or {}).get("keyframes") or {}).get("summary") or {}).get("interval_s")
    tags = {e.get("frame"): [t.get("tag") for t in (e.get("tags") or [])[:TOP_TAGS] if t.get("tag")]
            for e in (frame_tags or {}).get("frames") or []}
    docs = []
    for frame, caption in captions.items():
        t = vggt_slam._frame_time(frame, interval)
        number = _frame_number(frame)
        head = f"Keyframe {number}" + (f" at {t:.1f} s into the flight" if t is not None else "")
        parts = [caption.strip().rstrip(".")] if caption and caption.strip() else []
        if tags.get(frame):
            parts.append("Tags: " + ", ".join(tags[frame]))
        if not parts:
            continue
        docs.append({"frame": frame, "t": t, "content": f"{head}: " + ". ".join(parts) + "."})
    return docs


def index_video(account_id, video_id, config=None, progress=None) -> Dict[str, Any]:
    """Caption, embed and store every keyframe of a completed reconstruction."""
    from apps.videos import vggt_slam  # noqa: PLC0415
    from core.azure.config import AzureEnvironmentConfig  # noqa: PLC0415

    from . import captions as caps  # noqa: PLC0415
    from . import embed, store  # noqa: PLC0415

    config = config or AzureEnvironmentConfig.from_settings()
    manifest = vggt_slam.load_manifest(config, account_id, video_id)
    if manifest.get("state") != vggt_slam.COMPLETED or not caps.keyframe_ids(manifest):
        raise RuntimeError("the video has no completed 3D reconstruction")
    prefix = vggt_slam.blob_prefix(account_id, video_id)
    frame_tags = vggt_slam._stored_frame_tags(config, prefix, manifest)
    started = time.monotonic()
    captions = caps.caption_keyframes(config, prefix, manifest, progress=progress)
    docs = build_documents(manifest, frame_tags, captions)
    vectors = embed.embed_documents([d["content"] for d in docs])
    for doc, vec in zip(docs, vectors):
        doc["embedding"] = vec
    store.delete_video(account_id, video_id)
    stored = store.upsert(account_id, video_id, docs, model_id())
    summary = {"keyframes": len(captions), "captioned": sum(1 for c in captions.values() if c),
               "documents": stored, "seconds": round(time.monotonic() - started, 1)}
    logger.info("local rag: indexed video %s/%s %s", account_id, video_id, summary)
    from apps.videos import ledger, snapshots  # noqa: PLC0415

    try:
        snapshot, snap_state = snapshots.snapshot_local_docs(account_id, video_id, docs, model_id(), config), "ready"
    except Exception as exc:  # noqa: BLE001 - the rows are stored; the catalog marks the copy missing
        logger.warning("local rag: snapshot for %s/%s failed: %s", account_id, video_id, type(exc).__name__)
        snapshot, snap_state = None, "failed"
    ledger.record(account_id, video_id, "frame_docs", store.TABLE, store="pgvector", variant="local",
                  producer="local-rag", items=stored, params={"model": model_id(), "snapshot": snapshot},
                  depends_on=("reconstruction",), state=snap_state)
    return summary


READY, MISSING, UNAVAILABLE = "ready", "missing", "unavailable"


def index_status(account_id, video_id) -> str:
    """``ready`` (rows for the current models), ``missing``, or ``unavailable`` (no pgvector)."""
    from . import store  # noqa: PLC0415

    try:
        return READY if store.count(account_id, video_id, model_id()) > 0 else MISSING
    except store.StoreUnavailable:
        return UNAVAILABLE


def _run(account_id, video_id) -> None:
    key = (str(account_id), str(video_id))
    try:
        with _slot:
            _set_state(account_id, video_id, RUNNING, done=0, total=None)

            def progress(done, total):
                _set_state(account_id, video_id, RUNNING, done=done, total=total)

            summary = index_video(account_id, video_id, progress=progress)
            _set_state(account_id, video_id, COMPLETED, **summary)
    except Exception as exc:  # noqa: BLE001 - recorded, never raised into the chat
        logger.warning("local rag: indexing video %s/%s failed: %s", account_id, video_id, exc)
        _set_state(account_id, video_id, FAILED, reason=str(exc)[:300])
    finally:
        with _guard:
            _active.discard(key)


def start(account_id, video_id) -> bool:
    """Start indexing in the background unless it is already running; True when started."""
    key = (str(account_id), str(video_id))
    with _guard:
        if key in _active:
            return False
        _active.add(key)
    _set_state(account_id, video_id, RUNNING, done=0, total=None, queued=True)
    threading.Thread(target=_run, args=(account_id, video_id), daemon=True,
                     name=f"local-rag-{account_id}-{video_id}").start()
    return True
