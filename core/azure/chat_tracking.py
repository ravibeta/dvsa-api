"""The video's vehicle tracking report, as text the chat's models can read.

``POST /videos/vehicles/`` writes ``{account}/images/{video}/vehicles/vehicles_tracking.json``
(see apps/videos/vehicles.py). When a chat question is about vehicles or their tracks and that
report exists, :func:`tracking_context` returns a short summary of it: counts, the busiest
moment, a sampled timeline and the longest tracks. The whole report carries per-frame data
and trajectories, far too much for a prompt, so only those figures are kept.

When the object store is on (``DVSA_OBJECTS_STORE``) and holds the video's tracks
(apps/videos/object_store.py), exact counts from the database for the question's filters ("red
trucks", "parked cars") come first, and the report summary follows in the space left. With the
store off, only the report summary is given, as before the store existed.

Nothing here raises: no report, an unreadable one or storage being down all give ``None``,
and the chat answers exactly as it did without it.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional

from django.conf import settings

from core.azure.config import AzureEnvironmentConfig

logger = logging.getLogger("apps.azure")

REPORT_BLOB = "{account}/images/{video}/vehicles/vehicles_tracking.json"
MAX_REPORT_BYTES = 32 * 1024 * 1024
HEADING = "Vehicle tracking report for the whole video"

_WORDS = re.compile(
    r"\b(track(?:s|ed|ing)?|vehicles?|cars?|trucks?|bus(?:es)?|motorcycles?|bicycles?|bikes?|"
    r"traffic|moving|parked|stationary|speed|drive|driving|driven)\b", re.IGNORECASE)


def wanted(question: str) -> bool:
    """Whether ``question`` is about vehicles or their tracks."""
    return bool(_WORDS.search(question or ""))


def _setting(name: str, default):
    value = getattr(settings, name, default)
    return default if value in (None, "") else value


def blob_name(account_id, video_id) -> str:
    return REPORT_BLOB.format(account=account_id, video=video_id)


def load_report(config: AzureEnvironmentConfig, account_id, video_id) -> Optional[Dict[str, Any]]:
    """The parsed report, or None when there is none (or it can't be read)."""
    from core.azure import blob as azure_blob  # noqa: PLC0415

    try:
        client = azure_blob.service_client(config).get_blob_client(
            container=config.input_container, blob=blob_name(account_id, video_id))
        if not client.exists():
            return None
        size = client.get_blob_properties().size
        if size and size > MAX_REPORT_BYTES:
            logger.info("chat tracking: report is %d bytes; skipping it", size)
            return None
        report = json.loads(client.download_blob().readall())
        return report if isinstance(report, dict) else None
    except Exception as exc:  # noqa: BLE001
        logger.info("chat tracking: report not read: %s", type(exc).__name__)
        return None


def _num(value, digits: int = 1) -> str:
    try:
        return f"{round(float(value), digits):g}"
    except (TypeError, ValueError):
        return "?"


def _plural(n, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def _timeline(rows: List[Dict[str, Any]], samples: int) -> List[str]:
    if not rows:
        return []
    step = max(1, -(-len(rows) // samples))  # ceil
    picked = rows[::step]
    if picked[-1] is not rows[-1]:
        picked.append(rows[-1])
    return [f"{r.get('second')} s: {_num(r.get('visible'))} visible ({_num(r.get('moving'))} moving, "
            f"{_num(r.get('stationary'))} stationary)" for r in picked]


def _track(t: Dict[str, Any]) -> str:
    durs = t.get("durations_s") or {}
    parts = [f"track {t.get('id')} ({t.get('class', 'vehicle')}): {_num(t.get('first_t'))}-"
             f"{_num(t.get('last_t'))} s into the video ({_num(t.get('duration_s'))} s)",
             f"mostly {str(t.get('dominant_state', 'unknown')).lower()}"]
    if durs:
        parts.append(f"moving {_num(durs.get('moving', 0))} s, stationary {_num(durs.get('stationary', 0))} s")
    if t.get("max_speed_bl_s") is not None:
        parts.append(f"top speed {_num(t.get('max_speed_bl_s'), 2)} body lengths/s")
    return ", ".join(parts)


def summarize(report: Dict[str, Any], max_chars: int = 3000, samples: int = 12,
              max_tracks: int = 12) -> Optional[str]:
    """A plain-text summary of ``report``, at most ``max_chars`` long."""
    vehicles = report.get("vehicles")
    if not isinstance(vehicles, dict):
        return None
    video = report.get("video") or {}
    span = video.get("processed_range_s") or []
    lines = [HEADING + (f" ({_num(span[0])}-{_num(span[1])} s processed)" if len(span) == 2 else "")
             + ". Counts are model estimates, not ground truth; one vehicle can get several track IDs "
               "when it is lost and found again or leaves and re-enters the view."]
    lines.append(f"- Distinct track IDs: {vehicles.get('unique_track_ids', 0)} "
                 f"({vehicles.get('unique_track_ids_lasting_ge_1s', 0)} lasting at least 1 s).")
    lines.append(f"- Most vehicles tracked at the same time: {vehicles.get('peak_simultaneous_tracked', 0)}"
                 + (f", at {_num(vehicles.get('peak_at_t'))} s" if vehicles.get("peak_at_t") is not None else "")
                 + f"; median at the same time: {_num(vehicles.get('median_simultaneous_tracked', 0))}.")
    by_class = {k: v for k, v in (vehicles.get("by_class") or {}).items() if v}
    if by_class:
        lines.append("- Tracks by type: " + ", ".join(f"{k} {v}" for k, v in by_class.items()) + ".")
    states = vehicles.get("tracks_by_dominant_state") or {}
    if states:
        lines.append("- Tracks by main state: " + ", ".join(f"{k} {v}" for k, v in states.items()) + ".")
    timeline = _timeline(report.get("timeline_per_second") or [], samples)
    if timeline:
        lines.append("- Vehicles in view over time: " + "; ".join(timeline) + ".")
    tracks = [t for t in report.get("tracks") or [] if isinstance(t, dict)]
    tracks.sort(key=lambda t: -float(t.get("duration_s") or 0))
    shown = tracks[:max_tracks]
    if shown:
        lines.append(f"- Longest {_plural(len(shown), 'track')} of {len(tracks)}:")
        lines.extend(f"  - {_track(t)}." for t in shown)
    text = ""
    for line in lines:
        if len(text) + len(line) + 1 > max_chars:
            break
        text += line + "\n"
    return text.strip() or None


def tracking_context(question: str, account_id, video_id,
                     config: Optional[AzureEnvironmentConfig] = None) -> Optional[str]:
    """The tracking report summary for a vehicle question about a video that has one, else None."""
    if not video_id or not wanted(question):
        return None
    if str(_setting("DVSA_CHAT_TRACKING", "true")).strip().lower() not in ("1", "true", "yes", "on"):
        return None
    max_chars = int(_setting("DVSA_CHAT_TRACKING_MAX_CHARS", 3000))
    facts = _store_facts(question, account_id, video_id)
    if facts and len(facts) > max_chars:
        facts = facts[:max_chars].rsplit("\n", 1)[0]
    room = max_chars - (len(facts) + 1 if facts else 0)
    text = None
    try:
        config = config or AzureEnvironmentConfig.from_settings()
    except Exception as exc:  # noqa: BLE001
        logger.info("chat tracking: no storage config: %s", type(exc).__name__)
        config = None
    if config is not None and room > 200:
        report = load_report(config, account_id, video_id)
        if report:
            text = summarize(report, max_chars=room)
    combined = "\n".join(t for t in (facts, text) if t) or None
    if combined:
        logger.info("chat tracking: %s for %s/%s added (%d chars)",
                    "store + report" if facts and text else ("store" if facts else "report"),
                    account_id, video_id, len(combined))
    return combined


def _store_facts(question: str, account_id, video_id) -> Optional[str]:
    """Exact counts from the object store, or None (no rows, no database, or the store is off)."""
    try:
        from apps.videos import object_store  # noqa: PLC0415

        if not object_store.enabled():
            return None
        from apps.videos import object_chat  # noqa: PLC0415

        return object_chat.chat_facts(question, account_id, video_id)
    except Exception as exc:  # noqa: BLE001
        logger.info("chat tracking: object store unavailable: %s", type(exc).__name__)
        return None
