"""Exact figures from the object store for a chat question about a video's vehicles.

The question is turned into filters by keyword rules ("how many red trucks were parked?" ->
``class=truck, color=red, state=STATIONARY``); the database then gives exact counts of the store's
rows, which the chat passes to its models as facts. The counts are still of model-made tracks, and
the text says so. Returns None when the video has no tracks in the store, and never raises.
"""

from __future__ import annotations

import logging
import re
from typing import Dict, List, Optional

logger = logging.getLogger("apps.videos")

HEADING = "Object store for this video"

_CLASSES = {
    "car": r"cars?", "truck": r"trucks?|lorr(?:y|ies)", "bus": r"bus(?:es)?",
    "motorcycle": r"motorcycles?|motorbikes?|scooters?", "bicycle": r"bicycles?|bikes?|cyclists?",
}
_COLORS = {
    "red": r"red", "white": r"white", "black": r"black", "gray": r"gr[ae]y|silver", "blue": r"blue",
    "green": r"green", "yellow": r"yellow", "orange": r"orange", "brown": r"brown|tan|beige",
    "purple": r"purple|violet",
}
_STATES = {"MOVING": r"moving|driving|in motion|travel(?:l)?ing",
           "STATIONARY": r"parked|stationary|stopped|idle|not moving"}


def _found(table: Dict[str, str], text: str) -> List[str]:
    return [k for k, pat in table.items() if re.search(rf"\b(?:{pat})\b", text, re.IGNORECASE)]


def filters_from_question(question: str) -> Dict[str, List[str]]:
    text = question or ""
    states = _found(_STATES, text)
    if "MOVING" in states and re.search(r"\bnot moving\b", text, re.IGNORECASE):
        states.remove("MOVING")
    return {"class": _found(_CLASSES, text), "color": _found(_COLORS, text), "state": states}


def _n(v, d=1):
    try:
        return f"{round(float(v), d):g}"
    except (TypeError, ValueError):
        return "?"


def _counts(qs, field: str, limit: int = 8) -> str:
    from django.db.models import Count  # noqa: PLC0415

    rows = qs.values(field).annotate(n=Count("id")).order_by("-n", field)[:limit]
    return ", ".join(f"{r[field] or 'unknown'} {r['n']}" for r in rows)


def chat_facts(question: str, account_id, video_id, max_tracks: int = 8) -> Optional[str]:
    try:
        from . import object_query as oq  # noqa: PLC0415
        from .models import ObjectTrack  # noqa: PLC0415

        if not video_id or not str(video_id).isdigit():
            return None
        base = ObjectTrack.objects.filter(account_id=str(account_id), video_id=int(video_id))
        total = base.count()
        if not total:
            return None
        f = filters_from_question(question)
        qs = base
        if f["class"]:
            qs = qs.filter(object_class__in=f["class"])
        if f["color"]:
            qs = qs.filter(color_name__in=f["color"])
        if f["state"]:
            qs = qs.filter(dominant_state__in=f["state"])
        registered = base.filter(quality__map_registered=True).exists()
        lines = [f"{HEADING} ({total} tracked objects; positions "
                 + ("placed on the orthomosaic" if registered else "relative to the first frame")
                 + "). These are exact counts of the tracks in the database, but the tracks are model "
                   "estimates: one vehicle can have several tracks, and colours are coarse."]
        lines.append(f"- By type: {_counts(base, 'object_class')}.")
        lines.append(f"- By colour: {_counts(base, 'color_name')}.")
        lines.append(f"- By main state: {_counts(base, 'dominant_state')}.")
        applied = [f"{k}={'/'.join(v).lower()}" for k, v in f.items() if v]
        matching = qs.count()
        if applied:
            lines.append(f"- Tracks matching the question ({', '.join(applied)}): {matching}.")
        peak = oq.stats(list(qs.only("id", "first_t", "last_t", "video_id", "upload_id", "duration_s",
                                     "moving_s", "stationary_s", "object_class", "color_name",
                                     "dominant_state")), "class", oq.ObjectQuery())
        lines.append(f"- Most of {'these' if applied else 'them'} at the same time: {peak['peak_simultaneous']}"
                     + (f", at {_n(peak['peak_at_t'])} s" if peak.get("peak_at_t") is not None else "") + ".")
        longest = list(qs.order_by("-duration_s")[:max_tracks])
        if longest:
            lines.append(f"- Longest {'matching ' if applied else ''}tracks:")
        for tr in longest:
            parts = [f"  - track {tr.track_no} ({(tr.color_name + ' ') if tr.color_name else ''}{tr.object_class}): "
                     f"{_n(tr.first_t)}-{_n(tr.last_t)} s", f"mostly {tr.dominant_state.lower()}"]
            if tr.longest_stop_s:
                parts.append(f"longest stop {_n(tr.longest_stop_s)} s")
            if tr.heading_deg is not None:
                parts.append(f"heading {_n(tr.heading_deg, 0)} degrees")
            if tr.max_speed_bl_s is not None:
                parts.append(f"top speed {_n(tr.max_speed_bl_s, 2)} body lengths/s")
            lines.append(", ".join(parts) + ".")
        return "\n".join(lines)
    except Exception as exc:  # noqa: BLE001 - no store (or no database) => the chat goes on without it
        logger.info("chat objects: store not read: %s", type(exc).__name__)
        return None


# ----- exact answers (no language model) ---------------------------------------------------------
# A plain count ("how many red trucks were parked?") is answered from the tracks alone. Any other
# word in the question (a place, a time, "near", "left of") means it needs more than the filters,
# and the chat goes on to its other sources.
_COUNT_START = re.compile(r"^\s*how\s+many\b", re.IGNORECASE)
_FILLER = {
    "how", "many", "were", "was", "are", "is", "there", "in", "the", "this", "that", "video", "clip",
    "footage", "flight", "vehicle", "vehicles", "total", "altogether", "all", "of", "seen", "tracked",
    "visible", "appear", "appeared", "appears", "do", "does", "did", "you", "see", "count", "counted",
    "a", "an", "any", "overall", "in", "on", "camera", "drone", "together", "different", "unique",
    "distinct", "and", "or", "not",
}
_PLURAL = {"car": "cars", "truck": "trucks", "bus": "buses", "motorcycle": "motorcycles", "bicycle": "bicycles"}
_STATE_WORDS = {"MOVING": "moving", "STATIONARY": "parked or stopped"}


def _leftover(question: str) -> List[str]:
    text = question or ""
    for table in (_CLASSES, _COLORS, _STATES):
        for pat in table.values():
            text = re.sub(rf"\b(?:{pat})\b", " ", text, flags=re.IGNORECASE)
    words = re.findall(r"[a-z0-9']+", text.lower())
    return [w for w in words if w not in _FILLER]


def exact_answer(question: str, account_id, video_id) -> Optional[str]:
    """The answer to a plain vehicle count from the object store, or None. Never raises."""
    try:
        if not _COUNT_START.search(question or "") or _leftover(question):
            return None
        f = filters_from_question(question)
        if not (f["class"] or re.search(r"\bvehicles?\b", question, re.IGNORECASE)):
            return None
        from . import object_query as oq  # noqa: PLC0415
        from .models import ObjectTrack  # noqa: PLC0415

        if not video_id or not str(video_id).isdigit():
            return None
        qs = ObjectTrack.objects.filter(account_id=str(account_id), video_id=int(video_id))
        if not qs.exists():
            return None
        if f["class"]:
            qs = qs.filter(object_class__in=f["class"])
        if f["color"]:
            qs = qs.filter(color_name__in=f["color"])
        if f["state"]:
            qs = qs.filter(dominant_state__in=f["state"])
        n = qs.count()
        one = n == 1
        what = " or ".join(c if one else _PLURAL.get(c, c) for c in f["class"]) or ("vehicle" if one else "vehicles")
        colour = " or ".join(f["color"])
        state = " or ".join(_STATE_WORDS[s] for s in f["state"])
        subject = " ".join(p for p in (colour, what) if p)
        text = f"{n} {subject} {'was' if n == 1 else 'were'} tracked in this video"
        if state:
            text += f", mostly {state}"
        peak = oq.stats(list(qs.only("id", "first_t", "last_t", "video_id", "upload_id", "duration_s",
                                     "moving_s", "stationary_s", "object_class", "color_name",
                                     "dominant_state")), "class", oq.ObjectQuery())
        if n and peak.get("peak_simultaneous"):
            text += f"; at most {peak['peak_simultaneous']} at the same time"
            if peak.get("peak_at_t") is not None:
                text += f" ({_n(peak['peak_at_t'])} s in)"
        text += "."
        if not f["class"] and n:
            text += f" By type: {_counts(qs, 'object_class')}."
        return text + (" This is an exact count of the stored vehicle tracks. The tracks are model estimates: "
                       "one vehicle can be counted twice when it is lost and found again.")
    except Exception as exc:  # noqa: BLE001 - the chat answers from its other sources
        logger.info("chat objects: exact answer skipped: %s", type(exc).__name__)
        return None
