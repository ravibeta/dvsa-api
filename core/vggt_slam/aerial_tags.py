"""Fixed vocabulary of aerial scene tags, scored per keyframe with CLIP (``frame_features`` stage).

Every keyframe's whole-frame CLIP vector is compared with each tag's text vector (the tag in
``TEMPLATE``); the best ``TOP_K`` tags are stored with the frame. A search term then matches a
frame when one of its tags and the term share all the words of the shorter of the two, compared
literally (case and simple plurals aside). The term itself is never rewritten or expanded.

Changing ``TAGS``, ``TEMPLATE`` or ``TOP_K`` changes ``VERSION`` and so re-runs the stage.
Pure Python: no torch needed to match.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Dict, Iterable, List, Optional

TEMPLATE = "an aerial photo of {}"
TOP_K = 10

TAGS = (
    # buildings and structures
    "building", "house", "apartment building", "office building", "skyscraper", "residential neighborhood",
    "parking garage", "warehouse", "factory", "industrial building", "shopping mall", "stadium", "church",
    "school", "hospital", "rooftop", "solar panels", "construction site", "crane", "greenhouse", "barn",
    "tower", "water tower", "chimney", "storage tank", "silo", "power plant", "gas station",
    # transport
    "road", "highway", "intersection", "roundabout", "bridge", "overpass", "pedestrian overpass",
    "footbridge", "tunnel", "railway track", "train", "train station", "parking lot", "car", "truck",
    "bus", "motorcycle", "bicycle", "boat", "ship", "harbor", "airport", "runway", "airplane", "helicopter",
    "container yard", "shipping containers", "sidewalk", "dirt road",
    # utilities
    "power line", "electricity pylon", "wind turbine", "antenna tower", "fence", "wall",
    # people and open spaces
    "person", "crowd", "plaza", "park", "playground", "sports field", "tennis court", "swimming pool",
    "running track", "golf course", "cemetery",
    # land and water
    "tree", "forest", "grass field", "farmland", "bare soil", "sand", "beach", "river", "canal", "lake",
    "pond", "sea", "dam", "hill", "mountain", "quarry", "desert", "snow",
)

VERSION = hashlib.sha256(json.dumps({"tags": TAGS, "template": TEMPLATE, "top_k": TOP_K}).encode()
                         ).hexdigest()[:12]

_WORD = re.compile(r"[a-z0-9]+")


def _stem(word: str) -> str:
    """Singular form for matching only: ``garages`` -> ``garage``, ``buses`` -> ``bus``."""
    if len(word) > 4 and word.endswith(("ses", "xes", "ches", "shes")):
        return word[:-2]
    if len(word) > 3 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def words(text: str) -> frozenset:
    return frozenset(_stem(w) for w in _WORD.findall(str(text).lower()))


def tag_matches_term(tag: str, term: str) -> bool:
    """True when every word of the shorter of ``tag`` / ``term`` is in the other."""
    t, q = words(tag), words(term)
    if not t or not q:
        return False
    return t <= q or q <= t


def matching_tags(term: str, tags: Iterable[str] = TAGS) -> List[str]:
    return [t for t in tags if tag_matches_term(t, term)]


def match_frames(term: str, frame_tags: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keyframes whose stored tags match ``term``, best first.

    ``frame_tags`` is the ``frame_tags.json`` written by ``frame_features.py``:
    ``{"frames": [{"frame": "frame_0001", "tags": [{"tag", "score", "prob"}, ...]}, ...]}``.
    Each match keeps the frame's best matching tag with its rank among that frame's tags.
    """
    out = []
    for entry in (frame_tags or {}).get("frames") or []:
        best = None
        for rank, tag in enumerate(entry.get("tags") or [], start=1):
            if tag_matches_term(tag.get("tag", ""), term):
                best = {"frame": entry.get("frame"), "tag": tag.get("tag"), "rank": rank,
                        "score": tag.get("score"), "prob": tag.get("prob")}
                break
        if best and best["frame"]:
            out.append(best)
    out.sort(key=lambda m: (m["rank"], -(m["prob"] or 0.0)))
    return out
