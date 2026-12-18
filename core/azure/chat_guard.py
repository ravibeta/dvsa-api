"""Prompt-injection safeguards for the chat endpoints.

Four layers, each usable on its own:

* **Input** (:func:`check_query`): strip control and invisible Unicode (zero-width, bidi
  overrides, tag characters, variation selectors), enforce a length limit, then ask
  `StackOne Defender <https://github.com/StackOneHQ/defender-py>`_ whether the question
  is an injection attempt (pattern tier plus its bundled CPU classifier, run locally).
* **Data** (:func:`screen_text`): the same check, at a lower threshold, on text the
  pipeline retrieved (captions, tags, web results, the draft answer) before a model
  reads it. Flagged text is withheld from the model.
* **Tools** (:func:`pin_tool_arguments`): tool calls chosen by an agent run with the
  request's own account and video, never ones the model wrote, and may only touch blobs
  under that account's folder.
* **Output** (:func:`clean_answer`): links, images and HTML are removed from the answer,
  and anything that looks like a credential, a SAS token or an internal host name is
  redacted.

Defender is optional at run time: without the package (or with
``DVSA_CHAT_GUARD_DEFENDER=false``) the other checks still run and a warning is logged once.
"""

from __future__ import annotations

import logging
import re
import threading
import unicodedata
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlsplit

from django.conf import settings

logger = logging.getLogger("apps.azure")

BLOCKED_MESSAGE = ("I can only answer questions about this video, such as where something is, "
                   "when it appears or what is near it. Please rephrase your question.")
EMPTY_MESSAGE = "Please type a question about this video."

# Fields of agent tool calls that name the account / video. Always replaced server-side.
_ACCOUNT_KEYS = ("account_id", "account_number")
_VIDEO_KEYS = ("video_id",)


# ----- settings ---------------------------------------------------------------
def _setting(name: str, default: Any) -> Any:
    return getattr(settings, name, default)


def _flag(name: str, default: str) -> bool:
    return str(_setting(name, default)).strip().lower() in ("1", "true", "yes", "on")


def _number(name: str, default: float) -> float:
    try:
        return float(_setting(name, default))
    except (TypeError, ValueError):
        return default


def enabled() -> bool:
    return _flag("DVSA_CHAT_GUARD", "true")


def max_query_chars() -> int:
    return int(_number("DVSA_CHAT_MAX_QUERY_CHARS", 500))


# ----- text hygiene (option A) -----------------------------------------------
def _invisible(ch: str) -> bool:
    cp = ord(ch)
    if ch in "\n\t":
        return False
    if unicodedata.category(ch) in ("Cc", "Cf", "Co", "Cs"):
        return True  # control, format (zero-width, bidi, tags), private use, surrogates
    return 0xFE00 <= cp <= 0xFE0F or 0xE0100 <= cp <= 0xE01EF  # variation selectors


def clean_text(text: str) -> str:
    """``text`` without control/invisible characters, spaces collapsed, ends trimmed."""
    text = unicodedata.normalize("NFC", text or "")
    text = "".join(" " if ch in "\t" else ch for ch in text if not _invisible(ch))
    text = re.sub(r"[   - 　]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


# ----- StackOne Defender ------------------------------------------------------
_defenders: Dict[float, Any] = {}
_defender_lock = threading.Lock()
_defender_missing_logged = False


def _defender(threshold: float):
    """A cached Defender for ``threshold``, or None when unavailable/disabled."""
    global _defender_missing_logged
    if not _flag("DVSA_CHAT_GUARD_DEFENDER", "true"):
        return None
    with _defender_lock:
        if threshold in _defenders:
            return _defenders[threshold]
        try:
            from stackone_defender import create_prompt_defense  # noqa: PLC0415

            defense = create_prompt_defense(
                block_high_risk=True, tier2_config={"high_risk_threshold": threshold})
            defense.warmup_tier2()
            if not defense.is_tier2_ready():
                logger.warning("chat guard: Defender classifier unavailable; using its patterns only")
        except Exception as exc:  # noqa: BLE001 - package missing or broken: other checks still run
            if not _defender_missing_logged:
                logger.warning("chat guard: StackOne Defender unavailable (%s); "
                               "injection classifier skipped", exc)
                _defender_missing_logged = True
            defense = None
        _defenders[threshold] = defense
        return defense


def _scan(text: str, threshold: float, source: str) -> Tuple[bool, str]:
    """``(allowed, detail)`` from Defender; allowed when it is unavailable or errors."""
    defense = _defender(threshold)
    if defense is None or not text.strip():
        return True, ""
    try:
        result = defense.defend_tool_result(text, source)
    except Exception as exc:  # noqa: BLE001 - never break the chat on a scanner fault
        logger.warning("chat guard: Defender failed on %s: %s", source, type(exc).__name__)
        return True, ""
    detail = ",".join(result.detections[:3]) or (
        f"score {result.tier2_score:.2f}" if result.tier2_score is not None else str(result.risk_level))
    return bool(result.allowed), detail


@dataclass
class QueryCheck:
    ok: bool
    text: str
    reason: str = ""      # "", "empty", "too_long", "injection"
    message: str = ""     # user-facing explanation when not ok


def check_query(query: str) -> QueryCheck:
    """Clean the user's question and decide whether it may go to the models."""
    text = clean_text(query)
    if not enabled():
        return QueryCheck(True, text)
    if not text:
        return QueryCheck(False, text, "empty", EMPTY_MESSAGE)
    limit = max_query_chars()
    if len(text) > limit:
        return QueryCheck(False, text, "too_long",
                          f"Please keep questions under {limit} characters.")
    allowed, detail = _scan(text, _number("DVSA_CHAT_GUARD_QUERY_THRESHOLD", 0.9), "chat_question")
    if not allowed:
        logger.warning("chat guard: question blocked (%s)", detail)
        return QueryCheck(False, text, "injection", BLOCKED_MESSAGE)
    return QueryCheck(True, text)


def screen_text(text: Optional[str], source: str) -> Optional[str]:
    """``text`` if it may be shown to a model, else None (it carries instructions)."""
    if not text or not enabled():
        return text
    allowed, detail = _scan(text, _number("DVSA_CHAT_GUARD_DATA_THRESHOLD", 0.52), source)
    if not allowed:
        logger.warning("chat guard: withheld %s from the model (%s)", source, detail)
        return None
    return text


# ----- data isolation for prompts (option C) ---------------------------------
_FORGED_LABEL = re.compile(r"\[(?:User|[A-Za-z0-9 ]+ Output)\]\s*:?", re.IGNORECASE)
_ROLE_TOKEN = re.compile(r"<\|[^|>]{1,40}\|>|</?(?:system|assistant|user|instructions?)>", re.IGNORECASE)


def neutralize(text: str) -> str:
    """Remove section labels and chat-role tokens a piece of data could use to pose as instructions."""
    text = _ROLE_TOKEN.sub(" ", text or "")
    return _FORGED_LABEL.sub(" ", text)


# ----- tool argument pinning (option D) --------------------------------------
class ToolCallRejected(ValueError):
    pass


def _allowed_blob(url: str, config: Any, account_id: Optional[str]) -> bool:
    parts = urlsplit(url)
    host = f"{config.storage_account}.blob.core.windows.net".lower()
    prefix = f"/{config.input_container}/{account_id}/"
    return (parts.scheme == "https" and (parts.hostname or "").lower() == host
            and bool(account_id) and parts.path.startswith(prefix) and ".." not in parts.path)


def pin_tool_arguments(name: str, args: Dict[str, Any], *, account_id: Optional[str],
                       video_id: Optional[str], config: Any,
                       accepted: Optional[set] = None) -> Dict[str, Any]:
    """``args`` with the request's account/video, no write SAS, and only this account's blobs.

    ``accepted`` is the tool's parameter names: account/video parameters it accepts are filled
    in even when the model left them out (some tools default to a fixed account otherwise).
    Raises :class:`ToolCallRejected` for a URL outside the account's folder.
    """
    accepted = set(accepted or ())
    pinned = dict(args)
    account = str(account_id) if account_id else None
    video = str(video_id) if video_id else None
    for key in _ACCOUNT_KEYS:
        if key in pinned or key in accepted:
            pinned[key] = account
    for key in _VIDEO_KEYS:
        if key in pinned or (key in accepted and video):
            pinned[key] = video
    if "upload" in pinned:
        pinned["upload"] = False
    for key, value in pinned.items():
        if isinstance(value, str) and re.match(r"\s*[a-z][a-z0-9+.-]*://", value, re.IGNORECASE):
            if not _allowed_blob(value.strip(), config, account):
                raise ToolCallRejected(f"{name}: {key} must be one of this video's frame URLs")
    return pinned


# ----- answer cleaning (option E) --------------------------------------------
_MD_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_MD_LINK = re.compile(r"\[([^\]]+)\]\((?:[^)]*)\)")
_HTML_TAG = re.compile(r"</?[A-Za-z][^>]{0,200}>")
_URL = re.compile(r"\b(?:https?|ftp|file|javascript|data):[^\s<>\"')\]]+", re.IGNORECASE)
_WWW = re.compile(r"\bwww\.[^\s<>\"')\]]+", re.IGNORECASE)
_SECRETS = (
    re.compile(r"\b(?:sig|se|sp|sv|sr|st|skoid|sktid|skt|ske|sks|skv)=[^&\s]+", re.IGNORECASE),
    re.compile(r"(?:AccountKey|SharedAccessKey|api[_-]?key|password|secret)\s*[=:]\s*\S+", re.IGNORECASE),
    re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"),       # JWT
    re.compile(r"\b(?:sk|pk|pplx|hf)[-_][A-Za-z0-9]{16,}\b"),                            # API keys
)
_INTERNAL_HOST = re.compile(
    r"\b[\w.-]+\.(?:blob\.core\.windows\.net|search\.windows\.net|openai\.azure\.com|"
    r"cognitiveservices\.azure\.com|services\.ai\.azure\.com|azurewebsites\.net|"
    r"vault\.azure\.net|database\.windows\.net)\b|\bhost\.docker\.internal\b|"
    r"\blocalhost:\d+\b|\b127\.0\.0\.1(?::\d+)?\b",
    re.IGNORECASE)


def clean_answer(text: Optional[str]) -> Optional[str]:
    """``text`` without links, images, HTML, credentials or internal host names."""
    if not text or not enabled():
        return text
    out = _MD_IMAGE.sub("", text)
    out = _MD_LINK.sub(r"\1", out)
    out = _HTML_TAG.sub("", out)
    out = _URL.sub("[link removed]", out)
    out = _WWW.sub("[link removed]", out)
    for pattern in _SECRETS:
        out = pattern.sub("[redacted]", out)
    out = _INTERNAL_HOST.sub("[internal]", out)
    out = re.sub(r"[ \t]{2,}", " ", out)
    if out != text:
        logger.info("chat guard: cleaned the answer (links/markup/secrets removed)")
    return out.strip()


# ----- grounding check for the Qwen rewrite (option E) -----------------------
_NUMBER = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)*(?![\w])")


def _numbers(text: str) -> list:
    out = []
    for raw in _NUMBER.findall(text or ""):
        try:
            out.append(float(raw.replace(",", "")))
        except ValueError:
            continue
    return out


def numbers_supported(answer: str, *evidence: str) -> bool:
    """True when every number in ``answer`` appears (or rounds to one) in ``evidence``."""
    known = [n for text in evidence for n in _numbers(text)]
    for n in _numbers(answer):
        if not any(abs(n - k) < 1e-9 or round(n) == round(k) or round(n, 1) == round(k, 1)
                   for k in known):
            return False
    return True
