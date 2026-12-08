"""Download and refresh the upstream repositories the VGGT pipeline runs from.

Each repository is a shallow git checkout under ``DVSA_VGGT_HOME/<name>`` at the configured ref
(branch, tag or commit). It is re-fetched at most every ``DVSA_VGGT_UPDATE_HOURS``; when a
refresh fails (offline, GitHub down) an existing checkout is used and the failure is logged, so
only a first run without network is fatal.
"""

from __future__ import annotations

import logging
import os
import subprocess
import time
from typing import Dict

logger = logging.getLogger("apps.videos")

_MARKER = ".dvsa-fetched"


class UpstreamUnavailable(RuntimeError):
    pass


def _git(args, cwd, timeout=600) -> str:
    out = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=timeout, check=True)
    return out.stdout.strip()


def _fresh(path: str, ref: str, max_age_hours: float) -> bool:
    marker = os.path.join(path, _MARKER)
    if not os.path.isfile(marker):
        return False
    with open(marker, encoding="utf-8") as fh:
        if fh.read().strip() != ref:
            return False
    return (time.time() - os.path.getmtime(marker)) < max_age_hours * 3600


def ensure_checkout(name: str, url: str, ref: str, home: str, max_age_hours: float = 24) -> Dict[str, str]:
    """Return ``{"path", "url", "ref", "commit"}`` for an up-to-date checkout of ``url@ref``."""
    path = os.path.join(home, name)
    has_checkout = os.path.isdir(os.path.join(path, ".git"))
    if not (has_checkout and _fresh(path, ref, max_age_hours)):
        try:
            if not has_checkout:
                os.makedirs(path, exist_ok=True)
                _git(["init", "-q"], path)
                _git(["remote", "add", "origin", url], path)
            _git(["fetch", "-q", "--depth", "1", "origin", ref], path)
            _git(["checkout", "-q", "--force", "--detach", "FETCH_HEAD"], path)
            with open(os.path.join(path, _MARKER), "w", encoding="utf-8") as fh:
                fh.write(ref)
            logger.info("vggt upstream %s refreshed at %s", name, ref)
        except (OSError, subprocess.SubprocessError) as exc:
            usable = has_checkout and _has_head(path)
            if not usable:
                raise UpstreamUnavailable(f"cannot download {url}@{ref}: {_reason(exc)}") from exc
            logger.warning("vggt upstream %s refresh failed, using existing checkout: %s", name, _reason(exc))
    return {"path": path, "url": url, "ref": ref, "commit": _git(["rev-parse", "HEAD"], path)}


def _has_head(path: str) -> bool:
    try:
        _git(["rev-parse", "HEAD"], path)
        return True
    except (OSError, subprocess.SubprocessError):
        return False


def _reason(exc: Exception) -> str:
    stderr = getattr(exc, "stderr", None)
    return (stderr or str(exc)).strip()[-300:]
