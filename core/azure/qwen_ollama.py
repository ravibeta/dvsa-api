"""Local Ollama baseline for ``qwen2.5vl:7b`` — a raw VLM answer, no agent.

This backs the ``/api/v1/videos/baseline-test/`` endpoint, which mirrors the
regular chat endpoint's request but bypasses all DVSA agentic/RAG synthesis:
it sends the user's question (and optional image) straight to a locally hosted
``qwen2.5vl:7b`` via `Ollama <https://ollama.com>`_ and returns only the model's
reply. That makes it a like-for-like baseline you can compare against the
agentic path's answer.

The call reproduces ``local-serve-and-query-qwen.py``: an ``ollama.Client``
pointed at the local server, ``client.chat(model=..., messages=..., options=...)``,
and ``response["message"]["content"]`` as the answer. The whole Ollama
interaction lives inside :func:`_default_client_factory`, and
:func:`run_ollama_qwen` accepts a ``client_factory`` override, so tests exercise
the routing/fallback logic fully offline — no Ollama server or ``ollama`` package
required — mirroring the ``generator_factory`` seam in :mod:`core.azure.qwen_onnx`.

Any missing runtime, unreachable server, or error degrades to a benign
``"No comment."`` so the endpoint stays callable on a box without Ollama.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional

logger = logging.getLogger("apps.azure")

# Generation options mirror the demonstrated local-serve-and-query script:
# deterministic sampling, room to elaborate, and a wide context window.
OLLAMA_OPTIONS = {
    "temperature": 0.0,   # eliminate random sampling path bias
    "num_predict": 100,   # give the model room to elaborate
    "num_ctx": 8192,      # expand context to avoid aggressive clipping
}

# ``(host) -> client`` where ``client`` exposes ``.chat(model, messages, options)``.
ClientFactory = Callable[[str], Any]


DEFAULT_TIMEOUT_S = 120.0


class _RestClient:
    """Minimal stand-in for ``ollama.Client`` over Ollama's REST API.

    Used when the ``ollama`` package is not installed: ``POST /api/chat`` with
    ``stream: false`` is the same call the package makes, and images go as
    base64 strings, as the package encodes them.
    """

    def __init__(self, host: str, timeout: float = DEFAULT_TIMEOUT_S):
        self.host = host.rstrip("/")
        self.timeout = timeout

    def chat(self, model, messages, options=None):
        import base64  # noqa: PLC0415

        import requests  # noqa: PLC0415

        wire = []
        for msg in messages:
            msg = dict(msg)
            if msg.get("images"):
                msg["images"] = [
                    base64.b64encode(img).decode("ascii") if isinstance(img, (bytes, bytearray)) else img
                    for img in msg["images"]
                ]
            wire.append(msg)
        resp = requests.post(
            f"{self.host}/api/chat",
            json={"model": model, "messages": wire, "options": options or {}, "stream": False},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()


def _default_client_factory(host: str, timeout: float = DEFAULT_TIMEOUT_S) -> Any:
    """Build an Ollama client pointed at ``host``.

    Lazily imports ``ollama`` (an optional, opt-in dependency) so the module
    stays importable without it; without the package the REST client above
    makes the same call.
    """
    try:
        import ollama  # noqa: PLC0415
    except ImportError:
        return _RestClient(host, timeout)
    return ollama.Client(host=host, timeout=timeout)


def ollama_available(host: str, model: str, timeout: float = 2.0) -> bool:
    """True when the Ollama server at ``host`` answers quickly and serves ``model``."""
    if not host or not model:
        return False
    import requests  # noqa: PLC0415

    try:
        resp = requests.get(f"{host.rstrip('/')}/api/tags", timeout=timeout)
        resp.raise_for_status()
        names = {m.get("name") for m in resp.json().get("models", [])}
        names |= {m.get("model") for m in resp.json().get("models", [])}
    except Exception as exc:  # noqa: BLE001
        logger.info("Ollama not available at %s: %s", host, exc)
        return False
    return model in names


def run_ollama_qwen(
    host: str,
    model: str,
    query_text: str,
    image_bytes: Optional[bytes] = None,
    *,
    images: Optional[list] = None,
    options: Optional[dict] = None,
    timeout: float = DEFAULT_TIMEOUT_S,
    client_factory: Optional[ClientFactory] = None,
) -> str:
    """Answer ``query_text`` with a local Ollama ``qwen2.5vl:7b`` model.

    Sends the question (and ``image_bytes`` / ``images`` when supplied, as the
    demonstrated script does) to the model and returns only its reply. Degrades
    to ``"No comment."`` when the host/model is unset or the server call fails —
    keeping the endpoint safe to hit on a box where Ollama has not (yet) been
    provisioned. ``options`` overrides :data:`OLLAMA_OPTIONS` key by key.
    """
    if not host or not model:
        logger.info("Ollama baseline missing host/model; no comment")
        return "No comment."

    message: dict = {"role": "user", "content": query_text}
    all_images = ([image_bytes] if image_bytes else []) + list(images or [])
    if all_images:
        message["images"] = all_images

    try:
        client = (client_factory(host) if client_factory
                  else _default_client_factory(host, timeout))
        response = client.chat(
            model=model, messages=[message], options={**OLLAMA_OPTIONS, **(options or {})}
        )
        text = response["message"]["content"]
    except Exception as exc:  # noqa: BLE001
        logger.info("Ollama baseline inference failed: %s", exc)
        return "No comment."
    return (text or "").strip() or "No comment."
