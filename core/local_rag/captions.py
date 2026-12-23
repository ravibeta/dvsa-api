"""Captions for a video's VGGT keyframes from the local vision model (``qwen2.5vl:7b``).

The local counterpart of the Azure AI Vision captions that Azure AI Search indexes. Captions are
stored next to ``frame_tags.json`` as ``frame_captions.json`` (``{"model", "prompt_version",
"frames": {"frame_0001": "...", ...}}``), saved every few frames, so an interrupted run resumes
and a re-index never captions a frame twice. Text a caption copies from the scene (signs) is
screened like any other retrieved text; a flagged caption is stored empty.
"""

from __future__ import annotations

import io
import json
import logging
import re
from typing import Callable, Dict, List, Optional

from core.azure import chat_guard, qwen_ollama

from . import caption_model, ollama_host

logger = logging.getLogger("apps.azure")

CAPTIONS = "data/frame_features/frame_captions.json"
PROMPT_VERSION = 1
PROMPT = ("This is one frame from an aerial drone video. In one or two sentences, describe what "
          "is visible: buildings and structures, roads and vehicles, water, vegetation, people and "
          "any distinctive landmark. Describe only what you see; do not guess place names and do "
          "not copy text from signs.")
MAX_SIDE = 768
SAVE_EVERY = 10


def _container(config):
    from core.azure import blob as azure_blob  # noqa: PLC0415

    return azure_blob.service_client(config).get_container_client(config.input_container)


def keyframe_ids(manifest: Dict) -> List[str]:
    files = ((manifest.get("stages") or {}).get("keyframes") or {}).get("files") or []
    ids = [re.sub(r"\.jpg$", "", f.rsplit("/", 1)[-1]) for f in files if f.endswith(".jpg")]
    return sorted(ids)


def load(config, prefix: str) -> Dict:
    try:
        blob = _container(config).get_blob_client(f"{prefix}/{CAPTIONS}")
        if blob.exists():
            data = json.loads(blob.download_blob().readall())
            if data.get("model") == caption_model() and data.get("prompt_version") == PROMPT_VERSION:
                return data
    except Exception as exc:  # noqa: BLE001
        logger.info("local rag: stored captions unreadable: %s", type(exc).__name__)
    return {"model": caption_model(), "prompt_version": PROMPT_VERSION, "frames": {}}


def _save(config, prefix: str, data: Dict) -> None:
    from azure.storage.blob import ContentSettings  # noqa: PLC0415

    _container(config).get_blob_client(f"{prefix}/{CAPTIONS}").upload_blob(
        json.dumps(data, indent=1).encode("utf-8"), overwrite=True,
        content_settings=ContentSettings(content_type="application/json"))


def _shrink(data: bytes) -> bytes:
    from PIL import Image  # noqa: PLC0415

    img = Image.open(io.BytesIO(data)).convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    out = io.BytesIO()
    img.save(out, "JPEG", quality=85)
    return out.getvalue()


def caption_frame(image: bytes) -> str:
    text = qwen_ollama.run_ollama_qwen(
        ollama_host(), caption_model(), PROMPT, images=[_shrink(image)],
        options={"num_predict": 120, "num_ctx": 4096}, timeout=180)
    text = chat_guard.clean_text(text)
    if not text or text == "No comment.":
        return ""
    if chat_guard.screen_text(text, "keyframe_caption") is None:
        return ""
    return chat_guard.clean_answer(text) or ""


def caption_keyframes(config, prefix: str, manifest: Dict,
                      progress: Optional[Callable[[int, int], None]] = None,
                      captioner: Callable[[bytes], str] = caption_frame) -> Dict[str, str]:
    """``{frame_id: caption}`` for every keyframe, captioning only the ones not stored yet."""
    data = load(config, prefix)
    frames: Dict[str, str] = data["frames"]
    ids = keyframe_ids(manifest)
    todo = [f for f in ids if f not in frames]
    container = _container(config)
    for done, frame in enumerate(todo, start=1):
        try:
            image = container.get_blob_client(f"{prefix}/data/keyframes/{frame}.jpg").download_blob().readall()
            frames[frame] = captioner(image)
        except Exception as exc:  # noqa: BLE001 - one bad frame never stops the run
            logger.info("local rag: caption failed for %s: %s", frame, type(exc).__name__)
            continue
        if progress:
            progress(len(ids) - len(todo) + done, len(ids))
        if done % SAVE_EVERY == 0:
            _save(config, prefix, data)
    if todo:
        _save(config, prefix, data)
    return {f: frames.get(f, "") for f in ids}
