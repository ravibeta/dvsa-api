"""Local stand-in for the Azure retrieval team when Azure AI Search / Foundry are unreachable.

What Azure does for chat, done with local parts:

=================================  ============================================================
Azure                              Local
=================================  ============================================================
Vision captions per frame          ``qwen2.5vl:7b`` (Ollama) captions each VGGT keyframe
                                   (:mod:`.captions`), cached next to ``frame_tags.json``
Azure OpenAI embeddings            ``BAAI/bge-small-en-v1.5`` from the Hugging Face Hub, run on
                                   CPU with onnxruntime (:mod:`.embed`)
Azure AI Search vector index       pgvector (:mod:`.store`), one row per keyframe
Knowledge agent query planning     ``qwen2.5:7b-instruct`` writes 1-3 search queries
Foundry consolidation agent        ``qwen2.5:7b-instruct`` narrates the retrieved keyframes and the
                                   3D map answer with the same preamble (:mod:`.answer`)
=================================  ============================================================

It is only used from the branch of the chat that already answers without Azure (search
unreachable); the Azure path is unchanged. Everything degrades to that branch's existing
3D-map answer when a local part is missing.
"""

from __future__ import annotations

from typing import Any

from django.conf import settings


def setting(name: str, default: Any) -> Any:
    value = getattr(settings, name, default)
    return default if value in (None, "") else value


def flag(name: str, default: str) -> bool:
    return str(setting(name, default)).strip().lower() in ("1", "true", "yes", "on")


def enabled() -> bool:
    """On when switched on and a pgvector URL is configured."""
    return flag("DVSA_LOCAL_RAG", "true") and bool(setting("DVSA_PGVECTOR_URL", ""))


def chat_model() -> str:
    return str(setting("DVSA_LOCAL_RAG_CHAT_MODEL", "qwen2.5:7b-instruct"))


def caption_model() -> str:
    return str(setting("DVSA_LOCAL_RAG_CAPTION_MODEL", "qwen2.5vl:7b"))


def embed_model() -> str:
    return str(setting("DVSA_LOCAL_RAG_EMBED_MODEL", "BAAI/bge-small-en-v1.5"))


def ollama_host() -> str:
    return str(setting("DVSA_OLLAMA_HOST", "http://localhost:8848"))
