"""Sentence embeddings from a Hugging Face Hub model, run locally with onnxruntime.

The default ``BAAI/bge-small-en-v1.5`` (MIT, 384 dimensions) ships ``onnx/model.onnx`` and
``tokenizer.json`` on the Hub; both are downloaded once (with ``HF_TOKEN`` when set) into the
Hugging Face cache and run on CPU, so no hosted inference credits are needed. bge uses the
[CLS] vector, L2-normalised, and a fixed instruction in front of search queries.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import List, Optional, Sequence

from . import embed_model

logger = logging.getLogger("apps.azure")

QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
MAX_TOKENS = 512
BATCH = 32

_lock = threading.Lock()
_embedders: dict = {}


class Embedder:
    def __init__(self, repo: str):
        import numpy as np  # noqa: PLC0415
        import onnxruntime as ort  # noqa: PLC0415
        from huggingface_hub import hf_hub_download  # noqa: PLC0415
        from tokenizers import Tokenizer  # noqa: PLC0415

        token = os.environ.get("HF_TOKEN") or None
        model_path = hf_hub_download(repo, "onnx/model.onnx", token=token)
        tok_path = hf_hub_download(repo, "tokenizer.json", token=token)
        self.repo = repo
        self._np = np
        self.tokenizer = Tokenizer.from_file(tok_path)
        self.tokenizer.enable_truncation(MAX_TOKENS)
        self.tokenizer.enable_padding()
        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.session.get_inputs()}
        self.dim = int(self.session.get_outputs()[0].shape[-1])

    def encode(self, texts: Sequence[str]) -> List[List[float]]:
        np = self._np
        out: List[List[float]] = []
        for start in range(0, len(texts), BATCH):
            enc = self.tokenizer.encode_batch(list(texts[start:start + BATCH]))
            feed = {"input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                    "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64)}
            if "token_type_ids" in self.inputs:
                feed["token_type_ids"] = np.array([e.type_ids for e in enc], dtype=np.int64)
            hidden = self.session.run(None, feed)[0]          # (batch, tokens, dim)
            cls = hidden[:, 0, :]
            cls = cls / np.clip(np.linalg.norm(cls, axis=1, keepdims=True), 1e-12, None)
            out.extend(cls.astype(np.float32).tolist())
        return out


def embedder(repo: Optional[str] = None) -> Embedder:
    repo = repo or embed_model()
    with _lock:
        if repo not in _embedders:
            _embedders[repo] = Embedder(repo)
        return _embedders[repo]


def embed_documents(texts: Sequence[str]) -> List[List[float]]:
    return embedder().encode(texts)


def embed_queries(texts: Sequence[str]) -> List[List[float]]:
    return embedder().encode([QUERY_INSTRUCTION + t for t in texts])
