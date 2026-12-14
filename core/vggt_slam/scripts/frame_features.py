#!/usr/bin/env python3
"""Whole-frame CLIP vectors and aerial scene tags for every keyframe (``frame_features`` stage).

Writes into ``--output_dir``:

* ``frame_embeddings.npz``: ``frame_ids`` (N,), ``embeddings`` (N, 768) float16, L2-normalised
  CLIP ViT-L/14 image vectors, one per keyframe. A search scores a term against these with a
  plain dot product (``embeddings @ text``), the frame-level complement to the dense patch
  features of ``extract_dense_clip.py``.
* ``frame_tags.json``: the best ``TOP_K`` tags per keyframe from the fixed vocabulary in
  ``core/vggt_slam/aerial_tags.py``, each with its cosine ``score`` and softmax ``prob`` over the
  vocabulary.

The whole frame is letterboxed onto a square before CLIP's 224 px resize, instead of CLIP's
centre crop, which would drop about 40% of a 16:9 frame (the edges, where small objects pass).

Lineage
-------
Origin   : dvsa-api (no upstream). Uses OpenAI CLIP (MIT) the same way as extract_dense_clip.py.
Version  : dvsa-4
"""

import argparse
import glob
import json
import os
import re
import sys

import numpy as np
from PIL import Image

CLIP_INPUT = 224


def frame_id(path):
    return os.path.splitext(os.path.basename(path))[0]


def sort_key(path):
    digits = re.findall(r"\d+", frame_id(path))
    return (int(digits[-1]) if digits else sys.maxsize, frame_id(path))


def keyframe_paths(input_dir):
    paths = glob.glob(os.path.join(input_dir, "*.jpg")) + glob.glob(os.path.join(input_dir, "*.png"))
    return sorted(paths, key=sort_key)


def letterbox(img, size=CLIP_INPUT, fill=(0, 0, 0)):
    """The whole image, aspect kept, centred on a ``size`` x ``size`` canvas."""
    img = img.convert("RGB")
    scale = size / max(img.size)
    w, h = max(1, round(img.width * scale)), max(1, round(img.height * scale))
    canvas = Image.new("RGB", (size, size), fill)
    canvas.paste(img.resize((w, h), Image.BICUBIC), ((size - w) // 2, (size - h) // 2))
    return canvas


def load_clip(device):
    import clip
    import torch

    model, preprocess = clip.load("ViT-L/14", device=device)
    model.eval()
    return model, preprocess, torch


def image_embeddings(model, preprocess, torch, paths, device, batch=16):
    """(N, 768) float32 L2-normalised whole-frame vectors."""
    out = []
    with torch.no_grad():
        for i in range(0, len(paths), batch):
            x = torch.stack([preprocess(letterbox(Image.open(p))) for p in paths[i:i + batch]]).to(device)
            f = model.encode_image(x).float()
            out.append(torch.nn.functional.normalize(f, dim=-1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 768), np.float32)


def text_embeddings(model, torch, texts, device):
    import clip

    with torch.no_grad():
        f = model.encode_text(clip.tokenize(list(texts)).to(device)).float()
        return torch.nn.functional.normalize(f, dim=-1).cpu().numpy()


def top_tags(emb, tag_emb, tags, top_k, logit_scale=100.0):
    """Per frame: the ``top_k`` tags with cosine score and softmax probability over all tags."""
    sims = emb @ tag_emb.T
    z = logit_scale * (sims - sims.max(axis=1, keepdims=True))
    probs = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
    out = []
    for row, prow in zip(sims, probs):
        idx = np.argsort(-row)[:top_k]
        out.append([{"tag": tags[j], "score": round(float(row[j]), 4), "prob": round(float(prow[j]), 4)}
                    for j in idx])
    return out


def main():
    ap = argparse.ArgumentParser(description="Whole-frame CLIP vectors + aerial tags per keyframe")
    ap.add_argument("--input_dir", required=True, help="Keyframe images (.jpg/.png)")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--device", default=None, help="cuda / cpu (auto-detected)")
    args = ap.parse_args()

    from core.vggt_slam import aerial_tags  # dvsa-api root is on PYTHONPATH for this stage

    paths = keyframe_paths(args.input_dir)
    if not paths:
        sys.exit(f"no keyframes in {args.input_dir}")
    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, preprocess, torch = load_clip(device)
    emb = image_embeddings(model, preprocess, torch, paths, device)
    tag_emb = text_embeddings(model, torch, [aerial_tags.TEMPLATE.format(t) for t in aerial_tags.TAGS], device)
    tags = top_tags(emb, tag_emb, aerial_tags.TAGS, aerial_tags.TOP_K)

    os.makedirs(args.output_dir, exist_ok=True)
    ids = [frame_id(p) for p in paths]
    np.savez_compressed(os.path.join(args.output_dir, "frame_embeddings.npz"), frame_ids=np.array(ids),
                        embeddings=emb.astype(np.float16), model=np.array("ViT-L/14"))
    with open(os.path.join(args.output_dir, "frame_tags.json"), "w", encoding="utf-8") as fh:
        json.dump({"model": "ViT-L/14", "template": aerial_tags.TEMPLATE, "tags_version": aerial_tags.VERSION,
                   "top_k": aerial_tags.TOP_K, "frames": [{"frame": f, "tags": t} for f, t in zip(ids, tags)]},
                  fh, indent=1)
    print(f"[FRAMES] {len(ids)} whole-frame vectors, top {aerial_tags.TOP_K} of {len(aerial_tags.TAGS)} tags "
          f"each -> {args.output_dir}")
    for f, t in list(zip(ids, tags))[:3]:
        print(f"  {f}: " + ", ".join(x["tag"] for x in t[:5]))


if __name__ == "__main__":
    main()
