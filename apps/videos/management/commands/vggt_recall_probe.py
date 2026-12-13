"""Read-only recall probe: how would each frame-scoring method rank a term on one video?

    python manage.py vggt_recall_probe --account 5 --video 2 --query "triangular parking garage"

It downloads a video's stored keyframes, dense CLIP patch features and (when the
``frame_features`` stage exists) whole-frame vectors and tags into a local folder, then prints
the top keyframes under each method:

  (a) patch     the 3D search's own 2D scoring: the best (sign-inverted) patch similarity per frame,
                and whether the frame would pass its heatmap gate (top 20% and >= 4 connected patches)
  (b) frame     whole-frame CLIP vector . the term's text vector (what /vggt-slam returns as
                ``frame_matches``)
  (c) prompted  whole-frame vector . "an aerial photo of <term>", fused with (a) by mean z-score.
                Prompt wording is an experiment here only; the endpoint never rewrites a term.
  (d) tags      keyframes whose stored aerial tags match the term (``tag_matches``)

Nothing is written to storage, the manifest or the database. ``--save_dir`` copies the top
keyframes to a local folder so they can be checked by eye. Needs the VGGT runtime (torch, clip).
"""

from __future__ import annotations

import os
import re
import shutil
import tempfile
from typing import Dict, List, Optional

import numpy as np
from django.core.management.base import BaseCommand, CommandError

PROMPT = "an aerial photo of {}"
N_PATCHES_H, N_PATCHES_W = 21, 37


# --------------------------------------------------------------------------- scoring (pure)
def largest_connected_region(sim_map: np.ndarray, top_frac: float = 0.15) -> int:
    """As in query_and_visualize.py: size of the largest blob of the frame's top 15% patches."""
    from scipy.ndimage import label  # noqa: PLC0415

    lbl, n = label(sim_map >= np.percentile(sim_map, (1 - top_frac) * 100))
    return max((int(np.sum(lbl == i)) for i in range(1, n + 1)), default=0)


def patch_scores(features: Dict[str, np.ndarray], text: np.ndarray) -> Dict[str, Dict[str, float]]:
    """Per frame: the best inverted patch similarity and the heatmap gate of the 3D search."""
    out = {}
    for fid, feats in features.items():
        flat = feats.reshape(-1, feats.shape[-1]).astype(np.float32)
        flat /= np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-8)
        sm = (-(flat @ text)).reshape(N_PATCHES_H, N_PATCHES_W)
        out[fid] = {"score": float(sm.max()), "connected": largest_connected_region(sm)}
    if out:
        ft = np.percentile([v["score"] for v in out.values()], 80)
        for v in out.values():
            v["heatmap"] = bool(v["score"] >= ft and v["connected"] >= 4)
    return out


def frame_scores(frame_ids: List[str], emb: np.ndarray, text: np.ndarray) -> Dict[str, float]:
    s = emb.astype(np.float32) @ text.astype(np.float32)
    return {f: float(v) for f, v in zip(frame_ids, s)}


def zscore(scores: Dict[str, float]) -> Dict[str, float]:
    v = np.array(list(scores.values()), np.float64)
    sd = v.std() or 1.0
    return {k: float((x - v.mean()) / sd) for k, x in scores.items()}


def fuse(*score_maps: Dict[str, float]) -> Dict[str, float]:
    """Mean z-score over the frames every map scored."""
    common = set.intersection(*(set(m) for m in score_maps)) if score_maps else set()
    zs = [zscore({k: m[k] for k in common}) for m in score_maps]
    return {k: float(np.mean([z[k] for z in zs])) for k in common}


def ranked(scores: Dict[str, float], top: int) -> List[tuple]:
    return sorted(scores.items(), key=lambda kv: -kv[1])[:top]


def frame_time(frame_id: str, interval: Optional[float]) -> Optional[float]:
    digits = re.findall(r"\d+", frame_id)
    return round((int(digits[-1]) - 1) * float(interval), 1) if digits and interval else None


# -------------------------------------------------------------------------------- command
class Command(BaseCommand):
    help = "Read-only: rank one video's keyframes for a term under four scoring methods (no writes)."

    def add_arguments(self, parser):
        parser.add_argument("--account", required=True)
        parser.add_argument("--video", required=True, type=int)
        parser.add_argument("--query", required=True, action="append", help="repeat for several terms")
        parser.add_argument("--top", type=int, default=8)
        parser.add_argument("--work_dir", default=None, help="local download folder (kept for reuse)")
        parser.add_argument("--save_dir", default=None, help="copy each method's top keyframes here")

    def handle(self, *args, **opts):
        from apps.videos import vggt_slam  # noqa: PLC0415
        from core.vggt_slam import aerial_tags  # noqa: PLC0415

        acct, vid = str(opts["account"]), opts["video"]
        config = vggt_slam.AzureEnvironmentConfig.from_settings()
        manifest = vggt_slam.load_manifest(config, acct, vid)
        stages = manifest.get("stages") or {}
        for need in ("keyframes", "clip_features"):
            if (stages.get(need) or {}).get("status") != vggt_slam.COMPLETED:
                raise CommandError(f"stage {need} is not completed for account {acct} video {vid}")
        prefix = vggt_slam.blob_prefix(acct, vid)
        work = opts["work_dir"] or os.path.join(tempfile.gettempdir(), "dvsa-vggt-probe", f"{acct}-{vid}")
        wanted = ["keyframes", "clip_features"]
        has_ff = (stages.get("frame_features") or {}).get("status") == vggt_slam.COMPLETED
        if has_ff:
            wanted.append("frame_features")
        for name in wanted:  # read-only: downloads into the local folder, never uploads
            vggt_slam._download_files(config, prefix, work, stages[name].get("files") or [])
        interval = (stages["keyframes"].get("summary") or {}).get("interval_s")
        self.stdout.write(f"video {vid}: {len(stages['keyframes'].get('files') or [])} keyframes, "
                          f"{interval} s apart; whole-frame vectors {'stored' if has_ff else 'computed locally'}")

        import torch  # noqa: PLC0415

        from core.vggt_slam import lineage  # noqa: PLC0415

        ff = _load_frame_features_script(lineage.script_path("frame_features.py"))
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, preprocess, torch = ff.load_clip(device)

        kf_dir = os.path.join(work, "data", "keyframes")
        paths = ff.keyframe_paths(kf_dir)
        ids = [ff.frame_id(p) for p in paths]
        if has_ff:
            data = np.load(os.path.join(work, *vggt_slam.FRAME_EMBEDDINGS.split("/")))
            ids, emb = [str(x) for x in data["frame_ids"]], data["embeddings"]
        else:
            emb = ff.image_embeddings(model, preprocess, torch, paths, device)
        patches = {}
        for fid in ids:
            pt = os.path.join(work, "data", "clip_features", f"{fid}_clip.pt")
            if os.path.isfile(pt):
                patches[fid] = torch.load(pt, map_location="cpu", weights_only=False).float().numpy()
        tags = vggt_slam._read_blob_json(config, f"{prefix}/{vggt_slam.FRAME_TAGS}") if has_ff else None

        for term in opts["query"]:
            raw, prompted = ff.text_embeddings(model, torch, [term, PROMPT.format(term)], device)
            a = patch_scores(patches, raw)
            b = frame_scores(ids, emb, raw)
            c_only = frame_scores(ids, emb, prompted)
            c = fuse({k: v["score"] for k, v in a.items()}, c_only)
            d = aerial_tags.match_frames(term, tags)
            self._report(term, a, b, c, c_only, d, interval, opts["top"])
            if opts["save_dir"]:
                self._save(term, kf_dir, opts["save_dir"], {"a": ranked({k: v["score"] for k, v in a.items()}, 3),
                                                            "b": ranked(b, 3), "c": ranked(c, 3),
                                                            "d": [(m["frame"], 0) for m in d[:3]]})

    def _report(self, term, a, b, c, c_only, d, interval, top):
        w = self.stdout.write
        t = lambda f: frame_time(f, interval)  # noqa: E731
        w(f"\n=== {term!r} ===")
        w("(a) patch: best inverted patch similarity  [H = would get a heatmap]")
        for i, (f, s) in enumerate(ranked({k: v["score"] for k, v in a.items()}, top), 1):
            w(f"   {i:2d}. {f} ≈{t(f)} s  {s:.4f}  {'H' if a[f]['heatmap'] else ' '} connected={a[f]['connected']}")
        w("(b) frame: whole-frame vector · term")
        for i, (f, s) in enumerate(ranked(b, top), 1):
            w(f"   {i:2d}. {f} ≈{t(f)} s  {s:.4f}")
        w(f"(c) prompted: whole-frame vector · '{PROMPT.format(term)}', fused with (a) by mean z-score")
        for i, (f, s) in enumerate(ranked(c, top), 1):
            w(f"   {i:2d}. {f} ≈{t(f)} s  z={s:+.2f}  (prompted cos {c_only.get(f, float('nan')):.4f})")
        w("(d) tags: stored aerial tags matching the term")
        if not d:
            w("    none")
        for m in d[:top]:
            w(f"    {m['frame']} ≈{t(m['frame'])} s  tag '{m['tag']}' rank {m['rank']}  p={m['prob']}")
        tops = [set(f for f, _ in ranked({k: v["score"] for k, v in a.items()}, top)), set(f for f, _ in ranked(b, top)),
                set(f for f, _ in ranked(c, top)), set(m["frame"] for m in d[:top])]
        votes: Dict[str, int] = {}
        for s in tops:
            for f in s:
                votes[f] = votes.get(f, 0) + 1
        agree = sorted((f for f, n in votes.items() if n >= 2), key=lambda f: (-votes[f], f))
        w("in the top of 2+ methods: " + (", ".join(f"{f} ({votes[f]})" for f in agree) or "none"))

    def _save(self, term, kf_dir, save_dir, tops):
        out = os.path.join(save_dir, re.sub(r"[^a-z0-9_-]+", "_", term.lower()).strip("_") or "query")
        os.makedirs(out, exist_ok=True)
        for method, items in tops.items():
            for rank, (fid, _) in enumerate(items, 1):
                src = os.path.join(kf_dir, f"{fid}.jpg")
                if os.path.isfile(src):
                    shutil.copyfile(src, os.path.join(out, f"{method}{rank}_{fid}.jpg"))
        self.stdout.write(f"top keyframes copied to {out}")


def _load_frame_features_script(path):
    import importlib.util  # noqa: PLC0415

    spec = importlib.util.spec_from_file_location("frame_features", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
