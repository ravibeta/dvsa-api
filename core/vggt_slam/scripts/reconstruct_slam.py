#!/usr/bin/env python3
"""VGGT-SLAM 2.0 reconstruction with SALAD loop closure -> per-keyframe point clouds.

Writes exactly what ``reconstruct_onepass.py`` writes (``<frame>.npz`` with ``pointcloud`` /
``mask`` / ``colors`` at 294x518, ``cameras.json``, ``reconstruction.json``), so every later stage
runs unchanged. Instead of one VGGT pass over all keyframes, the keyframes are cut into submaps
of ``--submap_size`` frames (one frame shared between neighbours); each submap is one VGGT pass,
and the submaps are joined in an SL(4) pose graph (GTSAM). When SALAD finds that a submap revisits
a place seen in an earlier one, the two frames are passed through VGGT together and the result is
added to the graph as a loop closure, which pulls the whole map back into line.

Lineage
-------
Origin   : MIT-SPARK/VGGT-SLAM (BSD-2) ``main.py`` driver loop; its ``vggt_slam`` package and
           Dominic101/salad (GPL-3.0) are imported from checkouts dvsa-api downloads at run time.
Version  : dvsa-6
Changes (made here at run time; the downloaded files are not edited):
  1. Meta's facebookresearch/vggt with the checkpoint from ``--checkpoint`` (default
     ``facebook/VGGT-1B-Commercial``) replaces MIT-SPARK/VGGT_SPARK (CC-BY-NC-4.0) and the
     non-commercial ``facebook/VGGT-1B`` weights ``main.py`` downloads.
  2. ``solver.unproject_depth_map_to_point_map`` returns camera-frame points (Meta's
     ``depth_to_cam_coords_points``). The fork's function of that name does; Meta's returns
     points in the submap's world frame, which the pose graph would then transform twice.
  3. Loop-closure check: VGGT_SPARK's ``model(..., compute_similarity=True)`` /
     ``image_match_ratio`` do not exist in Meta's VGGT. The two candidate frames are checked with
     ORB features + a RANSAC fundamental matrix instead; ``--min_inliers`` (default 40) inliers
     accept the loop.
  4. The viser viewer (binds 0.0.0.0:8080) is replaced by a no-op; nothing is displayed.
  5. Keyframes come from dvsa-api's keyframes stage; VGGT-SLAM's optical-flow keyframe selection
     is not used.
  6. bf16 aggregator under autocast, track head dropped (as ``reconstruct_onepass.py``), outputs
     cast to float32.
  7. The SALAD checkpoint is downloaded from serizba/salad's release into torch hub's checkpoint
     folder (where VGGT-SLAM's ``ImageRetrieval`` reads it).
  8. Loop guards (all off by default here; the pipeline turns them on): ``--loop_sigma`` loosens
     loop factors, ``--loop_max_error`` drops loops that disagree with the map before they are
     optimised, ``--max_depth_ratio`` rejects loop pairs taken at very different heights.
"""

import argparse
import glob
import json
import os
import sys
import types

import cv2
import numpy as np
import torch

TARGET_H, TARGET_W = 294, 518
ODOMETRY_SIGMA = 0.05  # VGGT-SLAM's PoseGraph inner/intra submap sigma
SALAD_URL = "https://github.com/serizba/salad/releases/download/v1.0.0/dino_salad.ckpt"


def orb_inliers(img_a: np.ndarray, img_b: np.ndarray, n_features: int = 2000):
    """(matches, RANSAC inliers) between two uint8 RGB images."""
    orb = cv2.ORB_create(nfeatures=n_features)
    ka, da = orb.detectAndCompute(cv2.cvtColor(img_a, cv2.COLOR_RGB2GRAY), None)
    kb, db = orb.detectAndCompute(cv2.cvtColor(img_b, cv2.COLOR_RGB2GRAY), None)
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return 0, 0
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.8 * p[1].distance]
    if len(good) < 8:
        return len(good), 0
    pa = np.float32([ka[m.queryIdx].pt for m in good])
    pb = np.float32([kb[m.trainIdx].pt for m in good])
    _, mask = cv2.findFundamentalMat(pa, pb, cv2.FM_RANSAC, 3.0, 0.99)
    return len(good), int(mask.sum()) if mask is not None else 0


def to_uint8(frame: torch.Tensor) -> np.ndarray:
    """(3, H, W) float tensor in [0, 1] -> (H, W, 3) uint8."""
    return (frame.detach().float().permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)


def camera_points(depth_map, extrinsics_cam, intrinsics_cam):
    """Change 2: per-frame camera-coordinate points (S, H, W, 3), as the pose graph expects."""
    from vggt.utils.geometry import depth_to_cam_coords_points

    depth_map = np.asarray(depth_map)
    if depth_map.ndim == 4:
        depth_map = depth_map[..., 0]
    return np.stack([depth_to_cam_coords_points(depth_map[i], np.asarray(intrinsics_cam[i]))
                     for i in range(depth_map.shape[0])])


class VggtRunner:
    """Calls Meta's VGGT the way VGGT-SLAM's solver calls its fork (changes 3 and 6)."""

    def __init__(self, model, min_inliers: int, max_depth_ratio: float = 0.0):
        self.model = model
        self.min_inliers = min_inliers
        self.max_depth_ratio = max_depth_ratio  # 0 = no height gate
        self.checks = []

    def __call__(self, images, compute_similarity: bool = False):
        if images.is_cuda:
            dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
            autocast = torch.amp.autocast("cuda", dtype=dtype)
        else:
            autocast = torch.amp.autocast("cpu", enabled=False)
        with torch.no_grad(), autocast:
            preds = self.model(images)
        preds = {k: (v.float() if isinstance(v, torch.Tensor) and v.is_floating_point() else v)
                 for k, v in preds.items()}
        if compute_similarity:
            matches, inliers = orb_inliers(to_uint8(images[0]), to_uint8(images[1]))
            ratio = depth_ratio(preds.get("depth"), preds.get("depth_conf"))
            accepted = inliers >= self.min_inliers
            if self.max_depth_ratio and ratio is not None and ratio > self.max_depth_ratio:
                accepted = False
            self.checks.append({"matches": matches, "inliers": inliers,
                                "depth_ratio": None if ratio is None else round(ratio, 3), "accepted": bool(accepted)})
            preds["image_match_ratio"] = 1.0 if accepted else 0.0  # VGGT-SLAM accepts >= 0.95
        return preds


def depth_ratio(depth, conf=None):
    """Fix 3: larger / smaller median depth of the two loop frames (1.0 = same height), or None."""
    if depth is None:
        return None
    d = depth.detach().float().reshape(2, -1).cpu().numpy()
    if conf is not None:
        c = conf.detach().float().reshape(2, -1).cpu().numpy()
        meds = [float(np.median(d[i][c[i] >= np.percentile(c[i], 50)])) for i in range(2)]
    else:
        meds = [float(np.median(d[i])) for i in range(2)]
    if min(meds) <= 0:
        return None
    return max(meds) / min(meds)


class LoopGuard:
    """Fixes 1 and 2 on VGGT-SLAM's pose graph.

    1. Factors that touch a loop-closure submap get ``loop_sigma`` instead of the odometry sigma
       (VGGT-SLAM uses 0.05 for both), so a loop pulls the map less hard.
    2. A loop whose closing factor disagrees with the current map (its error before optimisation
       exceeds ``max_error``) is removed before the graph is optimised. After optimisation the
       error is always small, because the graph bends to satisfy the loop. Errors are measured at the
       odometry sigma, so the threshold means the same whatever ``loop_sigma`` is.
    """

    def __init__(self, solver, loop_sigma: float = 0.0, max_error: float = 0.0):
        import gtsam

        self.solver, self.max_error = solver, max_error
        self.noise = gtsam.noiseModel.Diagonal.Sigmas(np.full(15, loop_sigma)) if loop_sigma else None
        # Errors are judged at VGGT-SLAM's odometry sigma (0.05), so max_error does not depend on loop_sigma.
        self.error_scale = (loop_sigma / ODOMETRY_SIGMA) ** 2 if loop_sigma else 1.0
        self.pending, self.log = [], []
        graph = solver.graph
        self._add = graph.add_between_factor
        graph.add_between_factor = self.add_between_factor

    def _lc_nodes(self):
        out = set()
        for sm in self.solver.map.get_submaps():
            if sm.get_lc_status():
                out.update((sm.get_id(), sm.get_id() + 1))
        return out

    def add_between_factor(self, key1, key2, relative_h, noise):
        lc = self._lc_nodes()
        touches = key1 in lc or key2 in lc
        index = self.solver.graph.graph.size()
        self._add(key1, key2, relative_h, self.noise if (touches and self.noise is not None) else noise)
        if key1 in lc and key2 not in lc and key1 - 1 in lc:  # lc frame 1 -> earlier submap: the closing factor
            self.pending.append({"index": index, "nodes": [int(key1), int(key2)]})

    def optimize(self):
        graph = self.solver.graph
        for loop in self.pending:
            err = float(graph.graph.at(loop["index"]).error(graph.values)) * self.error_scale
            loop["error_before"] = round(err, 3)
            loop["kept"] = not (self.max_error and err > self.max_error)
            if not loop["kept"]:
                graph.graph.remove(loop["index"])
        graph.optimize()
        for loop in self.pending:
            if loop["kept"]:
                loop["error_after"] = round(float(graph.graph.at(loop["index"]).error(graph.values))
                                            * self.error_scale, 3)
        self.log.extend(self.pending)
        self.pending = []


def install_shims():
    """Changes 2 and 4, applied before VGGT-SLAM's solver is imported."""
    viewer = types.ModuleType("vggt_slam.viewer")

    class Viewer:  # no-op stand-in for the viser viewer
        def __init__(self, *a, **k):
            pass

        def __getattr__(self, _name):
            return lambda *a, **k: None

    viewer.Viewer = Viewer
    sys.modules["vggt_slam.viewer"] = viewer
    import vggt_slam.solver as solver_mod

    solver_mod.unproject_depth_map_to_point_map = camera_points
    return solver_mod


def submap_chunks(paths, size: int, overlap: int = 1):
    """Groups of ``size + overlap`` frames; each starts with the previous group's last frame."""
    chunks, start = [], 0
    while start < len(paths):
        chunk = paths[start:start + size + overlap]
        if start and len(chunk) <= overlap:
            break
        chunks.append(chunk)
        start += size
    return chunks


def main():
    p = argparse.ArgumentParser(description="VGGT-SLAM 2.0 + SALAD loop closure -> per-keyframe .npz point clouds")
    p.add_argument("--keyframes", required=True)
    p.add_argument("--pointclouds", required=True)
    p.add_argument("--checkpoint", default="facebook/VGGT-1B-Commercial")
    p.add_argument("--conf_percentile", type=float, default=35.0,
                   help="Drop points below this confidence percentile of each submap (default 35)")
    p.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    p.add_argument("--submap_size", type=int, default=16, help="New frames per submap (VGGT-SLAM default 16)")
    p.add_argument("--lc_thres", type=float, default=0.95,
                   help="SALAD descriptor distance below which a frame is a loop candidate (VGGT-SLAM default)")
    p.add_argument("--max_loops", type=int, default=1, help="Loop closures per submap (0 disables loop closure)")
    p.add_argument("--min_inliers", type=int, default=40, help="ORB/RANSAC inliers that accept a loop")
    p.add_argument("--loop_sigma", type=float, default=0.0,
                   help="Noise sigma of loop-closure factors (0 = VGGT-SLAM's 0.05, same as odometry)")
    p.add_argument("--loop_max_error", type=float, default=0.0,
                   help="Remove a loop whose factor error against the map before optimisation exceeds this (0 = keep all)")
    p.add_argument("--max_depth_ratio", type=float, default=0.0,
                   help="Reject a loop when one frame's median depth is this many times the other's (0 = off)")
    args = p.parse_args()

    os.makedirs(args.pointclouds, exist_ok=True)
    image_paths = sorted(glob.glob(os.path.join(args.keyframes, "*.jpg")))
    if not image_paths:
        raise FileNotFoundError(f"No .jpg images found in {args.keyframes}")
    if not torch.cuda.is_available():
        raise RuntimeError("the slam engine needs a CUDA GPU (VGGT-SLAM's loop closure runs on cuda)")

    torch.hub.load_state_dict_from_url(SALAD_URL, map_location="cpu")  # change 7: cache the checkpoint
    solver_mod = install_shims()

    from vggt.models.vggt import VGGT

    model = VGGT.from_pretrained(args.checkpoint)
    model.track_head = None
    if args.precision == "bf16":
        model.aggregator = model.aggregator.to(torch.bfloat16)
    model = model.to("cuda").eval()
    runner = VggtRunner(model, args.min_inliers, args.max_depth_ratio)

    solver = solver_mod.Solver(init_conf_threshold=args.conf_percentile, lc_thres=args.lc_thres)
    guard = LoopGuard(solver, args.loop_sigma, args.loop_max_error)
    candidates = []
    find = solver.image_retrieval.find_loop_closures

    def find_and_log(*a, **k):
        loops = find(*a, **k)
        candidates.extend({"score": float(m.similarity_score), "query_submap": int(m.query_submap_id),
                           "query_frame": int(m.query_submap_frame), "match_submap": int(m.detected_submap_id),
                           "match_frame": int(m.detected_submap_frame)} for m in loops)
        return loops

    solver.image_retrieval.find_loop_closures = find_and_log

    chunks = submap_chunks(image_paths, args.submap_size)
    for i, chunk in enumerate(chunks):
        preds = solver.run_predictions(chunk, runner, args.max_loops, None, None)
        solver.add_points(preds)
        guard.optimize()
        kept = sum(1 for lp in guard.log if lp["kept"])
        print(f"submap {i + 1}/{len(chunks)}: {len(chunk)} frames, loops kept so far {kept}",
              flush=True)

    graph = solver.graph
    written, cameras = set(), []
    for submap in solver.map.ordered_submaps_by_key():
        if submap.get_lc_status():
            continue
        points, _ids, masks = submap.get_points_list_in_world_frame(graph)
        for idx, name in enumerate(submap.img_names):
            stem = os.path.splitext(os.path.basename(name))[0]
            if stem in written:
                continue  # the frame shared with the previous submap is written once
            written.add(stem)
            pts = points[idx].astype(np.float32)
            mask = masks[idx]
            rgb = submap.colors[idx]
            if pts.shape[:2] != (TARGET_H, TARGET_W):
                pts = cv2.resize(pts, (TARGET_W, TARGET_H), interpolation=cv2.INTER_NEAREST)
                mask = cv2.resize(mask.astype(np.uint8), (TARGET_W, TARGET_H),
                                  interpolation=cv2.INTER_NEAREST).astype(bool)
                rgb = cv2.resize(rgb, (TARGET_W, TARGET_H), interpolation=cv2.INTER_LINEAR)
            mask = mask & np.isfinite(pts).all(axis=-1)
            np.savez_compressed(os.path.join(args.pointclouds, f"{stem}.npz"),
                                pointcloud=pts, mask=mask.astype(bool), colors=rgb)
            h = graph.get_homography(submap.get_id() + idx)
            c = h @ np.array([0.0, 0.0, 0.0, 1.0])
            cameras.append({"frame": stem, "center": [float(v) for v in c[:3] / c[3]]})

    cameras.sort(key=lambda c: c["frame"])
    with open(os.path.join(args.pointclouds, "cameras.json"), "w", encoding="utf-8") as fh:
        json.dump({"frame": "vggt_slam_world (first camera)", "cameras": cameras}, fh, indent=1)

    summary = {"engine": "slam", "frames": len(written), "submaps": len(chunks),
               "submap_size": args.submap_size, "loop_candidates": len(candidates),
               "loop_closures": sum(1 for lp in guard.log if lp["kept"]), "loop_checks": runner.checks,
               "loop_factors": guard.log, "loop_sigma": args.loop_sigma, "loop_max_error": args.loop_max_error,
               "max_depth_ratio": args.max_depth_ratio,
               "candidates": candidates, "lc_thres": args.lc_thres, "min_inliers": args.min_inliers,
               "conf_percentile": args.conf_percentile, "checkpoint": args.checkpoint, "device": "cuda",
               "precision": args.precision,
               "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    with open(os.path.join(args.pointclouds, "reconstruction.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    print(f"Exported {len(written)} keyframe .npz files to {args.pointclouds}/ "
          f"({len(chunks)} submaps, {sum(1 for lp in guard.log if lp['kept'])} loop closures of {len(candidates)} candidates)")


if __name__ == "__main__":
    main()
