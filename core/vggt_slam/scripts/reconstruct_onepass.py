#!/usr/bin/env python3
"""One-pass VGGT reconstruction -> per-keyframe point clouds for semantic-vggt-slam.

Lineage
-------
Origin   : owner's ``export_vggt_to_semantic_slam.py`` (tested with VGGT-1B, see
           VGGT-SLAM-2-semantic.docx), sha256 (LF) 0d0cedd328a320946e3699d4e51d295a3e78e00e969d6c0b28389b1ea18e8d66
Version  : dvsa-2
Changes  :
  1. Hard-coded ``data/keyframes`` / ``data/pointclouds`` and ``facebook/VGGT-1B`` became
     ``--keyframes`` / ``--pointclouds`` / ``--checkpoint`` (default: the commercial checkpoint).
  2. ``--conf_percentile`` exposes the hard-coded 35 (keep the top 65% most confident points).
  3. bfloat16 autocast only on CUDA (fp16 before Ampere); CPU runs without autocast.
  4. Writes ``reconstruction.json`` (frame count, shapes, threshold) for the job manifest.
  5. ``--precision bf16`` (default, CUDA only): the aggregator transformer (most of the 1B
     parameters) is kept in bfloat16 and the unused depth/track heads are dropped. With fp32
     weights 58 frames peaked at 9.4 GiB on an 8 GiB GPU; Windows spilled into shared memory and
     the pass took 400 s. bf16: 5.5 GiB, 21 s; points within 0.12% (median) of the fp32 run,
     99.3% identical confidence mask. The heads stay fp32 (upstream runs them with autocast off).
  6. Writes ``cameras.json``: each keyframe's camera centre in VGGT's world frame (the first
     camera), from the camera head's pose encoding (``C = -R^T t``). The occupancy stage draws it
     as the flight path over the orthomosaic.

The ``vggt`` package is Meta's facebookresearch/vggt, imported from the checkout dvsa-api
downloads at run time (never vendored). Weights come from Hugging Face; a gated checkpoint
such as ``facebook/VGGT-1B-Commercial`` uses the ``HF_TOKEN`` environment variable.
"""

import argparse
import glob
import json
import os

import cv2
import numpy as np
import torch

# Target resolution expected by semantic-vggt-slam (Height=294, Width=518)
TARGET_H, TARGET_W = 294, 518


def camera_centers(extrinsic):
    """Camera centres in world coordinates from (N, 3, 4) camera-from-world extrinsics: C = -R^T t."""
    R, t = extrinsic[:, :3, :3], extrinsic[:, :3, 3]
    return -np.einsum("nji,nj->ni", R, t)


def main():
    p = argparse.ArgumentParser(description="One-pass VGGT -> per-keyframe .npz point clouds")
    p.add_argument("--keyframes", required=True, help="Directory of keyframe .jpg images")
    p.add_argument("--pointclouds", required=True, help="Output directory for <frame>.npz files")
    p.add_argument("--checkpoint", default="facebook/VGGT-1B-Commercial", help="Hugging Face model id")
    p.add_argument("--conf_percentile", type=float, default=35.0,
                   help="Drop points below this confidence percentile (default 35)")
    p.add_argument("--precision", choices=("bf16", "fp32"), default="bf16",
                   help="Aggregator weight precision on CUDA (default bf16; fp32 needs >8 GiB for ~60 frames)")
    args = p.parse_args()

    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    os.makedirs(args.pointclouds, exist_ok=True)
    image_paths = sorted(glob.glob(os.path.join(args.keyframes, "*.jpg")))
    if not image_paths:
        raise FileNotFoundError(f"No .jpg images found in {args.keyframes}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = VGGT.from_pretrained(args.checkpoint)
    model.depth_head = None  # only world_points / world_points_conf are used
    model.track_head = None
    if device == "cuda" and args.precision == "bf16":
        model.aggregator = model.aggregator.to(torch.bfloat16)
    model = model.to(device).eval()

    # Load and preprocess images using VGGT's standard pipeline
    images = load_and_preprocess_images(image_paths).to(device)

    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        autocast = torch.amp.autocast("cuda", dtype=dtype)
    else:
        autocast = torch.amp.autocast("cpu", enabled=False)
    with torch.no_grad(), autocast:
        predictions = model(images)

    pts_all = predictions["world_points"].squeeze(0).float().cpu().numpy()       # (N, H, W, 3)
    conf_all = predictions["world_points_conf"].squeeze(0).float().cpu().numpy() # (N, H, W)
    imgs_all = images.permute(0, 2, 3, 1).cpu().numpy()                          # (N, H, W, 3)

    extrinsic, _ = pose_encoding_to_extri_intri(predictions["pose_enc"].float(), images.shape[-2:],
                                                build_intrinsics=False)
    centers = camera_centers(extrinsic.squeeze(0).cpu().numpy())

    conf_thresh = float(np.percentile(conf_all, args.conf_percentile))

    for idx, img_path in enumerate(image_paths):
        stem = os.path.splitext(os.path.basename(img_path))[0]

        pts = pts_all[idx]
        conf = conf_all[idx]
        rgb = (imgs_all[idx] * 255).clip(0, 255).astype(np.uint8)

        # Resize arrays to (294, 518) to match semantic-vggt-slam's CLIP patch grid
        if pts.shape[0] != TARGET_H or pts.shape[1] != TARGET_W:
            pts = cv2.resize(pts, (TARGET_W, TARGET_H), interpolation=cv2.INTER_NEAREST)
            conf = cv2.resize(conf, (TARGET_W, TARGET_H), interpolation=cv2.INTER_NEAREST)
            rgb = cv2.resize(rgb, (TARGET_W, TARGET_H), interpolation=cv2.INTER_LINEAR)

        valid_mask = (conf > conf_thresh) & np.isfinite(pts).all(axis=-1)

        np.savez_compressed(
            os.path.join(args.pointclouds, f"{stem}.npz"),
            pointcloud=pts.astype(np.float32),
            mask=valid_mask.astype(bool),
            colors=rgb,
        )

    cameras = [{"frame": os.path.splitext(os.path.basename(pth))[0], "center": [float(v) for v in c]}
               for pth, c in zip(image_paths, centers)]
    with open(os.path.join(args.pointclouds, "cameras.json"), "w", encoding="utf-8") as fh:
        json.dump({"frame": "vggt_world (first camera)", "cameras": cameras}, fh, indent=1)

    summary = {"frames": len(image_paths), "model_resolution": list(pts_all.shape[1:3]),
               "conf_threshold": conf_thresh, "checkpoint": args.checkpoint, "device": device,
               "precision": args.precision if device == "cuda" else "fp32"}
    if device == "cuda":
        summary["peak_vram_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    with open(os.path.join(args.pointclouds, "reconstruction.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    print(f"Exported {len(image_paths)} keyframe .npz files to {args.pointclouds}/")


if __name__ == "__main__":
    main()
