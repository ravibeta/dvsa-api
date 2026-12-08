#!/usr/bin/env python3
"""Approximate 2D orthomosaic + occupancy grid from per-keyframe VGGT point clouds.

Lineage
-------
Origin   : owner's ``video_to_occupancy.py`` (VGGT-SLAM-2-semantic.docx), sha256 (LF)
           29daf4c3b0949a837775534e7caf478d6ef3e7e84fa75d014facb931565c65a5
Version  : dvsa-1
Changes  :
  1. Step 1 (ffmpeg) and the VGGT forward pass are removed: the points, colours and confidence
     mask are read from the ``<frame>.npz`` files written by the reconstruction engine
     (``reconstruct_onepass.py`` today), so the model runs once per job and any future engine
     (VGGT-SLAM) feeds the same stage. The mask is the same top-65%-confidence selection.
  2. Hard-coded ``../frames`` / ``../output`` paths became ``--pointclouds`` / ``--output``;
     ``grid_res`` and ``obstacle_height`` are arguments with the tested defaults.
  3. The per-point Python rasterisation loop is vectorised; it keeps the same rule (the highest
     point of each cell paints the orthomosaic; per-cell min/max Z) and the same outputs.
  4. Writes ``occupancy.json`` (grid size, plane, cell counts) for the job manifest.
  5. FIX: the plane normal is oriented towards the first camera (VGGT's world origin) instead of
     ``normal[2] >= 0``. In VGGT's camera frame +Z points at the ground, so the old rule made
     rooftops/trees negative: the elevation test flagged dips and the orthomosaic painted ground
     over canopy. Elevated points are now positive, as the thresholds and painting order assume.
     A normal anti-parallel to +Z (the usual nadir case) is rotated by 180 degrees about X instead
     of going through the degenerate Rodrigues formula.

Kept as tested (known caveat, see LINEAGE.md): ``scene_aligned.ply`` holds the outlier-cleaned
cloud *before* the plane alignment.
"""

import argparse
import glob
import json
import os

import cv2
import numpy as np


def load_points(pointcloud_dir):
    points, colors = [], []
    for path in sorted(glob.glob(os.path.join(pointcloud_dir, "*.npz"))):
        data = np.load(path)
        mask = data["mask"].astype(bool)
        points.append(data["pointcloud"][mask].reshape(-1, 3))
        colors.append(data["colors"][mask].reshape(-1, 3))
    if not points:
        raise FileNotFoundError(f"No .npz point clouds in {pointcloud_dir}")
    return np.concatenate(points).astype(np.float64), np.concatenate(colors).astype(np.uint8)


def top_point_per_cell(cell, z):
    """Index of the highest point in every occupied cell (the last one painted bottom-to-top)."""
    order = np.argsort(z, kind="stable")
    rev = order[::-1]
    _, first = np.unique(cell[rev], return_index=True)
    return rev[first]


def align_to_ground(points, plane_model):
    """Rotate/shift so the RANSAC ground plane is Z = 0 and points above it have Z > 0."""
    a, b, c, d = plane_model
    normal = np.array([a, b, c])
    if d < 0:  # Ensure normal points upward toward the drone (the camera is at the origin)
        normal, d = -normal, -d
    norm = np.linalg.norm(normal)
    normal, d = normal / norm, d / norm

    # Rotate point cloud so ground plane is flat on XY (Z = 0)
    z_axis = np.array([0.0, 0.0, 1.0])
    v = np.cross(normal, z_axis)
    s = np.linalg.norm(v)
    c_ang = np.dot(normal, z_axis)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    if c_ang < -1 + 1e-9:  # normal == -Z: rotate 180 degrees about X
        R = np.diag([1.0, -1.0, -1.0])
    else:
        R = np.eye(3) + vx + vx @ vx * ((1 - c_ang) / (s**2 + 1e-8))

    aligned_pts = points @ R.T
    aligned_pts[:, 2] += d  # Shift ground elevation to Z = 0
    return aligned_pts


def main():
    p = argparse.ArgumentParser(description="Orthomosaic + occupancy grid from VGGT point clouds")
    p.add_argument("--pointclouds", required=True, help="Directory of <frame>.npz point clouds")
    p.add_argument("--output", required=True, help="Output directory")
    p.add_argument("--grid_res", type=int, default=600, help="Pixels along the longest axis")
    p.add_argument("--obstacle_height", type=float, default=0.025,
                   help="Elevation / height-variance threshold in normalised scene units")
    args = p.parse_args()
    os.makedirs(args.output, exist_ok=True)
    import open3d as o3d  # noqa: PLC0415 - heavy; keeps helpers importable without it

    points, colors = load_points(args.pointclouds)

    # Clean outliers and align dominant ground plane to Z=0 using RANSAC
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors / 255.0)
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)

    plane_model, inliers = pcd.segment_plane(distance_threshold=0.015, ransac_n=3, num_iterations=1000)
    aligned_pts = align_to_ground(np.asarray(pcd.points), plane_model)
    aligned_cols = (np.asarray(pcd.colors) * 255).astype(np.uint8)

    o3d.io.write_point_cloud(os.path.join(args.output, "scene_aligned.ply"), pcd)

    # Project to 2D Top-Down Orthomosaic & Occupancy Grid
    min_xy = np.percentile(aligned_pts[:, :2], 1, axis=0)
    max_xy = np.percentile(aligned_pts[:, :2], 99, axis=0)
    span = np.max(max_xy - min_xy)
    cell_size = span / args.grid_res

    W = int(np.ceil((max_xy[0] - min_xy[0]) / cell_size)) + 1
    H = int(np.ceil((max_xy[1] - min_xy[1]) / cell_size)) + 1

    gx = np.clip(((aligned_pts[:, 0] - min_xy[0]) / cell_size).astype(int), 0, W - 1)
    gy = np.clip(((aligned_pts[:, 1] - min_xy[1]) / cell_size).astype(int), 0, H - 1)
    z = aligned_pts[:, 2]
    cell = gy * W + gx

    # Highest point of each cell paints the top-down orthomosaic (bottom-to-top painting)
    ortho_rgb = np.zeros((H, W, 3), dtype=np.uint8)
    top = top_point_per_cell(cell, z)
    ortho_rgb[gy[top], gx[top]] = aligned_cols[top]

    max_z = np.full(H * W, -np.inf)
    min_z = np.full(H * W, np.inf)
    np.maximum.at(max_z, cell, z)
    np.minimum.at(min_z, cell, z)
    max_z, min_z = max_z.reshape(H, W), min_z.reshape(H, W)

    # Classify cells: 127 = Unknown, 255 = Free (flat ground), 0 = Occupied (elevated)
    occ_grid = np.full((H, W), 127, dtype=np.uint8)
    observed = max_z > -np.inf
    is_occupied = observed & ((max_z > args.obstacle_height) | ((max_z - min_z) > args.obstacle_height))
    is_free = observed & (~is_occupied)
    occ_grid[is_free] = 255
    occ_grid[is_occupied] = 0

    # Morphological cleanup to fill tiny single-pixel pinholes
    kernel = np.ones((3, 3), np.uint8)
    occ_grid = cv2.morphologyEx(occ_grid, cv2.MORPH_CLOSE, kernel)

    cv2.imwrite(os.path.join(args.output, "orthomosaic_approx.png"), cv2.cvtColor(ortho_rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(args.output, "occupancy_grid.png"), occ_grid)

    summary = {"points": int(len(aligned_pts)), "plane": [float(x) for x in plane_model],
               "plane_inliers": int(len(inliers)), "grid": [H, W], "cell_size": float(cell_size),
               "free_cells": int((occ_grid == 255).sum()), "occupied_cells": int((occ_grid == 0).sum()),
               "unknown_cells": int((occ_grid == 127).sum())}
    with open(os.path.join(args.output, "occupancy.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    print("Done! Saved orthomosaic_approx.png and occupancy_grid.png")


if __name__ == "__main__":
    main()
