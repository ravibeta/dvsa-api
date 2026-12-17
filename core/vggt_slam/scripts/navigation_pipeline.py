#!/usr/bin/env python3
"""Floor plane -> 2D occupancy grid -> map exports, in one headless pass.

Lineage
-------
Merged and pruned from:
  * https://github.com/Nitai7846/semantic-vggt-slam/blob/d2367570d99bd2990da5215bb83e8cb1c312aff7/scripts/navigation/step_1_floor.py
    sha256 (LF) 0ca65b8d50acf39cf521ce9497e0f47fba48f413d089f83554df131f3ada553c (Apache-2.0, Nitai Shah)
  * https://github.com/Nitai7846/semantic-vggt-slam/blob/d2367570d99bd2990da5215bb83e8cb1c312aff7/scripts/navigation/step_2_create_grid.py
    sha256 (LF) ed2042b183eb2f4299376d36148a842870f1e644ff98387452d31f7d763612b2 (Apache-2.0, Nitai Shah)
  * owner's ``export_2d_maps.py`` (VGGT-SLAM-2-semantic.docx)
    sha256 (LF) 880b090dd2af672ff8e4e22ecb8a97c5264e67e7d5c34320e292376184cb9247
Not used: step_3_a_star.py (needs start/goal), step_4_3d_path.py and visual_navigation.py
(interactive Open3D viewers).
Version  : dvsa-2
Changes  :
  1. Step 1 RANSAC is unchanged, but the plane normal is oriented towards the first camera
     (VGGT's world origin) so a positive signed distance means "above the ground"; the
     ``--visualize`` Open3D window is removed.
  2. FIX: step 2 projected onto world X/Z, assuming a Y-up indoor robot. For nadir drone video
     the floor normal is ~Z (``0.9998z`` in the tested run), which collapsed the grid to 3x21.
     Cells are now laid out on two axes perpendicular to the fitted floor normal.
  3. FIX: export_2d_maps read step 2's ``1 = traversable`` grid as ``1 = occupied`` and ignored
     the stored ``x_min``/``z_min`` origin. There is now one grid with an explicit origin and a
     tri-state ``occupancy`` (-1 unknown, 0 free, 100 occupied, ROS convention); ``grid`` keeps
     step 2's ``1 = free`` meaning for step_3_a_star.py compatibility.
  4. Occupied = a cell holding any point more than ``--obstacle_height`` above the floor
     (default 0.025, the owner's tested value); free = a floor-inlier cell that is not occupied.
  5. ``--resolution`` defaults to ``2.5 x --voxel_size`` (upstream's 0.05 m at 0.02 m voxels) so
     a finer fused cloud gives a finer grid instead of a blocky one.
  6. The per-point colour loop is vectorised (the highest point of each cell paints it).
  7. Writes ``navigation.json`` for the job manifest.
  8. ``exports/orthomosaic_2d.png`` was painted from the fused voxels at the grid resolution
     (36x27 px for a 307 s flight), too small to read. With ``--pointclouds`` it is painted from
     the dense per-keyframe points over the same floor extent, ``k`` pixels per grid cell
     (longest side ~``--ortho_res``), so it stays aligned with ``occupancy_map.png`` (scaled by
     ``k``). When ``cameras.json`` is present the flight path is drawn on it (white line, green
     start dot, red end dot). The overlay and ROS exports keep the grid resolution.
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FREE, OCCUPIED, UNKNOWN = 0, 100, -1


def fit_floor(positions, colors, distance_threshold, iterations):
    """Step 1: RANSAC plane, normal oriented towards the world origin (first camera)."""
    import open3d as o3d  # noqa: PLC0415 - heavy; keeps helpers importable without it

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(positions.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(colors.astype(np.float64) / 255.0)
    plane_model, inliers = pcd.segment_plane(distance_threshold=distance_threshold,
                                             ransac_n=3, num_iterations=iterations)
    a, b, c, d = plane_model
    normal = np.array([a, b, c], dtype=np.float64)
    if d < 0:  # the camera (origin) must be on the positive side
        normal, d = -normal, -d
    norm = np.linalg.norm(normal)
    signed = (positions @ normal + d) / norm
    return np.array([*normal, d]), normal / norm, signed, np.asarray(inliers)


def plane_axes(unit_normal):
    """Two orthonormal in-plane axes; ``u`` follows world X where possible."""
    ref = np.array([1.0, 0.0, 0.0]) if abs(unit_normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = ref - unit_normal * (ref @ unit_normal)
    u /= np.linalg.norm(u)
    v = np.cross(unit_normal, u)
    return u, v


def build_grid(positions, heights, unit_normal, resolution, floor_tolerance, obstacle_height):
    """Step 2 (fixed): tri-state grid on the floor plane."""
    u_axis, v_axis = plane_axes(unit_normal)
    uv = np.stack([positions @ u_axis, positions @ v_axis], axis=1)
    origin = uv.min(axis=0)
    n_cols = int(np.ceil((uv[:, 0].max() - origin[0]) / resolution)) + 1
    n_rows = int(np.ceil((uv[:, 1].max() - origin[1]) / resolution)) + 1
    col = np.clip(np.floor((uv[:, 0] - origin[0]) / resolution).astype(int), 0, n_cols - 1)
    row = np.clip(np.floor((uv[:, 1] - origin[1]) / resolution).astype(int), 0, n_rows - 1)

    occupancy = np.full((n_rows, n_cols), UNKNOWN, dtype=np.int8)
    floor = np.abs(heights) <= floor_tolerance
    occupancy[row[floor], col[floor]] = FREE
    above = heights > obstacle_height
    occupancy[row[above], col[above]] = OCCUPIED
    return dict(occupancy=occupancy, origin=origin, row=row, col=col, n_rows=n_rows, n_cols=n_cols,
                u_axis=u_axis, v_axis=v_axis)


def top_point_per_cell(cell, height):
    order = np.argsort(height, kind="stable")
    rev = order[::-1]
    _, first = np.unique(cell[rev], return_index=True)
    return rev[first]


def detailed_ortho(pointcloud_dir, plane_model, grid, resolution, ortho_res, max_points=0):
    """Orthomosaic of the dense points over the grid's floor extent, ``k`` px per grid cell.

    Row 0 is the top of the map (max v), as in ``occupancy_map.png``. Returns
    ``{"image": RGB array, "scale": k, "keyframes": n drawn}``.
    """
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from occupancy_from_pointclouds import draw_trajectory, load_cameras, load_points  # noqa: PLC0415

    n_rows, n_cols = grid["n_rows"], grid["n_cols"]
    k = max(1, int(round(ortho_res / max(n_rows, n_cols))))
    cell = resolution / k
    rows, cols = n_rows * k, n_cols * k
    (u0, v0), u_axis, v_axis = grid["origin"], grid["u_axis"], grid["v_axis"]
    normal = np.asarray(plane_model[:3], dtype=np.float64)
    norm = np.linalg.norm(normal)

    def to_px(pts):
        x = (pts @ u_axis - u0) / cell
        y = rows - (pts @ v_axis - v0) / cell  # flip: row 0 = max v
        return x, y

    points, colors = load_points(pointcloud_dir, max_points)
    x, y = to_px(points)
    keep = (x >= 0) & (x < cols) & (y > 0) & (y <= rows)
    col = np.floor(x[keep]).astype(int)
    row = np.clip(np.ceil(y[keep]).astype(int) - 1, 0, rows - 1)
    height = (points[keep] @ normal + plane_model[3]) / norm
    image = np.full((rows, cols, 3), 205, dtype=np.uint8)  # gray = unobserved
    top = top_point_per_cell(row * cols + col, height)
    image[row[top], col[top]] = colors[keep][top]

    centers = load_cameras(pointcloud_dir)
    drawn = 0
    if centers is not None and len(centers):
        cx, cy = to_px(centers)
        image = draw_trajectory(image, np.stack([cx, cy], axis=1))
        drawn = int(len(centers))
    return {"image": image, "scale": k, "keyframes": drawn}


def main():
    p = argparse.ArgumentParser(description="Floor plane, occupancy grid and 2D map exports")
    p.add_argument("--fused", required=True, help="fused_semantic_pointcloud.npz")
    p.add_argument("--output_dir", required=True, help="data/navigation directory")
    p.add_argument("--voxel_size", type=float, default=0.02, help="Voxel size used by lift_and_fuse.py")
    p.add_argument("--resolution", type=float, default=None, help="Grid cell size (default 2.5 x voxel_size)")
    p.add_argument("--distance_threshold", type=float, default=0.02, help="RANSAC inlier distance")
    p.add_argument("--iterations", type=int, default=1000)
    p.add_argument("--floor_tolerance", type=float, default=0.05, help="|height| counted as floor")
    p.add_argument("--obstacle_height", type=float, default=0.025, help="Height counted as an obstacle")
    p.add_argument("--alpha", type=float, default=0.45, help="Opacity of the occupancy overlay")
    p.add_argument("--max_points", type=int, default=0,
                   help="With --pointclouds: keep at most this many points, evenly across keyframes (0 = all)")
    p.add_argument("--pointclouds", default=None,
                   help="Directory of per-keyframe <frame>.npz (+ cameras.json) for a detailed orthomosaic_2d.png")
    p.add_argument("--ortho_res", type=int, default=600, help="Approximate pixels along the longest side")
    args = p.parse_args()

    resolution = args.resolution or 2.5 * args.voxel_size
    exports = os.path.join(args.output_dir, "exports")
    os.makedirs(exports, exist_ok=True)

    data = np.load(args.fused)
    positions = data["positions"].astype(np.float64)
    colors = data["colors"].astype(np.uint8)
    print(f"[LOAD] {len(positions):,} voxels")

    # ── Step 1: floor plane ───────────────────────────────────────────────
    plane_model, unit_normal, heights, inliers = fit_floor(
        positions, colors, args.distance_threshold, args.iterations)
    print(f"[RANSAC] plane {plane_model.round(4).tolist()} inliers {len(inliers):,}/{len(positions):,}")
    np.savez(os.path.join(args.output_dir, "floor_plane.npz"), plane_model=plane_model,
             unit_normal=unit_normal, signed_distances=heights)

    # ── Step 2: occupancy grid ────────────────────────────────────────────
    g = build_grid(positions, heights, unit_normal, resolution, args.floor_tolerance, args.obstacle_height)
    occ, (u_min, v_min) = g["occupancy"], g["origin"]
    n_rows, n_cols = g["n_rows"], g["n_cols"]
    np.savez(os.path.join(args.output_dir, "occupancy_grid.npz"),
             grid=(occ == FREE).astype(np.uint8), occupancy=occ,
             origin=np.array([u_min, v_min], dtype=np.float32),
             x_min=np.float32(u_min), z_min=np.float32(v_min),  # step_3_a_star.py names
             resolution=np.float32(resolution), n_rows=np.int32(n_rows), n_cols=np.int32(n_cols),
             u_axis=g["u_axis"], v_axis=g["v_axis"], unit_normal=unit_normal)
    n_free, n_occ = int((occ == FREE).sum()), int((occ == OCCUPIED).sum())
    print(f"[GRID] {n_rows}x{n_cols} free={n_free:,} occupied={n_occ:,} res={resolution:g}")

    # Images: row 0 is the top of the map (max v), as in ROS map_server.
    occ_img = np.full((n_rows, n_cols), 205, dtype=np.uint8)
    occ_img[occ == FREE] = 255
    occ_img[occ == OCCUPIED] = 0
    occ_img = np.flipud(occ_img)

    fig, ax = plt.subplots(figsize=(12, 10))
    ax.imshow(occ_img, cmap="gray", vmin=0, vmax=255,
              extent=[u_min, u_min + n_cols * resolution, v_min, v_min + n_rows * resolution])
    ax.set_xlabel("u (floor axis)")
    ax.set_ylabel("v (floor axis)")
    ax.set_title(f"Occupancy grid (res={resolution:g}, free={n_free:,}, occupied={n_occ:,})")
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, "occupancy_grid.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # ── Exports: PNG, ROS PGM/YAML, RGB orthomosaic, overlay ──────────────
    cv2.imwrite(os.path.join(exports, "occupancy_map.png"), occ_img)
    cv2.imwrite(os.path.join(exports, "occupancy_map.pgm"), occ_img)
    with open(os.path.join(exports, "occupancy_map.yaml"), "w", encoding="utf-8") as f:
        f.write("image: occupancy_map.pgm\n")
        f.write(f"resolution: {resolution:.6f}\n")
        f.write(f"origin: [{u_min:.6f}, {v_min:.6f}, 0.0]\n")
        f.write("negate: 0\n")
        f.write("occupied_thresh: 0.65\n")
        f.write("free_thresh: 0.196\n")

    ortho = np.full((n_rows, n_cols, 3), 205, dtype=np.uint8)  # gray = unobserved
    top = top_point_per_cell(g["row"] * n_cols + g["col"], heights)
    ortho[g["row"][top], g["col"][top]] = colors[top]
    ortho_bgr = cv2.cvtColor(np.flipud(ortho), cv2.COLOR_RGB2BGR)
    detail = None
    if args.pointclouds:
        detail = detailed_ortho(args.pointclouds, plane_model, g, resolution, args.ortho_res, args.max_points)
    cv2.imwrite(os.path.join(exports, "orthomosaic_2d.png"),
                ortho_bgr if detail is None else cv2.cvtColor(detail["image"], cv2.COLOR_RGB2BGR))

    color_layer = ortho_bgr.copy()
    color_layer[occ_img == 0] = (0, 0, 255)     # red = occupied
    color_layer[occ_img == 255] = (0, 200, 0)   # green = free
    blended = cv2.addWeighted(color_layer, args.alpha, ortho_bgr, 1.0 - args.alpha, 0)
    cv2.imwrite(os.path.join(exports, "orthomosaic_occupancy_overlay.png"), blended)

    summary = dict(voxels=int(len(positions)), plane=[float(x) for x in plane_model],
                   plane_inliers=int(len(inliers)), height_range=[float(heights.min()), float(heights.max())],
                   grid=[int(n_rows), int(n_cols)], resolution=float(resolution),
                   free_cells=n_free, occupied_cells=n_occ, unknown_cells=int((occ == UNKNOWN).sum()))
    if detail is not None:
        summary.update(ortho_2d=list(detail["image"].shape[:2]), ortho_2d_scale=detail["scale"],
                       trajectory_keyframes=detail["keyframes"])
    with open(os.path.join(args.output_dir, "navigation.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    print(f"[SAVE] {args.output_dir}: floor_plane.npz, occupancy_grid.npz/.png, exports/")


if __name__ == "__main__":
    main()
