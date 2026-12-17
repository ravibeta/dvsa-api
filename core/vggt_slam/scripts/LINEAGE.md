# Pipeline script lineage (scripts version `dvsa-6`)

Every script used by `/api/v1/videos/vggt-slam/`, where it came from, and what dvsa-api
changed. The machine-readable copy is `core/vggt_slam/lineage.py`; each job records the upstream
commits it ran with and any upstream drift (`lineage.drift`) in its `vggt_slam.json` manifest.

Hashes are SHA-256 of the origin file with line endings normalised to LF.

## Upstream repositories (downloaded at run time, never vendored)

| Name | Repository | Ref setting | License |
|---|---|---|---|
| `vggt` | <https://github.com/facebookresearch/vggt> | `DVSA_VGGT_REF` (default `main`) | VGGT License (commercial use permitted, except military; Acceptable Use Policy) |
| `semantic-vggt-slam` | <https://github.com/Nitai7846/semantic-vggt-slam> | `DVSA_SEMANTIC_VGGT_SLAM_REF` (default `main`) | Apache-2.0 |
| `vggt-slam` (engine `slam` only) | <https://github.com/MIT-SPARK/VGGT-SLAM> | `DVSA_VGGT_SLAM_REF` (default: pinned `35327ac28b7d193df9ccc39ba6346052bb6f1207`) | BSD-2-Clause |
| `salad` (engine `slam` only) | <https://github.com/Dominic101/salad> | `DVSA_SALAD_REF` (default: pinned `33ca9c0ca1e10cbb21efc0d6a5fcb6d45688e42d`) | GPL-3.0 |

`vggt-slam` and `salad` are pinned because `reconstruct_slam.py` patches their internals at run time.

Model weights are downloaded from Hugging Face: `DVSA_VGGT_CHECKPOINT` (default
`facebook/VGGT-1B-Commercial`, gated) and OpenAI CLIP `ViT-L/14` (MIT).

## Run straight from the upstream checkout

| Script | Origin |
|---|---|
| `lift_and_fuse.py` | `semantic-vggt-slam/scripts/lift_and_fuse.py`. Identical to the owner's tested copy at `d236757` (sha256 `db6ef540…5d49a`); called with `--voxel_size` from the request. |

## Vendored copies (`core/vggt_slam/scripts/`)

### `extract_dense_clip.py` (Apache-2.0, Nitai Shah)
Origin: [`scripts/extract_dense_clip.py@d236757`](https://github.com/Nitai7846/semantic-vggt-slam/blob/d2367570d99bd2990da5215bb83e8cb1c312aff7/scripts/extract_dense_clip.py), sha256 `617f56a625786925b4f1ae92dfe5981cc3eabb6ab2f4a35cff1bd0436e17e431`
1. `v.conv1` input is cast to the conv weight dtype instead of `float()`. With fp16 CLIP weights on CUDA the upstream line fails; this fix comes from the owner's tested copy.

### `query_and_visualize.py` (Apache-2.0, Nitai Shah)
Origin: [`scripts/query_and_visualize.py@d236757`](https://github.com/Nitai7846/semantic-vggt-slam/blob/d2367570d99bd2990da5215bb83e8cb1c312aff7/scripts/query_and_visualize.py), sha256 `1347f176c3f071470f211b72326dce3ed3ed8a5d2001b32bdea319be722eed4b`
1. `--voxel_size` replaces the hard-coded `VOXEL_SIZE`, which was 0.02 upstream and 0.004 in the owner's copy.
2. Frame numbers are parsed from the digits of the id. `float("frame_0001")` raised an error upstream, and the sort key put every frame last. The owner's copy fixed the first problem only.
3. Headless only: the Open3D viewer is replaced by `highlight.ply` and `result.json`.
4. The output folder name is the query with anything outside `[a-z0-9_-]` replaced, because queries come from API requests.
5. (dvsa-4) Optional `--frame_features`: `result.json` gains `frame_matches`, the top keyframes by the dot product of each whole-frame CLIP vector with the query's own text vector. The similarity is not inverted, because these vectors come from CLIP's image head, and no prompt wording is added. Without the flag the output is unchanged.

### `navigation_pipeline.py` (merged and pruned)
Origins:
- [`scripts/navigation/step_1_floor.py@d236757`](https://github.com/Nitai7846/semantic-vggt-slam/blob/d2367570d99bd2990da5215bb83e8cb1c312aff7/scripts/navigation/step_1_floor.py), sha256 `0ca65b8d50acf39cf521ce9497e0f47fba48f413d089f83554df131f3ada553c` (Apache-2.0)
- [`scripts/navigation/step_2_create_grid.py@d236757`](https://github.com/Nitai7846/semantic-vggt-slam/blob/d2367570d99bd2990da5215bb83e8cb1c312aff7/scripts/navigation/step_2_create_grid.py), sha256 `ed2042b183eb2f4299376d36148a842870f1e644ff98387452d31f7d763612b2` (Apache-2.0)
- the owner's `export_2d_maps.py` (VGGT-SLAM-2-semantic.docx), sha256 `880b090dd2af672ff8e4e22ecb8a97c5264e67e7d5c34320e292376184cb9247`

Not used: `step_3_a_star.py` (needs start and goal points), `step_4_3d_path.py` and `visual_navigation.py` (interactive Open3D viewers).

1. Step 1's RANSAC is unchanged, but the normal now points toward the first camera, so a positive height means above the ground. `--visualize` is removed.
2. **Fix:** the grid lies on the fitted floor plane instead of world X/Z. Step 2 assumed a Y-up indoor robot, which turned the drone grid into a 3×21 strip.
3. **Fix:** a single grid now has an explicit origin and a tri-state `occupancy` (-1 unknown, 0 free, 100 occupied). Previously `export_2d_maps` read step 2's `1 = traversable` as occupied, and ignored the `x_min`/`z_min` origin. `grid` keeps step 2's `1 = free` for step 3 compatibility.
4. A cell is occupied when any of its points is more than `--obstacle_height` (0.025) above the floor. It is free when it holds floor inliers and isn't occupied.
5. `--resolution` defaults to 2.5 × `--voxel_size`, the same ratio as upstream's 0.05 / 0.02.
6. The colour loop is vectorised, and the job writes `navigation.json`.
7. (dvsa-3) `exports/orthomosaic_2d.png` was painted from the fused voxels at the grid resolution, which gave 36×27 px for a 307 s flight. With `--pointclouds` it is painted from the dense per-keyframe points over the same floor extent at `k` pixels per grid cell (longest side about `--ortho_res`, default 600), so it stays aligned with `occupancy_map.png` scaled by `k`. When `cameras.json` exists, the flight path is drawn on it: a white line with a green start dot and a red end dot. The overlay and the ROS exports keep the grid resolution.

### `reconstruct_onepass.py` (engine `onepass`)
Origin: the owner's `export_vggt_to_semantic_slam.py`, sha256 `0d0cedd328a320946e3699d4e51d295a3e78e00e969d6c0b28389b1ea18e8d66`
1. `--keyframes`, `--pointclouds`, `--checkpoint` and `--conf_percentile` arguments replace the hard-coded values.
2. bfloat16 autocast runs on CUDA only (fp16 before Ampere).
3. Writes `reconstruction.json`.
4. `--precision bf16` is the default on CUDA: it keeps the aggregator in bfloat16 and drops the unused depth and track heads. With fp32 weights, 58 frames peaked at 9.4 GiB on an 8 GiB GPU, and Windows spilled into shared memory (400 s). In bf16 the pass takes 21 s at 5.5 GiB, with points within 0.12% of the fp32 run.
5. (dvsa-2) Writes `cameras.json`: each keyframe's camera centre in VGGT's world frame (`C = -R^T t` from the camera head's pose encoding).

### `occupancy_from_pointclouds.py`
Origin: the owner's `video_to_occupancy.py`, sha256 `29daf4c3b0949a837775534e7caf478d6ef3e7e84fa75d014facb931565c65a5`
1. It reads the engine's per-keyframe point clouds instead of running ffmpeg and a second VGGT pass. The mask is the same top-65% confidence selection.
2. Paths and thresholds are arguments, with the tested defaults.
3. The rasterising loop is vectorised with the same rule (the highest point paints the cell), and the job writes `occupancy.json`.

4. **Fix:** the plane normal now points toward the first camera, instead of following the `normal[2] >= 0` rule. In VGGT's camera frame +Z points at the ground, so the old rule made rooftops and trees negative: the elevation test flagged dips, and the orthomosaic painted the ground over the canopy. A normal anti-parallel to +Z is rotated 180° about X, which avoids the degenerate Rodrigues case.

5. (dvsa-2) Flight path: the camera centres from `cameras.json` go through the same ground alignment and pixel mapping as the points, and are drawn as a solid white line (green dot = first keyframe, red dot = last) on a copy of the orthomosaic, `orthomosaic_approx_trajectory.png`. `orthomosaic_approx.png` is unchanged.

6. **Fix (dvsa-5):** the image is now seen from above. The aligned frame has +Z towards the drone, so +Y runs up the page, but rows were filled in +Y order, which runs down the page. As a result, `orthomosaic_approx.png`, `occupancy_grid.png` and the flight path showed the ground seen from below, mirrored left to right. Found by matching video 2's image against the stitched `orthomosaic.jpg`: they matched only when one was flipped. Rows are now flipped, as `navigation_pipeline.py` already does for `orthomosaic_2d.png`. The occupancy stage gains the parameter `north_up`, so stored results are rebuilt on the next run.

Known caveat, kept as tested: `scene_aligned.ply` holds the cleaned cloud *before* plane alignment.

## dvsa-api scripts (no upstream)

### `frame_features.py` (dvsa-4)
Stage `frame_features` runs this script once per reconstruction. It reads only the keyframes. For each keyframe it saves:
- **A whole-frame vector.** A CLIP ViT-L/14 image vector (768 values, L2-normalised, float16) goes in `data/frame_features/frame_embeddings.npz`. The frame is letterboxed onto a square instead of CLIP's centre crop, which would drop the edges of a 16:9 frame.
- **Aerial tags.** Each frame is scored against the fixed vocabulary in `core/vggt_slam/aerial_tags.py` (92 tags in the form "an aerial photo of …"). The best 10 tags, with cosine score and softmax probability, go in `data/frame_features/frame_tags.json`.

A search matches its term against every frame's stored tags literally, ignoring case and simple plurals; the term is never rewritten. Every matching keyframe is returned as `tag_matches`, even when the term matches in only one frame.

## `reconstruct_slam.py` (engine `slam`, dvsa-6)
Origin: the driver loop of MIT-SPARK/VGGT-SLAM `main.py@35327ac` (BSD-2-Clause). Its `vggt_slam` package and
Dominic101/salad are imported from the pinned downloads; nothing in them is edited on disk.

The output is the same as `reconstruct_onepass.py` (`<frame>.npz`, `cameras.json`, `reconstruction.json`), so the
later stages are unchanged. The keyframes are cut into submaps of `submap_size` (16) new frames, and each submap
shares one frame with the previous one. Each submap is one VGGT pass, and the submaps are joined in VGGT-SLAM's
SL(4) pose graph (GTSAM). SALAD finds a frame in an earlier submap that looks like the same place (descriptor
distance below `lc_thres`, 0.95). If the check below passes, the two frames go through VGGT together, and the
result is added to the graph as a loop closure.

Changes, applied at run time:
1. Meta's VGGT and `DVSA_VGGT_CHECKPOINT` replace the `VGGT_SPARK` fork (CC-BY-NC-4.0) and the non-commercial
   `facebook/VGGT-1B` weights that `main.py` uses.
2. `solver.unproject_depth_map_to_point_map` returns camera-frame points (Meta's `depth_to_cam_coords_points`).
   The fork's function of that name returns camera-frame points; Meta's returns points in the submap's world frame,
   which the pose graph would transform a second time.
3. Loop check: the fork's `model(..., compute_similarity=True)` and `image_match_ratio` don't exist in Meta's
   VGGT. The two frames are checked with ORB features and a RANSAC fundamental matrix instead; `min_inliers` (40)
   inliers accept the loop.
4. The viser viewer, which binds 0.0.0.0:8080, is replaced by a no-op.
5. Keyframes come from the keyframes stage (up to `DVSA_VGGT_SLAM_MAX_FRAMES`, default 400, at 1.25 fps). VGGT-SLAM's
   optical-flow keyframe selection is not used.
6. The aggregator runs in bf16 under autocast, the track head is dropped, and outputs are cast to float32.
7. The SALAD checkpoint is downloaded from serizba/salad's v1.0.0 release into torch hub's checkpoint folder.
8. Loop guards. With VGGT-SLAM's own settings, video 1 accepted 16 of 19 loops and came out smeared: 60 path
   crossings, against 27 with loop closure off. Most loops were real revisits (372–1,142 ORB inliers), but the
   relative pose VGGT gives for the two frames was far from the map. Three guards, which the pipeline turns on:
   - `loop_sigma` 0.5: loop factors get 10× the odometry sigma (0.05), so a loop pulls the map less hard. Alone,
     this gave 54 crossings.
   - `loop_max_error` 50: before optimising, each loop's closing factor is scored against the current map, at the
     odometry sigma. Loops above the threshold are dropped. On video 1 the errors split into 0.1–16 and
     116–2,130, so the threshold sits in the gap. 3 of 16 loops were kept, and the smearing went away.
   - `max_depth_ratio` 1.5: a loop pair is rejected when one frame's median depth is more than 1.5× the other's.
     Video 1 flew at one height (ratios 1.00–1.02), so this gate never triggered there.

   With all three, video 1 gives 3 loops, 41 path crossings, and a map close to the no-loop one, with the repeated
   passes pulled slightly together. Path crossings over-count here, because a back-and-forth flight really does
   cross itself. Whole-image matching against the stitched orthomosaic stayed low for every run (9–37 matches;
   video 2, where the two images show the same map, gives 131), so neither number settles which map is better.

`reconstruction.json` also records the submaps, the loop candidates, every ORB check and the accepted loop closures.
