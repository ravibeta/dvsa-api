"""/videos/vggt-slam/: keyframes, lineage, stage planning, checkpoint resume, view (no GPU/Azure)."""

import ast
import importlib.util
import json
import os
import pathlib
from unittest import mock

import numpy as np
import pytest
from django.test import override_settings
from rest_framework.test import APIClient

from apps.videos import vggt_slam
from core.vggt_slam import aerial_tags, keyframes, lineage

SCRIPTS = pathlib.Path(lineage.SCRIPTS_DIR)


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), SCRIPTS / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------- keyframes
class TestKeyframes:
    def test_interval_stretches_to_cap_frames(self):
        assert keyframes.sampling_interval(43.0, 1.25, 60) == pytest.approx(0.8)
        assert keyframes.sampling_interval(600.0, 1.25, 60) == pytest.approx(10.0)
        with pytest.raises(ValueError):
            keyframes.sampling_interval(10, 0, 60)

    def test_extract_names_and_count(self, tmp_path):
        cv2 = pytest.importorskip("cv2")
        video = str(tmp_path / "v.avi")
        writer = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48))
        for i in range(40):  # 4 s at 10 fps
            writer.write(np.full((48, 64, 3), i * 5, dtype=np.uint8))
        writer.release()
        out = tmp_path / "kf"
        summary = keyframes.extract_keyframes(video, str(out), fps=1.25, max_frames=60)
        names = sorted(os.listdir(out))
        assert names[0] == "frame_0001.jpg" and len(names) == summary["frames"] == 5  # t=0,0.8,..,3.2
        assert keyframes.extract_keyframes(video, str(tmp_path / "cap"), fps=10, max_frames=3)["frames"] == 3

    def test_bad_video(self, tmp_path):
        pytest.importorskip("cv2")
        with pytest.raises(ValueError):
            keyframes.extract_keyframes(str(tmp_path / "missing.mp4"), str(tmp_path / "kf"))


# ------------------------------------------------------------------------------ lineage
class TestLineage:
    def test_every_vendored_script_documents_its_origins(self):
        for script, origins in lineage.VENDORED.items():
            text = (SCRIPTS / script).read_text(encoding="utf-8")
            for origin in origins:
                assert origin["sha256"] in text and origin["commit"] in text, (script, origin["path"])
        md = (SCRIPTS / "LINEAGE.md").read_text(encoding="utf-8")
        for script in lineage.VENDORED:
            assert f"`{script}`" in md
        assert (SCRIPTS / "LICENSE-semantic-vggt-slam").read_text(encoding="utf-8").lstrip().startswith("Apache")

    def test_drift_detects_changed_and_missing(self, tmp_path):
        root = tmp_path / "semantic"
        nav = root / "scripts" / "navigation"
        nav.mkdir(parents=True)
        (root / "scripts" / "extract_dense_clip.py").write_text("changed upstream\n")
        out = lineage.drift({"semantic-vggt-slam": str(root)})
        status = {(d["script"], d["origin"]): d["status"] for d in out}
        assert status[("extract_dense_clip.py", "scripts/extract_dense_clip.py")] == "changed"
        assert status[("navigation_pipeline.py", "scripts/navigation/step_1_floor.py")] == "missing"
        assert lineage.drift({}) == []

    def test_sha_ignores_line_endings(self, tmp_path):
        a, b = tmp_path / "a", tmp_path / "b"
        a.write_bytes(b"x\r\ny\r\n")
        b.write_bytes(b"x\ny\n")
        assert lineage.file_sha256(str(a)) == lineage.file_sha256(str(b))


# ------------------------------------------------------------------------ script helpers
def test_query_slug_matches_script_and_blocks_traversal():
    tree = ast.parse((SCRIPTS / "query_and_visualize.py").read_text(encoding="utf-8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "query_slug")
    ns = {"re": __import__("re")}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "slug", "exec"), ns)
    for q in ("railway track", "../../etc/passwd", "Car / Truck", "  ", "Ünïcode road"):
        assert ns["query_slug"](q) == vggt_slam.query_slug(q)
        assert "/" not in vggt_slam.query_slug(q) and ".." not in vggt_slam.query_slug(q)
    assert vggt_slam.query_slug("Railway Track") == "railway_track"


class TestNavigationPipeline:
    @pytest.fixture
    def nav(self):
        pytest.importorskip("matplotlib")
        return _load_script("navigation_pipeline.py")

    def test_grid_lies_on_the_floor_plane(self, nav):
        # Nadir scene in VGGT's camera frame: ground ~ z = 0.55 (normal ~ +Z), a box rising toward the camera.
        rng = np.random.default_rng(0)
        ground = np.c_[rng.uniform(-1, 1, 4000), rng.uniform(-0.5, 0.5, 4000), np.full(4000, 0.55)]
        box = np.c_[rng.uniform(0.2, 0.4, 300), rng.uniform(-0.1, 0.1, 300), rng.uniform(0.40, 0.50, 300)]
        pts = np.vstack([ground, box])
        normal = np.array([0.0, 0.0, -1.0])            # oriented towards the camera at the origin
        heights = pts @ normal + 0.55
        g = nav.build_grid(pts, heights, normal, resolution=0.05, floor_tolerance=0.01, obstacle_height=0.025)
        occ = g["occupancy"]
        # Upstream step 2 would project on X/Z and collapse the Z-constant ground into one row.
        assert min(occ.shape) > 15
        assert (occ == nav.FREE).sum() > (occ == nav.OCCUPIED).sum() > 0
        box_cells = occ[g["row"][4000:], g["col"][4000:]]
        assert (box_cells == nav.OCCUPIED).all()

    def test_plane_axes_orthonormal(self, nav):
        n = np.array([0.0143, 0.0131, -0.9998])
        n /= np.linalg.norm(n)
        u, v = nav.plane_axes(n)
        for a, b in ((u, v), (u, n), (v, n)):
            assert abs(a @ b) < 1e-9
        assert np.linalg.norm(u) == pytest.approx(1) and np.linalg.norm(v) == pytest.approx(1)

    def test_detailed_orthomosaic_is_aligned_with_the_grid_and_shows_the_path(self, nav, tmp_path):
        # Flat ground at z = 0.55 (camera frame, normal towards the camera) with one red patch.
        rng = np.random.default_rng(1)
        n = 60000
        pts = np.c_[rng.uniform(-1, 1, n), rng.uniform(-0.5, 0.5, n), np.full(n, 0.55)]
        colors = np.full((n, 3), 90, dtype=np.uint8)
        patch = (pts[:, 0] > 0.5) & (pts[:, 0] < 0.7) & (pts[:, 1] > 0.1) & (pts[:, 1] < 0.3)
        colors[patch] = (200, 0, 0)
        np.savez(tmp_path / "frame_0001.npz", pointcloud=pts.reshape(1, -1, 3), colors=colors.reshape(1, -1, 3),
                 mask=np.ones((1, n), dtype=bool))
        cams = [[-0.8, 0.0, 0.0], [0.0, 0.0, 0.0], [0.8, 0.0, 0.0]]
        (tmp_path / "cameras.json").write_text(json.dumps({"cameras": [{"frame": f"frame_{i:04d}", "center": c}
                                                                     for i, c in enumerate(cams, 1)]}))
        plane = np.array([0.0, 0.0, -1.0, 0.55])
        normal = plane[:3]
        heights = pts @ normal + 0.55
        g = nav.build_grid(pts, heights, normal, resolution=0.05, floor_tolerance=0.01, obstacle_height=0.025)
        out = nav.detailed_ortho(str(tmp_path), plane, g, 0.05, ortho_res=600)
        img, k = out["image"], out["scale"]
        # k pixels per grid cell: same extent as occupancy_map.png, longest side ~600 px
        assert img.shape[:2] == (g["n_rows"] * k, g["n_cols"] * k)
        assert 500 <= max(img.shape[:2]) <= 700 and k > 1
        assert out["keyframes"] == 3
        # the red patch lands where the grid puts it (row 0 = max v, as in occupancy_map.png)
        cell = 0.05 / k
        u0, v0 = g["origin"]
        centre = np.array([0.6, 0.2, 0.55])
        x = int((centre @ g["u_axis"] - u0) / cell)
        y = int(img.shape[0] - (centre @ g["v_axis"] - v0) / cell)
        window = img[y - 6:y + 7, x - 6:x + 7].reshape(-1, 3)
        painted = window[(window != 205).any(axis=1)]
        assert len(painted) and (painted == (200, 0, 0)).all(axis=1).mean() > 0.9
        # white flight path, green start dot, red end dot
        white = (img == 255).all(axis=2)
        assert white.sum() > 200
        assert ((img[..., 1] == 200) & (img[..., 0] == 0)).any()
        assert ((img[..., 0] == 220) & (img[..., 1] == 0)).any()

    def test_highest_point_paints_cell(self, nav):
        cell = np.array([0, 0, 1, 1, 1])
        height = np.array([0.1, 0.3, 0.2, 0.9, 0.5])
        assert sorted(nav.top_point_per_cell(cell, height).tolist()) == [1, 3]


def test_load_points_cap_keeps_every_keyframe(tmp_path):
    occ = _load_script("occupancy_from_pointclouds.py")
    for i in range(4):
        pts = np.full((10, 10, 3), float(i), np.float32)
        np.savez(tmp_path / f"frame_{i:04d}.npz", pointcloud=pts, mask=np.ones((10, 10), bool),
                 colors=np.zeros((10, 10, 3), np.uint8))
    allp, _ = occ.load_points(str(tmp_path))
    capped, cols = occ.load_points(str(tmp_path), max_points=100)
    assert len(allp) == 400 and len(capped) == len(cols) == 100
    assert sorted(set(capped[:, 0])) == [0.0, 1.0, 2.0, 3.0]  # every keyframe still contributes


@pytest.mark.parametrize("plane", [[0.0, 0.0, 1.0, -0.55], [0.0, 0.0, -1.0, 0.55],          # RANSAC sign either way
                                   [-0.0143, -0.0131, 0.9998, -0.5505]])                  # the tested run's plane
def test_occupancy_alignment_puts_elevated_points_above_ground(plane):
    occ = _load_script("occupancy_from_pointclouds.py")
    ground = np.array([[0.1, 0.2, 0.55], [-0.3, 0.1, 0.55], [0.2, -0.2, 0.55]])
    roof = np.array([[0.0, 0.0, 0.45]])     # 0.1 closer to the camera (VGGT +Z points at the ground)
    a, b, c, d = plane
    n = np.linalg.norm([a, b, c])
    ground[:, 2] = -(a * ground[:, 0] + b * ground[:, 1] + d) / c   # put the ground exactly on the plane
    roof[:, 2] = -(a * roof[:, 0] + b * roof[:, 1] + d) / c - 0.1 * n / abs(c)
    out = occ.align_to_ground(np.vstack([ground, roof]), np.array(plane))
    assert np.allclose(out[:3, 2], 0, atol=1e-4)   # the original Rodrigues term adds ~1e-8 / s^2
    assert out[3, 2] == pytest.approx(0.1, rel=0.05)


def test_occupancy_vectorised_rule_matches_original_loop():
    occ = _load_script("occupancy_from_pointclouds.py")
    rng = np.random.default_rng(1)
    cell, z = rng.integers(0, 50, 2000), rng.normal(size=2000)
    expected = {}
    for idx in np.argsort(z):         # the original bottom-to-top painting loop
        expected[int(cell[idx])] = int(idx)
    got = {int(cell[i]): int(i) for i in occ.top_point_per_cell(cell, z)}
    assert got == expected


def test_camera_centres_from_extrinsics():
    rec = _load_script("reconstruct_onepass.py")
    rng = np.random.default_rng(2)
    centres = rng.normal(size=(5, 3))
    ext = []
    for c in centres:                                  # random rotation, t = -R C (camera-from-world)
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        ext.append(np.c_[q, -q @ c])
    assert np.allclose(rec.camera_centers(np.array(ext)), centres)


@pytest.mark.parametrize("plane", [[0.0, 0.0, 1.0, -0.55], [0.0, 0.0, -1.0, 0.55]])
def test_flight_path_lands_on_the_ground_point_below_each_camera(plane):
    occ = _load_script("occupancy_from_pointclouds.py")
    # Nadir flight in VGGT's frame (+Z towards the ground at z = 0.55); cameras at z = 0, ground below them.
    cams = np.array([[-0.4, -0.2, 0.0], [0.0, 0.1, 0.02], [0.4, 0.3, -0.01]])
    below = cams.copy()
    below[:, 2] = 0.55
    rng = np.random.default_rng(3)
    ground = np.c_[rng.uniform(-1, 1, 500), rng.uniform(-1, 1, 500), np.full(500, 0.55)]
    aligned = occ.align_to_ground(ground, np.array(plane))
    min_xy, cell = aligned[:, :2].min(axis=0), 0.01
    H = 300
    px = occ.camera_pixels(cams, np.array(plane), min_xy, cell, H)
    uv = (occ.align_to_ground(below, np.array(plane))[:, :2] - min_xy) / cell
    assert np.allclose(px, np.c_[uv[:, 0], H - uv[:, 1]])
    # the path's pixel falls in the very cell the ground point below the camera paints
    col, row = occ.ground_cells(occ.align_to_ground(below, np.array(plane))[:, :2], min_xy, cell, 300, H)
    assert np.array_equal(np.floor(px).astype(int), np.c_[col, row])
    assert occ.align_to_ground(cams, np.array(plane))[:, 2].min() > 0.5   # cameras are above the ground


def test_orthomosaic_is_seen_from_above_not_mirrored():
    # +Z points at the drone, so from above +X is right and +Y is up: east of a point is to its
    # right, north of it is higher up the image (a smaller row). Video 2's image matched the
    # stitched orthomosaic only when flipped before this fix.
    occ = _load_script("occupancy_from_pointclouds.py")
    xy = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])           # origin, east, north
    col, row = occ.ground_cells(xy, np.array([0.0, 0.0]), 0.1, 11, 11)
    assert col[1] > col[0] and row[1] == row[0]                   # east: right, same row
    assert row[2] < row[0] and col[2] == col[0]                   # north: up the image
    # a counter-clockwise loop in the world stays counter-clockwise on screen (y flipped back)
    loop = np.array([[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]])
    c, r = occ.ground_cells(loop, np.array([0.0, 0.0]), 0.1, 11, 11)
    x, y = c.astype(float), -r.astype(float)
    assert 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) > 0


def test_draw_trajectory_white_line_and_coloured_ends():
    occ = _load_script("occupancy_from_pointclouds.py")
    ortho = np.zeros((600, 600, 3), np.uint8)
    out = occ.draw_trajectory(ortho, np.array([[50.0, 300.0], [300.0, 300.0], [550.0, 300.0]]))
    assert ortho.max() == 0                             # the plain orthomosaic is untouched
    assert tuple(out[300, 175]) == (255, 255, 255) and tuple(out[300, 425]) == (255, 255, 255)
    assert tuple(out[300, 50]) == (0, 200, 0)           # start: green
    assert tuple(out[300, 550]) == (220, 0, 0)          # end: red
    assert out[100, 300].max() == 0


# ------------------------------------------------------------------------- stage plan
class TestPlan:
    def opts(self, **kw):
        return {"engine": "onepass", "checkpoint": "facebook/VGGT-1B-Commercial", "fps": 1.25,
                "max_frames": 60, "voxel_size": 0.02, "precision": "bf16", **kw}

    def fps(self, stages):
        return {s["name"]: s["fingerprint"] for s in stages}

    def test_order_and_layout(self):
        stages = vggt_slam.plan(self.opts(), ["railway track"])
        assert [s["name"] for s in stages] == ["keyframes", "corners", "reconstruct", "occupancy", "clip_features",
                                               "frame_features", "fuse", "navigation", "query:railway_track"]
        corners = stages[1]
        assert corners["deps"] == [] and corners["outputs"] == []  # stored in the shared corners/ folder
        assert corners["params"] == {"fps": 2.0, "width": 640}
        ff = stages[5]
        assert ff["deps"] == ["keyframes"] and ff["outputs"] == ["data/frame_features"]
        assert ff["params"] == {"model": "ViT-L/14", "tags": aerial_tags.VERSION, "letterbox": True}
        assert stages[-1]["deps"] == ["keyframes", "reconstruct", "clip_features", "fuse", "frame_features"]
        assert stages[-1]["outputs"] == ["output/railway_track"]
        assert stages[0]["outputs"] == ["data/keyframes"]

    def test_voxel_size_reruns_only_fusion_onwards(self):
        a = self.fps(vggt_slam.plan(self.opts(), ["car"]))
        b = self.fps(vggt_slam.plan(self.opts(voxel_size=0.004), ["car"]))
        changed = {k for k in a if a[k] != b[k]}
        assert changed == {"fuse", "navigation", "query:car"}
        nav = next(s for s in vggt_slam.plan(self.opts(voxel_size=0.004), []) if s["name"] == "navigation")
        assert nav["params"] == {"voxel_size": 0.004, "resolution": 0.01, "ortho_res": 600, "trajectory": True}
        assert nav["deps"] == ["fuse", "reconstruct"]  # the detailed orthomosaic_2d.png reads the point clouds

    def test_precision_change_reruns_reconstruction_onwards(self):
        a = self.fps(vggt_slam.plan(self.opts(), []))
        b = self.fps(vggt_slam.plan(self.opts(precision="fp32"), []))
        assert {k for k in a if a[k] != b[k]} == {"reconstruct", "occupancy", "fuse", "navigation"}

    def test_checkpoint_change_keeps_keyframes_and_clip(self):
        a = self.fps(vggt_slam.plan(self.opts(), []))
        b = self.fps(vggt_slam.plan(self.opts(checkpoint="other/model"), []))
        assert {k for k in a if a[k] != b[k]} == {"reconstruct", "occupancy", "fuse", "navigation"}

    def test_pending(self):
        stages = vggt_slam.plan(self.opts(), [])
        manifest = {"stages": {s["name"]: {"status": "completed", "fingerprint": s["fingerprint"]}
                               for s in stages}}
        assert vggt_slam.pending_stages(manifest, stages) == []
        assert vggt_slam.pending_stages(manifest, vggt_slam.plan(self.opts(), ["tree"])) == ["query:tree"]


# --------------------------------------------------------------------------- job runs
class FakeBlob:
    def __init__(self, store, name):
        self.store, self.name = store, name

    def exists(self):
        return self.name in self.store

    def upload_blob(self, data, overwrite=True, content_settings=None):
        self.store[self.name] = data.read() if hasattr(data, "read") else data

    def download_blob(self, **kw):
        data = self.store[self.name]
        return mock.Mock(readall=lambda: data, readinto=lambda fh: fh.write(data))


class FakeContainer:
    def __init__(self):
        self.store = {}

    def get_blob_client(self, name):
        return FakeBlob(self.store, name)


STAGE_FILES = {
    "keyframes": ["data/keyframes/frame_0001.jpg"],
    "reconstruct_onepass.py": ["data/pointclouds/frame_0001.npz"],
    "occupancy_from_pointclouds.py": ["output/orthomosaic_approx.png", "output/orthomosaic_approx_trajectory.png",
                                      "output/occupancy_grid.png", "output/scene_aligned.ply",
                                      "output/occupancy.json"],
    "extract_dense_clip.py": ["data/clip_features/frame_0001_clip.pt"],
    "frame_features.py": ["data/frame_features/frame_embeddings.npz", "data/frame_features/frame_tags.json"],
    "lift_and_fuse.py": ["data/fused_semantic_pointcloud.npz"],
    "navigation_pipeline.py": ["data/navigation/occupancy_grid.npz", "data/navigation/navigation.json"],
}


@pytest.fixture
def job(monkeypatch, tmp_path):
    """Run jobs against an in-memory container with fake stage scripts; records what ran."""
    container = FakeContainer()
    calls = []
    fail_on = set()
    work_root = tmp_path / "work"

    def write(work_dir, rels):
        for rel in rels:
            path = os.path.join(work_dir, *rel.split("/"))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"rel": rel}))

    def fake_run_script(script, args, *, cwd, pythonpath):
        name = os.path.basename(script)
        calls.append((name, args))
        if name in fail_on:
            raise vggt_slam.StageFailed(f"{name} exploded")
        if name == "query_and_visualize.py":
            slug = vggt_slam.query_slug(args[args.index("--query") + 1])
            write(cwd, [f"output/{slug}/result.json", f"output/{slug}/highlight.ply"])
        else:
            # inputs restored from storage must be present before a stage runs
            if name in ("lift_and_fuse.py",):
                assert os.path.isfile(os.path.join(cwd, "data", "pointclouds", "frame_0001.npz"))
                assert os.path.isfile(os.path.join(cwd, "data", "clip_features", "frame_0001_clip.pt"))
            write(cwd, STAGE_FILES[name])
        return f"{name} ok"

    def fake_keyframes(video, out_dir, fps, max_frames):
        calls.append(("keyframes", [video]))
        write(os.path.dirname(os.path.dirname(out_dir)), STAGE_FILES["keyframes"])
        return {"frames": 1}

    def fake_corners(video, fps=2.0, width=640):
        calls.append(("corners", [video]))
        if "corners" in fail_on:
            raise RuntimeError("cannot open video")
        return [(label, b"jpg", {"frame_index": i, "time_s": float(i)})
                for i, label in enumerate(["1-bottom-left", "2-top-left", "3-top-right", "4-bottom-right"])]

    config = mock.Mock(input_container="input")
    monkeypatch.setattr(vggt_slam, "unavailable_reason", lambda: None)
    monkeypatch.setattr(vggt_slam, "_checkouts", lambda engine_name="onepass": {
        "vggt": {"path": "/x/vggt", "url": "u", "ref": "main", "commit": "aaa"},
        "semantic-vggt-slam": {"path": "/x/sem", "url": "u", "ref": "main", "commit": "bbb"}})
    monkeypatch.setattr(lineage, "drift", lambda checkouts: [])
    monkeypatch.setattr(vggt_slam, "_container_client", lambda cfg: container)
    monkeypatch.setattr(vggt_slam, "run_script", fake_run_script)
    monkeypatch.setattr(keyframes, "extract_keyframes", fake_keyframes)
    monkeypatch.setattr("core.azure.survey_corners.extract_corner_frames", fake_corners)
    monkeypatch.setattr(vggt_slam.AzureEnvironmentConfig, "from_settings", classmethod(lambda cls: config))
    monkeypatch.setattr("apps.videos.vehicles.fresh_source_url", lambda cfg, url: url)

    def fake_download(url):
        path = tmp_path / f"src-{len(calls)}.mp4"
        path.write_bytes(b"video")
        return str(path)

    monkeypatch.setattr("core.azure.blob.download_blob_to_temp", fake_download)
    monkeypatch.setattr("core.azure.blob.read_sas_for_blob",
                        lambda cfg, name, **kw: f"https://sa/{name}?sig=x")

    class Job:
        pass

    j = Job()
    j.container, j.calls, j.fail_on, j.work_root = container, calls, fail_on, work_root

    def run(work_dir=None, **kw):
        with override_settings(DVSA_VGGT_WORK_DIR=str(work_dir or "")):
            return vggt_slam.run_job("5", 17, "https://sa/input/5/v.mp4?sig=x", **kw)

    def ran():
        names = [c[0] for c in calls]
        calls.clear()
        return names

    def manifest():
        return json.loads(container.store["5/images/17/vggt/vggt_slam.json"])

    j.run, j.ran, j.manifest = run, ran, manifest
    return j


@pytest.mark.django_db
class TestRunJob:
    ALL = ["keyframes", "corners", "reconstruct_onepass.py", "occupancy_from_pointclouds.py", "extract_dense_clip.py",
           "frame_features.py", "lift_and_fuse.py", "navigation_pipeline.py"]

    def test_full_run_uploads_layout_and_manifest(self, job):
        out = job.run(queries=["railway track"], voxel_size=0.004)
        assert out["state"] == "completed", out
        assert job.ran() == self.ALL + ["query_and_visualize.py"]
        m = job.manifest()
        assert m["state"] == "completed" and m["params"]["voxel_size"] == 0.004
        assert m["upstream"]["vggt"]["commit"] == "aaa" and m["lineage"]["scripts_version"] == "dvsa-6"
        assert all(s["status"] == "completed" for s in m["stages"].values())
        keys = set(job.container.store)
        for rel in ("data/keyframes/frame_0001.jpg", "data/pointclouds/frame_0001.npz",
                    "data/clip_features/frame_0001_clip.pt", "data/fused_semantic_pointcloud.npz",
                    "data/navigation/occupancy_grid.npz", "output/orthomosaic_approx.png",
                    "output/railway_track/result.json"):
            assert f"5/images/17/vggt/{rel}" in keys
        assert "output/railway_track/result.json" in out["urls"]
        assert "data/fused_semantic_pointcloud.npz" in out["urls"]
        assert "output/orthomosaic_approx_trajectory.png" in out["urls"]

    def test_voxel_size_plumbed_to_every_stage_that_uses_it(self, job):
        job.run(queries=["car"], voxel_size=0.004)
        args = {name: a for name, a in job.calls}
        for script in ("lift_and_fuse.py", "navigation_pipeline.py", "query_and_visualize.py"):
            assert args[script][args[script].index("--voxel_size") + 1] == "0.004", script
        nav = args["navigation_pipeline.py"]
        assert nav[nav.index("--resolution") + 1] == "0.01"
        assert nav[nav.index("--pointclouds") + 1].endswith(os.path.join("data", "pointclouds"))
        assert nav[nav.index("--ortho_res") + 1] == "600"
        assert args["reconstruct_onepass.py"][args["reconstruct_onepass.py"].index("--checkpoint") + 1] \
            == "facebook/VGGT-1B-Commercial"
        rec = args["reconstruct_onepass.py"]
        assert rec[rec.index("--precision") + 1] == "bf16"
        ff = args["frame_features.py"]
        assert ff[ff.index("--input_dir") + 1].endswith(os.path.join("data", "keyframes"))
        assert ff[ff.index("--output_dir") + 1].endswith(os.path.join("data", "frame_features"))
        q = args["query_and_visualize.py"]
        assert q[q.index("--frame_features") + 1].endswith(os.path.join("frame_features", "frame_embeddings.npz"))

    CORNER_BLOBS = [f"5/images/17/corners/{l}.jpg"
                    for l in ("1-bottom-left", "2-top-left", "3-top-right", "4-bottom-right")]

    def test_corners_go_to_the_shared_corners_folder_only(self, job):
        out = job.run()
        assert out["state"] == "completed", out
        st = job.manifest()["stages"]["corners"]
        assert st["status"] == "completed" and st["summary"] == {"corners": 4} and st["files"] == []
        assert all(job.container.store[b] == b"jpg" for b in self.CORNER_BLOBS)
        # no copies under vggt/, and not offered among the job's downloads
        assert not any("/vggt/" in k and "corner" in k for k in job.container.store)
        assert not any("corner" in u for u in out["urls"])

    def test_stored_corners_are_reused_not_recomputed(self, job):
        for b in self.CORNER_BLOBS:               # as PUT /corners left them
            job.container.store[b] = b"from-corners-endpoint"
        job.run()
        assert "corners" not in job.ran()          # the routine never ran
        st = job.manifest()["stages"]["corners"]
        assert st["status"] == "completed" and st["summary"] == {"corners": 4, "reused": True}
        assert all(job.container.store[b] == b"from-corners-endpoint" for b in self.CORNER_BLOBS)

    def test_status_links_the_corner_frames_by_moniker(self, job):
        job.run()
        got = vggt_slam.status("5", 17)
        assert [c["label"] for c in got["corners"]] == ["bottom-left", "top-left", "top-right", "bottom-right"]
        assert got["corners"][1]["url"] == "https://sa/5/images/17/corners/2-top-left.jpg?sig=x"

    def test_a_corners_failure_does_not_stop_the_reconstruction(self, job):
        job.fail_on.add("corners")
        out = job.run(queries=["car"])
        assert out["state"] == "completed", out
        assert job.ran() == self.ALL + ["query_and_visualize.py"]
        st = job.manifest()["stages"]["corners"]
        assert st["status"] == "failed" and "cannot open video" in st["error"]
        assert not any("corner" in k for k in job.container.store)
        # the next run tries only the corners again
        job.fail_on.clear()
        job.run(queries=["car"])
        assert job.ran() == ["corners"]
        assert job.manifest()["stages"]["corners"]["status"] == "completed"

    def test_existing_reconstruction_gets_corners_without_rebuilding(self, job):
        job.run(queries=["car"])
        job.ran()
        m = job.manifest()
        del m["stages"]["corners"]  # stored before the stage existed
        job.container.store["5/images/17/vggt/vggt_slam.json"] = json.dumps(m).encode()
        job.run(queries=["car"])
        assert job.ran() == []  # corners already stored: reused, no keyframes, reconstruction or search re-run
        assert job.manifest()["stages"]["corners"]["status"] == "completed"

    def test_existing_reconstruction_gets_frame_features_without_rebuilding(self, job):
        job.run(queries=["car"])
        job.ran()
        m = job.manifest()
        del m["stages"]["frame_features"]  # stored before the stage existed
        job.container.store["5/images/17/vggt/vggt_slam.json"] = json.dumps(m).encode()
        job.run(queries=["car"])
        # only the new stage, and the query to add frame_matches; no reconstruction
        assert job.ran() == ["frame_features.py", "query_and_visualize.py"]

    def test_retry_resumes_after_failed_stage(self, job):
        job.fail_on.add("lift_and_fuse.py")
        out = job.run()
        assert out["state"] == "failed" and out["stage"] == "fuse" and "exploded" in out["reason"]
        m = job.manifest()
        assert m["state"] == "failed" and m["stages"]["fuse"]["status"] == "failed"
        assert m["stages"]["clip_features"]["status"] == "completed"
        job.ran()
        job.fail_on.clear()
        assert job.run()["state"] == "completed"
        # fresh temp dir: completed inputs are restored from storage, not recomputed
        assert job.ran() == ["lift_and_fuse.py", "navigation_pipeline.py"]

    def test_failed_rerun_keeps_the_stored_stage_searchable(self, job):
        # Stored by an older pipeline whose reconstruct parameters differ from today's plan; the
        # re-run fails (e.g. no GPU runtime on this host, Docker down): the stored outputs were
        # never replaced, so the stage stays completed and the scene stays searchable.
        job.run()
        job.ran()
        m = job.manifest()
        m["stages"]["reconstruct"]["fingerprint"] = "older-pipeline"
        job.container.store["5/images/17/vggt/vggt_slam.json"] = json.dumps(m).encode()
        job.fail_on.add("reconstruct_onepass.py")
        out = job.run()
        assert out["state"] == "failed" and out["stage"] == "reconstruct"
        rec = job.manifest()["stages"]["reconstruct"]
        assert rec["status"] == "completed" and rec["fingerprint"] == "older-pipeline"
        assert rec["files"] == ["data/pointclouds/frame_0001.npz"] and "exploded" in rec["rerun_error"]
        assert vggt_slam.search_ready(job.manifest()) is None
        assert "rerun_error" in vggt_slam.status("5", 17)["stages"]["reconstruct"]

    def test_failed_first_run_is_still_failed(self, job):
        job.fail_on.add("reconstruct_onepass.py")
        job.run()
        assert job.manifest()["stages"]["reconstruct"]["status"] == "failed"

    def test_new_voxel_size_or_query_runs_only_what_changed(self, job):
        job.run()
        job.ran()
        job.run(queries=["tree"])
        assert job.ran() == ["query_and_visualize.py"]
        job.run(voxel_size=0.01, queries=["tree"])
        assert job.ran() == ["lift_and_fuse.py", "navigation_pipeline.py", "query_and_visualize.py"]

    def test_a_map_search_is_not_a_rebuild(self, job):
        """A search re-runs only its query stage; what was built from the map stays fresh."""
        from apps.videos import ledger

        with mock.patch.object(ledger, "record") as record:
            job.run()
            job.run(queries=["railway track"])
            job.run(voxel_size=0.01, queries=["railway track"])
        rebuilt = [c.kwargs["rebuilt"] for c in record.call_args_list if c.args[2] == "reconstruction"]
        assert rebuilt == [True, False, True]

    def test_force_starts_over(self, job):
        job.run()
        job.ran()
        job.run(force=True)
        # everything is rebuilt except the corner frames, which never change and are reused
        assert job.ran() == [n for n in self.ALL if n != "corners"]

    def test_persistent_work_dir_reuses_video(self, job):
        wd = job.work_root
        job.run(work_dir=wd)
        assert (wd / "5-17" / "source.mp4").is_file() and (wd / "5-17" / "vggt_slam.json").is_file()

    def test_unavailable_never_raises(self, job, monkeypatch):
        monkeypatch.setattr(vggt_slam, "unavailable_reason", lambda: "VGGT is disabled")
        out = job.run()
        assert out == {"state": "failed", "stage": None, "reason": "VGGT is disabled", "unavailable": True}
        assert job.container.store == {}


@pytest.mark.django_db
def test_start_job_returns_cached_result_without_running(job, monkeypatch):
    job.run(queries=["car"])
    job.ran()
    out = vggt_slam.start_job("5", 17, "https://sa/v.mp4", queries=["car"])
    assert out["state"] == "completed" and out["cached"] is True and job.ran() == []
    started = []
    monkeypatch.setattr(vggt_slam.threading, "Thread",
                        lambda **kw: mock.Mock(start=lambda: started.append(kw["kwargs"])))
    assert vggt_slam.start_job("5", 17, "https://sa/v.mp4", queries=["bus"])["state"] == "queued"
    assert started == [{"voxel_size": None, "queries": ["bus"], "force": False}]
    vggt_slam._active.clear()


# ----------------------------------------------------------------------------- gate
@override_settings(VGGT_ALLOWED="false")
def test_disabled_by_default():
    assert "VGGT_ALLOWED" in vggt_slam.unavailable_reason()


@override_settings(VGGT_ALLOWED="true", DVSA_VGGT_ENGINE="nope")
def test_unknown_engine_reported():
    assert "not implemented" in vggt_slam.unavailable_reason()


@override_settings(VGGT_ALLOWED="true", DVSA_VGGT_ENGINE="slam")
def test_slam_engine_needs_its_modules(monkeypatch):
    monkeypatch.setattr("core.vggt_slam.runtime_missing", lambda: None)
    monkeypatch.setattr(vggt_slam.shutil, "which", lambda name: "/usr/bin/git")
    monkeypatch.setattr(vggt_slam, "_first_missing", lambda mods: "gtsam" if "gtsam" in mods else None)
    assert "requirements/vggt-slam.txt" in vggt_slam.unavailable_reason()
    monkeypatch.setattr(vggt_slam, "_first_missing", lambda mods: None)
    assert vggt_slam.unavailable_reason() is None


# ----------------------------------------------------------------------------- slam engine
class TestSlamEngine:
    def test_options_take_more_keyframes(self):
        with override_settings(DVSA_VGGT_ENGINE="slam"):
            assert vggt_slam.options()["max_frames"] == 400
        with override_settings(DVSA_VGGT_ENGINE="slam", DVSA_VGGT_SLAM_MAX_FRAMES=120):
            assert vggt_slam.options()["max_frames"] == 120
        with override_settings(DVSA_VGGT_ENGINE="onepass"):
            assert vggt_slam.options()["max_frames"] == 60

    def test_onepass_reconstruct_params_unchanged(self):
        stages = vggt_slam.plan(TestPlan().opts(), [])
        assert stages[2]["params"] == {"engine": "onepass", "checkpoint": "facebook/VGGT-1B-Commercial",
                                       "conf_percentile": 35.0, "precision": "bf16", "cameras": True}

    def test_slam_params_and_rebuild(self):
        one = {s["name"]: s for s in vggt_slam.plan(TestPlan().opts(), [])}
        slam = {s["name"]: s for s in vggt_slam.plan(TestPlan().opts(engine="slam"), [])}
        assert slam["reconstruct"]["params"]["submap_size"] == 16
        assert slam["reconstruct"]["params"]["max_loops"] == 1
        assert one["keyframes"]["fingerprint"] == slam["keyframes"]["fingerprint"]
        assert one["clip_features"]["fingerprint"] == slam["clip_features"]["fingerprint"]
        for name in ("reconstruct", "occupancy", "fuse", "navigation"):
            assert one[name]["fingerprint"] != slam[name]["fingerprint"], name

    def test_crossings_do_not_mark_a_slam_map_poor(self):
        zigzag = [[0, 0], [10, 10], [0, 10], [10, 0], [0, 5], [10, 5], [5, 0], [5, 10]]
        occ = {"status": "completed", "summary": {"trajectory": {"pixels_xy": zigzag}}}
        one = vggt_slam.orthomosaic_quality({"engine": "onepass", "stages": {"occupancy": occ}})
        slam = vggt_slam.orthomosaic_quality({"engine": "slam", "stages": {"occupancy": occ}})
        assert one["coherent"] is False and slam["coherent"] is None and slam["crossings"] == one["crossings"]
        urls = {vggt_slam.ORTHO_APPROX: "https://x/approx.png"}
        manifest = {"engine": "slam", "stages": {"occupancy": occ}}
        choice = vggt_slam.choose_orthomosaic(manifest, urls, "https://x/odm.jpg",
                                              agreement=lambda: {"matches": 4, "mirrored": False})
        assert choice["rule"] == "disagrees" and choice["source"] == "vggt"

    def test_dense_stages_cap_points_for_slam_only(self, monkeypatch, tmp_path):
        one = {s["name"]: s for s in vggt_slam.plan(TestPlan().opts(), [])}
        slam = {s["name"]: s for s in vggt_slam.plan(TestPlan().opts(engine="slam"), [])}
        assert "max_points" not in one["occupancy"]["params"] and "max_points" not in one["navigation"]["params"]
        assert slam["occupancy"]["params"]["max_points"] == slam["navigation"]["params"]["max_points"] == 8_000_000
        calls = []
        monkeypatch.setattr(vggt_slam, "run_script",
                            lambda script, args, cwd, pythonpath: calls.append(args) or "ok")
        ctx = {"work_dir": str(tmp_path), "checkouts": {}, "fetch_video": None, "config": None,
               "account_id": 2, "video_pk": 1}
        runners = vggt_slam._stage_runners(ctx)
        runners["occupancy"](slam["occupancy"])
        runners["navigation"](slam["navigation"])
        runners["occupancy"](one["occupancy"])
        assert calls[0][-2:] == ["--max_points", "8000000"] and calls[1][-2:] == ["--max_points", "8000000"]
        assert "--max_points" not in calls[2]

    def test_slam_repos_are_pinned_and_only_for_slam(self, monkeypatch):
        assert set(lineage.repos_for("onepass")) == {"vggt", "semantic-vggt-slam"}
        assert set(lineage.repos_for("slam")) == {"vggt", "semantic-vggt-slam", "vggt-slam", "salad"}
        seen = {}

        def fake_checkout(name, url, ref, home, hours):
            seen[name] = ref
            return {"path": f"/x/{name}", "url": url, "ref": ref, "commit": "c"}

        monkeypatch.setattr("core.vggt_slam.upstream.ensure_checkout", fake_checkout)
        vggt_slam._checkouts("slam")
        assert seen["vggt-slam"] == lineage.VGGT_SLAM_COMMIT and seen["salad"] == lineage.SALAD_COMMIT
        assert seen["vggt"] == "main"

    def test_reconstruct_stage_passes_slam_arguments(self, monkeypatch, tmp_path):
        calls = []
        monkeypatch.setattr(vggt_slam, "run_script",
                            lambda script, args, cwd, pythonpath: calls.append((script, args, pythonpath)) or "ok")
        ctx = {"work_dir": str(tmp_path), "checkouts": {n: {"path": f"/x/{n}"} for n in lineage.REPOS},
               "fetch_video": None, "config": None, "account_id": 2, "video_pk": 1}
        spec = {s["name"]: s for s in vggt_slam.plan(TestPlan().opts(engine="slam"), [])}["reconstruct"]
        vggt_slam._stage_runners(ctx)["reconstruct"](spec)
        script, args, paths = calls[0]
        assert script.endswith("reconstruct_slam.py")
        assert args[args.index("--min_inliers") + 1] == "40" and args[args.index("--lc_thres") + 1] == "0.95"
        assert args[args.index("--loop_max_error") + 1] == "50.0" and args[args.index("--loop_sigma") + 1] == "0.5"
        assert args[args.index("--max_depth_ratio") + 1] == "1.5"
        assert paths == ["/x/vggt", "/x/vggt-slam", "/x/salad"]


class TestReconstructSlamScript:
    @pytest.fixture(scope="class")
    def rs(self):
        pytest.importorskip("cv2")
        pytest.importorskip("torch")
        return _load_script("reconstruct_slam.py")

    def test_submaps_share_one_frame(self, rs):
        frames = [f"f{i:02d}" for i in range(35)]
        chunks = rs.submap_chunks(frames, 16)
        assert [len(c) for c in chunks] == [17, 17, 3]
        assert chunks[0][-1] == chunks[1][0] and chunks[1][-1] == chunks[2][0]
        assert rs.submap_chunks(frames[:17], 16) == [frames[:17]]  # no submap of just the shared frame
        assert rs.submap_chunks(frames[:5], 16) == [frames[:5]]

    @staticmethod
    def _scene(seed):
        import cv2

        rng = np.random.default_rng(seed)
        img = np.full((300, 520, 3), 90, np.uint8)
        for _ in range(80):
            colour = tuple(int(v) for v in rng.integers(0, 255, 3))
            x, y = int(rng.integers(0, 520)), int(rng.integers(0, 300))
            kind = rng.integers(3)
            if kind == 0:
                cv2.circle(img, (x, y), int(rng.integers(4, 30)), colour, -1)
            elif kind == 1:
                cv2.line(img, (x, y), (int(rng.integers(0, 520)), int(rng.integers(0, 300))), colour,
                         int(rng.integers(1, 5)))
            else:
                box = cv2.boxPoints(((x, y), (int(rng.integers(8, 50)), int(rng.integers(8, 50))),
                                     float(rng.integers(0, 90)))).astype(np.int32)
                cv2.fillPoly(img, [box], colour)
        return img

    def test_orb_check_accepts_the_same_place_only(self, rs):
        img = self._scene(3)
        _, same = rs.orb_inliers(img, np.roll(img, (12, 20), axis=(0, 1)))
        _, other = rs.orb_inliers(img, self._scene(4))
        assert same >= 40 > other  # measured: 889 vs 11

    def test_runner_adds_match_ratio_for_loop_candidates(self, rs, monkeypatch):
        import torch

        monkeypatch.setattr(rs, "orb_inliers", lambda a, b: (90, 55))
        model = lambda images: {"depth": torch.ones(1, 2, 4, 4, 1, dtype=torch.bfloat16)}  # noqa: E731
        runner = rs.VggtRunner(model, min_inliers=40)
        frames = torch.zeros(2, 3, 4, 4)
        out = runner(frames)
        assert "image_match_ratio" not in out and out["depth"].dtype == torch.float32
        assert runner(frames, compute_similarity=True)["image_match_ratio"] == 1.0
        runner.min_inliers = 60
        assert runner(frames, compute_similarity=True)["image_match_ratio"] == 0.0
        assert [c["accepted"] for c in runner.checks] == [True, False]

    def test_depth_ratio_compares_the_two_frames(self, rs):
        import torch

        depth = torch.stack([torch.full((4, 4, 1), 10.0), torch.full((4, 4, 1), 25.0)])[None]
        assert rs.depth_ratio(depth) == pytest.approx(2.5)
        assert rs.depth_ratio(None) is None
        assert rs.depth_ratio(torch.zeros(1, 2, 4, 4, 1)) is None

    def test_height_gate_rejects_pairs_at_different_heights(self, rs, monkeypatch):
        import torch

        monkeypatch.setattr(rs, "orb_inliers", lambda a, b: (900, 800))
        depth = torch.stack([torch.full((4, 4, 1), 10.0), torch.full((4, 4, 1), 25.0)])[None]
        model = lambda images: {"depth": depth}  # noqa: E731
        frames = torch.zeros(2, 3, 4, 4)
        assert rs.VggtRunner(model, 40)(frames, compute_similarity=True)["image_match_ratio"] == 1.0
        gated = rs.VggtRunner(model, 40, max_depth_ratio=1.5)
        assert gated(frames, compute_similarity=True)["image_match_ratio"] == 0.0
        assert gated.checks[0]["depth_ratio"] == 2.5

    def test_loop_guard_drops_a_loop_that_contradicts_the_map(self, rs):
        gtsam = pytest.importorskip("gtsam")  # Linux/macOS only: runs in docker/vggt
        from gtsam.symbol_shorthand import X

        class Graph:  # the parts of VGGT-SLAM's PoseGraph that LoopGuard uses
            def __init__(self):
                self.graph, self.values = gtsam.NonlinearFactorGraph(), gtsam.Values()
                self.noise = gtsam.noiseModel.Diagonal.Sigmas(np.full(15, 0.05))

            def add(self, key, h):
                self.values.insert(X(key), gtsam.SL4(h))

            def add_between_factor(self, k1, k2, h, noise):
                self.graph.add(gtsam.BetweenFactorSL4(X(k1), X(k2), gtsam.SL4(h), noise))

            def optimize(self):
                self.values = gtsam.LevenbergMarquardtOptimizer(self.graph, self.values).optimize()

        class Submap:
            def __init__(self, sid, lc):
                self.sid, self.lc = sid, lc

            def get_id(self):
                return self.sid

            def get_lc_status(self):
                return self.lc

        def run(max_error):
            solver = mock.Mock()
            solver.graph = Graph()
            solver.map.get_submaps.return_value = [Submap(0, False), Submap(10, True)]
            guard = rs.LoopGuard(solver, max_error=max_error)
            g = solver.graph
            step = np.eye(4)
            step[0, 3] = 1.0
            for k in range(3):
                g.add(k, np.linalg.matrix_power(step, k))
            g.graph.add(gtsam.PriorFactorSL4(X(0), gtsam.SL4(np.eye(4)), gtsam.noiseModel.Diagonal.Sigmas(np.full(15, 1e-6))))
            g.add_between_factor(0, 1, step, g.noise)
            g.add_between_factor(1, 2, step, g.noise)
            g.add(10, np.eye(4))
            g.add(11, step)
            g.add_between_factor(2, 10, np.eye(4), g.noise)
            g.add_between_factor(10, 11, np.eye(4), g.noise)
            far = np.eye(4)
            far[1, 3] = 3.0  # claims node 11 is 3 units sideways of node 0
            g.add_between_factor(11, 0, far, g.noise)
            guard.optimize()
            return guard.log

        kept = run(max_error=0)
        assert len(kept) == 1 and kept[0]["nodes"] == [11, 0] and kept[0]["kept"] and kept[0]["error_before"] > 50
        dropped = run(max_error=50)
        assert not dropped[0]["kept"] and "error_after" not in dropped[0]

    def test_points_stay_in_camera_frame(self, rs, monkeypatch):
        import sys
        import types

        geometry = types.ModuleType("vggt.utils.geometry")
        geometry.depth_to_cam_coords_points = lambda depth, k: np.dstack([depth * 0, depth * 0, depth])
        monkeypatch.setitem(sys.modules, "vggt", types.ModuleType("vggt"))
        monkeypatch.setitem(sys.modules, "vggt.utils", types.ModuleType("vggt.utils"))
        monkeypatch.setitem(sys.modules, "vggt.utils.geometry", geometry)
        depth = np.full((3, 4, 5, 1), 2.0)
        pts = rs.camera_points(depth, np.zeros((3, 3, 4)), np.tile(np.eye(3), (3, 1, 1)))
        assert pts.shape == (3, 4, 5, 3) and np.all(pts[..., 2] == 2.0)


@override_settings(VGGT_ALLOWED="true")
def test_missing_runtime_reported(monkeypatch):
    monkeypatch.setattr("core.vggt_slam.runtime_missing", lambda: "open3d")
    assert "requirements/vggt.txt" in vggt_slam.unavailable_reason()


# ----------------------------------------------------------------------------- view
@pytest.mark.django_db
class TestView:
    URL = "/api/v1/videos/vggt-slam/"

    @pytest.fixture
    def client(self):
        from apps.users.models import User

        c = APIClient()
        c.force_authenticate(User.objects.create_user(id=5, email="vggt@example.com", password="pw-123456"))
        return c

    @pytest.fixture
    def video(self):
        from apps.videos.models import VideoEntity

        entity = VideoEntity()
        entity.create_video(account_id="5", sas_url="https://sadronevideo.blob.core.windows.net/input/5/v.mp4")
        return entity

    def test_requires_auth(self):
        assert APIClient().put(self.URL, {}, format="json").status_code in (401, 403)

    @pytest.mark.parametrize("payload,code", [
        ({}, 400),
        ({"account_id": "5"}, 400),
        ({"account_id": "5", "video_id": "999"}, 404),
        ({"account_id": "6", "video_id": "VID"}, 403),
        ({"account_id": "5", "video_id": "VID", "voxel_size": "abc"}, 400),
        ({"account_id": "5", "video_id": "VID", "voxel_size": 5}, 400),
        ({"account_id": "5", "video_id": "VID", "queries": ["a", "b", "c", "d", "e", "f"]}, 400),
        ({"account_id": "5", "video_id": "VID", "queries": ["x" * 101]}, 400),
    ])
    def test_validation(self, client, video, payload, code):
        payload = {k: (video.pk if v == "VID" else v) for k, v in payload.items()}
        with mock.patch.object(vggt_slam, "start_job") as start:
            res = client.put(self.URL, payload, format="json")
        assert res.status_code == code, res.content
        start.assert_not_called()

    def test_disabled_returns_503_before_any_work(self, client, video):
        with override_settings(VGGT_ALLOWED="false"), mock.patch.object(vggt_slam, "start_job") as start:
            res = client.put(self.URL, {"account_id": "5", "video_id": video.pk}, format="json")
        assert res.status_code == 503 and res.json()["unavailable"] is True
        start.assert_not_called()

    def test_put_starts_job(self, client, video):
        with mock.patch.object(vggt_slam, "unavailable_reason", return_value=None), \
                mock.patch.object(vggt_slam, "start_job", return_value={"state": "queued"}) as start:
            res = client.put(self.URL, {"account_id": "5", "video_id": video.pk, "voxel_size": 0.004,
                                        "queries": "railway track, car", "force": "true"}, format="json")
        assert res.status_code == 202 and res.json()["state"] == "queued"
        assert start.call_args.kwargs == {"voxel_size": 0.004, "queries": ["railway track", "car"],
                                          "force": True, "wait": False}

    def test_put_completed_is_200(self, client, video):
        with mock.patch.object(vggt_slam, "unavailable_reason", return_value=None), \
                mock.patch.object(vggt_slam, "start_job", return_value={"state": "completed", "urls": {}}):
            assert client.put(self.URL, {"account_id": "5", "video_id": video.pk},
                              format="json").status_code == 200

    def test_get_status(self, client, video):
        with mock.patch.object(vggt_slam, "status", return_value={"state": "running", "stage": "fuse"}):
            res = client.get(self.URL, {"account_id": "5", "video_id": video.pk})
        assert res.status_code == 200 and res.json()["stage"] == "fuse"


def test_stage_failure_leads_with_the_exception_line(tmp_path):
    script = tmp_path / "boom.py"
    script.write_text("import sys\nprint('working')\nraise RuntimeError('Cannot access gated repo')\n")
    with pytest.raises(vggt_slam.StageFailed) as err:
        vggt_slam.run_script(str(script), [], cwd=str(tmp_path), pythonpath=[])
    first = str(err.value).splitlines()[0]
    assert first == "boom.py exited with 1: RuntimeError: Cannot access gated repo"
    assert "Traceback" in str(err.value)
    ok = tmp_path / "ok.py"
    ok.write_text("print('fine')\n")
    assert vggt_slam.run_script(str(ok), [], cwd=str(tmp_path), pythonpath=[]) == "fine"


def test_interrupted_download_leaves_no_file_that_looks_finished(tmp_path, monkeypatch):
    class Broken:
        def get_blob_client(self, name):
            def readinto(fh):
                fh.write(b"half")
                raise TimeoutError("OperationTimedOut")
            return mock.Mock(download_blob=lambda **kw: mock.Mock(readinto=readinto))

    monkeypatch.setattr(vggt_slam, "_container_client", lambda cfg: Broken())
    with pytest.raises(vggt_slam.DownloadFailed):
        vggt_slam._download_files(None, "5/images/2/vggt", str(tmp_path), ["data/fused_semantic_pointcloud.npz"])
    assert list((tmp_path / "data").iterdir()) == []  # neither the file nor a .part is left behind


def test_one_unreadable_file_does_not_stop_the_other_downloads(tmp_path, monkeypatch):
    bad = "data/pointclouds/frame_0037.npz"
    names = ["data/pointclouds/frame_0036.npz", bad, "data/pointclouds/frame_0038.npz"]

    class Flaky:
        def get_blob_client(self, name):
            def readinto(fh):
                if name.endswith(bad):
                    raise TimeoutError("Operation could not be completed within the specified time.")
                fh.write(b"ok")
            return mock.Mock(download_blob=lambda **kw: mock.Mock(readinto=readinto))

    monkeypatch.setattr(vggt_slam, "_container_client", lambda cfg: Flaky())
    with pytest.raises(vggt_slam.DownloadFailed) as err:
        vggt_slam._download_files(None, "5/images/2/vggt", str(tmp_path), names)
    assert list(err.value.failed) == [bad] and "frame_0037.npz" in str(err.value)
    got = sorted(p.name for p in (tmp_path / "data" / "pointclouds").iterdir())
    assert got == ["frame_0036.npz", "frame_0038.npz"]  # the neighbours are cached for the next try


# ------------------------------------------------------------------- orthomosaic choice
STRAIGHT = [[0, 0], [10, 0], [20, 0], [30, 0], [40, 0]]
# a lawnmower pass flown back over itself crosswise: each return leg crosses every outbound leg
CRISS_CROSS = [[0, 0], [100, 0], [100, 10], [0, 10], [0, 20], [100, 20],
               [50, 30], [50, -10], [60, -10], [60, 30], [70, 30], [70, -10]]


def _occ_manifest(pixels, files=("output/orthomosaic_approx.png",)):
    return {"stages": {"occupancy": {"status": "completed", "files": list(files),
                                     "summary": {"trajectory": {"pixels_xy": pixels}}}}}


class TestOrthomosaicChoice:
    VGGT = {"output/orthomosaic_approx.png": "https://sa/approx.png?sig=x"}
    ODM = "https://sa/orthomosaic.jpg?sig=x"

    def test_path_crossings(self):
        assert vggt_slam.path_crossings(STRAIGHT) == 0
        assert vggt_slam.path_crossings([[0, 0], [10, 10], [10, 0], [0, 10]]) == 1   # one X
        assert vggt_slam.path_crossings(CRISS_CROSS) >= vggt_slam.ORTHO_MAX_CROSSINGS
        assert vggt_slam.path_crossings([]) == 0

    def test_quality_needs_a_stored_flight_path(self):
        assert vggt_slam.orthomosaic_quality({}) is None
        assert vggt_slam.orthomosaic_quality(_occ_manifest(None)) is None
        good = vggt_slam.orthomosaic_quality(_occ_manifest(STRAIGHT))
        assert good == {"crossings": 0, "coherent": True, "reason": None}
        poor = vggt_slam.orthomosaic_quality(_occ_manifest(CRISS_CROSS))
        assert poor["coherent"] is False and f"crosses itself {poor['crossings']} times" in poor["reason"]

    # measured on the real images: video 2 (same map) 131 matches, video 3 (failed stitch) 4
    def test_stitched_image_that_matches_the_3d_map_is_shown(self):
        got = vggt_slam.choose_orthomosaic(_occ_manifest(STRAIGHT), self.VGGT, self.ODM,
                                           lambda: {"matches": 131, "mirrored": True})
        assert got["source"] == "odm" and got["url"] == self.ODM and got["rule"] == "agrees"
        assert "131 matching features" in got["reason"]

    def test_stitched_image_that_does_not_match_the_3d_map_loses(self):
        got = vggt_slam.choose_orthomosaic(_occ_manifest(STRAIGHT), self.VGGT, self.ODM,
                                           lambda: {"matches": 4, "mirrored": False})
        assert got["source"] == "vggt" and got["rule"] == "disagrees"
        assert got["url"] == self.VGGT["output/orthomosaic_approx.png"]
        assert "does not match the 3D map (only 4 matching features)" in got["reason"]

    def test_without_a_comparison_the_coherent_3d_view_is_kept(self):
        got = vggt_slam.choose_orthomosaic(_occ_manifest(STRAIGHT), self.VGGT, self.ODM, lambda: None)
        assert got["source"] == "vggt" and got["rule"] == "unchecked"

    def test_poor_3d_view_needs_no_comparison(self):
        def never():
            raise AssertionError("compared although the 3D view is poor")

        got = vggt_slam.choose_orthomosaic(_occ_manifest(CRISS_CROSS), self.VGGT, self.ODM, never)
        assert got["source"] == "odm" and got["rule"] == "3d_poor"   # video 1

    def test_coherent_3d_view_is_shown_when_nothing_is_stitched(self):
        got = vggt_slam.choose_orthomosaic(_occ_manifest(STRAIGHT), self.VGGT, None)
        assert got["source"] == "vggt" and got["url"] == self.VGGT["output/orthomosaic_approx.png"]

    def test_criss_crossed_path_switches_to_the_stitched_orthomosaic(self):
        got = vggt_slam.choose_orthomosaic(_occ_manifest(CRISS_CROSS), self.VGGT, self.ODM)
        assert got["source"] == "odm" and got["file"] == "orthomosaic.jpg" and got["url"] == self.ODM
        assert got["replaced"] is True and got["quality"]["coherent"] is False

    def test_poor_3d_view_is_kept_when_nothing_can_replace_it(self):
        got = vggt_slam.choose_orthomosaic(_occ_manifest(CRISS_CROSS), self.VGGT, None)
        assert got["source"] == "vggt" and got["quality"]["coherent"] is False

    def test_stitched_only_and_nothing(self):
        assert vggt_slam.choose_orthomosaic({}, {}, self.ODM)["source"] == "odm"
        assert vggt_slam.choose_orthomosaic({}, {}, None) is None

    def test_agreement_tells_the_same_map_from_a_different_one(self):
        import cv2

        def synthetic_map(seed):
            # fields, roofs and roads: the kind of structure a real top-down view has
            rng = np.random.default_rng(seed)
            img = np.full((300, 220, 3), (60, 140, 70), np.uint8)
            for _ in range(45):  # roofs at random angles
                cx, cy = int(rng.integers(0, 220)), int(rng.integers(0, 300))
                w, h = int(rng.integers(8, 34)), int(rng.integers(6, 26))
                box = cv2.boxPoints(((cx, cy), (w, h), float(rng.uniform(0, 180)))).astype(np.int32)
                cv2.fillPoly(img, [box], tuple(int(c) for c in rng.integers(30, 230, 3)))
            for _ in range(15):  # trees
                c = (int(rng.integers(0, 220)), int(rng.integers(0, 300)))
                cv2.circle(img, c, int(rng.integers(3, 10)), (20, int(rng.integers(60, 110)), 20), -1)
            return img

        ground, other = synthetic_map(0), synthetic_map(1)
        enc = lambda img, ext: cv2.imencode(ext, img)[1].tobytes()  # noqa: E731
        big = cv2.resize(ground, (880, 1200), interpolation=cv2.INTER_CUBIC)   # same map, 4x the pixels
        same = vggt_slam.orthomosaic_agreement(enc(big, ".jpg"), enc(ground, ".png"))
        mirrored = vggt_slam.orthomosaic_agreement(enc(big, ".jpg"), enc(cv2.flip(ground, 1), ".png"))
        different = vggt_slam.orthomosaic_agreement(enc(big, ".jpg"), enc(other, ".png"))
        assert same["matches"] >= vggt_slam.ORTHO_MIN_MATCHES and same["mirrored"] is False
        assert mirrored["matches"] >= vggt_slam.ORTHO_MIN_MATCHES and mirrored["mirrored"] is True
        assert different["matches"] < vggt_slam.ORTHO_MIN_MATCHES

    def test_comparison_runs_once_per_pair_of_image_versions(self, monkeypatch):
        store, etags = {}, {}

        class Blob:
            def __init__(self, name):
                self.name = name

            def get_blob_properties(self):
                if self.name not in store:
                    raise KeyError(self.name)
                return mock.Mock(etag=etags[self.name])

            def exists(self):
                return self.name in store

            def download_blob(self):
                return mock.Mock(readall=lambda: store[self.name])

            def upload_blob(self, data, overwrite=True):
                store[self.name] = data
                etags[self.name] = f"e{len(etags)}"

        container = mock.Mock(get_blob_client=Blob)
        monkeypatch.setattr(vggt_slam, "_container_client", lambda cfg: container)
        runs = []
        monkeypatch.setattr(vggt_slam, "orthomosaic_agreement",
                            lambda a, b: runs.append(1) or {"matches": 131, "mirrored": True})
        assert vggt_slam.stored_agreement(None, "5", 2) is None          # nothing stored yet
        for name in ("5/images/2/orthomosaic.jpg", "5/images/2/vggt/output/orthomosaic_approx.png"):
            Blob(name).upload_blob(b"img")
        assert vggt_slam.stored_agreement(None, "5", 2)["matches"] == 131
        assert vggt_slam.stored_agreement(None, "5", 2)["matches"] == 131
        assert len(runs) == 1                                             # cached by ETag
        assert json.loads(store["5/images/2/vggt/orthomosaic_choice.json"])["agreement"]["matches"] == 131
        Blob("5/images/2/orthomosaic.jpg").upload_blob(b"rebuilt")       # new version -> compare again
        vggt_slam.stored_agreement(None, "5", 2)
        assert len(runs) == 2

    def test_status_lists_the_stitched_file_and_the_choice(self, monkeypatch):
        manifest = {**_occ_manifest(CRISS_CROSS), "state": "completed"}
        monkeypatch.setattr(vggt_slam, "load_manifest", lambda cfg, a, v: manifest)
        monkeypatch.setattr(vggt_slam, "result_urls", lambda cfg, a, v, m: dict(self.VGGT))
        monkeypatch.setattr(vggt_slam, "_odm_url", lambda cfg, a, v: self.ODM)
        got = vggt_slam.status("5", 17, config=mock.Mock())
        assert got["urls"]["orthomosaic.jpg"] == self.ODM
        assert got["urls"]["output/orthomosaic_approx.png"]           # still downloadable
        assert got["orthomosaic"]["source"] == "odm"


# ------------------------------------------------------------------- frame features + tags
class TestAerialTags:
    def test_term_is_matched_literally_with_simple_plurals(self):
        assert aerial_tags.matching_tags("triangular parking garage") == ["parking garage"]
        assert aerial_tags.matching_tags("Parking Garages") == ["parking garage"]
        assert "garage" not in aerial_tags.TAGS and aerial_tags.matching_tags("garage") == ["parking garage"]
        assert "bus" in aerial_tags.matching_tags("buses")
        assert aerial_tags.matching_tags("submarine") == []
        assert aerial_tags.matching_tags("") == []

    def test_every_frame_with_a_matching_tag_is_returned(self):
        frames = {"frames": [
            {"frame": "frame_0001", "tags": [{"tag": "road", "score": 0.3, "prob": 0.5}]},
            {"frame": "frame_0007", "tags": [{"tag": "tree", "score": 0.3, "prob": 0.5},
                                             {"tag": "parking garage", "score": 0.2, "prob": 0.1}]},
            {"frame": "frame_0002", "tags": [{"tag": "parking garage", "score": 0.3, "prob": 0.6}]},
        ]}
        hits = aerial_tags.match_frames("parking garage", frames)
        assert [(h["frame"], h["rank"]) for h in hits] == [("frame_0002", 1), ("frame_0007", 2)]
        assert aerial_tags.match_frames("parking garage", None) == []

    def test_vocabulary_version_tracks_its_content(self):
        assert len(set(aerial_tags.TAGS)) == len(aerial_tags.TAGS) and len(aerial_tags.VERSION) == 12


class TestFrameFeaturesScript:
    @pytest.fixture
    def ff(self):
        return _load_script("frame_features.py")

    def test_letterbox_keeps_the_whole_frame(self, ff):
        from PIL import Image

        img = Image.new("RGB", (1280, 720), (255, 255, 255))
        out = ff.letterbox(img)
        assert out.size == (224, 224)
        px = out.load()
        assert px[0, 112] == (255, 255, 255) and px[223, 112] == (255, 255, 255)  # both edges kept
        assert px[112, 0] == (0, 0, 0) and px[112, 223] == (0, 0, 0)  # padding above and below

    def test_top_tags_rank_by_cosine_with_probabilities(self, ff):
        emb = np.array([[1.0, 0.0], [0.0, 1.0]], np.float32)
        tag_emb = np.array([[0.9, 0.1], [0.1, 0.9], [0.5, 0.5]], np.float32)
        out = ff.top_tags(emb, tag_emb, ("a", "b", "c"), top_k=2)
        assert [t["tag"] for t in out[0]] == ["a", "c"] and [t["tag"] for t in out[1]] == ["b", "c"]
        assert out[0][0]["prob"] > out[0][1]["prob"] and abs(out[0][0]["score"] - 0.9) < 1e-6

    def test_frames_sort_numerically(self, ff, tmp_path):
        for n in ("frame_0010.jpg", "frame_0002.jpg", "frame_0001.png"):
            (tmp_path / n).write_bytes(b"")
        assert [ff.frame_id(p) for p in ff.keyframe_paths(str(tmp_path))] == ["frame_0001", "frame_0002", "frame_0010"]


def test_query_script_ranks_whole_frames_by_dot_product(tmp_path):
    tree = ast.parse((SCRIPTS / "query_and_visualize.py").read_text(encoding="utf-8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "frame_matches")
    ns = {"np": np, "os": os}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "fm", "exec"), ns)
    emb = np.array([[0.0, 1.0], [1.0, 0.0], [0.6, 0.8]], np.float16)
    path = tmp_path / "frame_embeddings.npz"
    np.savez(path, frame_ids=np.array(["frame_0001", "frame_0002", "frame_0003"]), embeddings=emb)
    out = ns["frame_matches"](str(path), np.array([1.0, 0.0], np.float32), 2)
    assert [(m["frame_id"], m["rank"]) for m in out] == [("frame_0002", 1), ("frame_0003", 2)]
    assert ns["frame_matches"](str(tmp_path / "missing.npz"), np.array([1.0, 0.0]), 2) == []


def test_result_urls_link_one_occupancy_grid(monkeypatch):
    """Only the occupancy stage's grid is linked; the navigation stage's copy is left out."""
    monkeypatch.setattr("core.azure.blob.read_sas_for_blob", lambda cfg, name, **kw: f"https://sa/{name}?sig=x")
    manifest = {"stages": {
        "occupancy": {"status": vggt_slam.COMPLETED, "files": ["output/occupancy_grid.png"]},
        "navigation": {"status": vggt_slam.COMPLETED,
                       "files": ["data/navigation/occupancy_grid.png", "data/navigation/navigation.json"]},
    }}
    urls = vggt_slam.result_urls(None, "5", 2, manifest)
    assert "output/occupancy_grid.png" in urls
    assert "data/navigation/navigation.json" in urls
    assert "data/navigation/occupancy_grid.png" not in urls
