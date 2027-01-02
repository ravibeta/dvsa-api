"""Background VGGT + semantic-vggt-slam jobs for an account's uploaded drone video.

Runs the pipeline of VGGT-SLAM-2-semantic.docx on the video behind a ``VideoEntity`` and keeps
every artefact next to the video's frames, in semantic-vggt-slam's own layout::

    {account_id}/images/{video_pk}/vggt/vggt_slam.json                 manifest + checkpoints
    {account_id}/images/{video_pk}/vggt/data/keyframes/frame_0001.jpg ...
    {account_id}/images/{video_pk}/vggt/data/pointclouds/frame_0001.npz ...
    {account_id}/images/{video_pk}/vggt/data/clip_features/frame_0001_clip.pt ...
    {account_id}/images/{video_pk}/vggt/data/frame_features/{frame_embeddings.npz,frame_tags.json}
    {account_id}/images/{video_pk}/vggt/data/fused_semantic_pointcloud.npz
    {account_id}/images/{video_pk}/vggt/data/navigation/{floor_plane,occupancy_grid}.npz, exports/...
    {account_id}/images/{video_pk}/vggt/output/{orthomosaic_approx,orthomosaic_approx_trajectory,occupancy_grid}.png,
    {account_id}/images/{video_pk}/vggt/output/scene_aligned.ply
    {account_id}/images/{video_pk}/corners/{1-bottom-left,...,4-bottom-right}.jpg  (shared with PUT /corners;
        reused when present, never copied under vggt/)
    {account_id}/images/{video_pk}/vggt/output/<search_term>/heatmaps/*.png, result.json, highlight.ply

Stages (in order): ``keyframes`` -> ``corners`` (the four survey-area corner frames, as ``PUT
/corners`` finds them; an optional extra whose failure does not stop the job) -> ``reconstruct`` (engine) -> ``occupancy`` -> ``clip_features``
-> ``frame_features`` (one whole-frame CLIP vector + fixed aerial tags per keyframe) -> ``fuse`` ->
``navigation`` -> ``query:<term>`` per search term. Each stage has a fingerprint of
its parameters and of the stages it depends on. The manifest is uploaded after every stage, so a
retry resumes at the first stage that is missing, failed or has a different fingerprint (a new
``voxel_size`` re-runs ``fuse`` onwards; a new search term runs only that query).

Gated by ``VGGT_ALLOWED``; the runtime (``requirements/vggt.txt``) is checked before the video is
downloaded. At most ``DVSA_VGGT_MAX_JOBS`` (default 1) jobs use the GPU at once. A job never
raises into the caller; failures are recorded in the manifest and the job state.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from django.conf import settings
from django.core.cache import cache

from core.azure.config import AzureEnvironmentConfig
from core.vggt_slam import aerial_tags

logger = logging.getLogger("apps.videos")

QUEUED, RUNNING, COMPLETED, FAILED, NONE = "queued", "running", "completed", "failed", "none"
MANIFEST = "vggt_slam.json"
# onepass: one VGGT pass over all keyframes. slam: VGGT-SLAM 2.0 submaps in a pose graph with
# SALAD loop closure (needs requirements/vggt-slam.txt and gtsam-develop; see docker/vggt).
ENGINES = {"onepass": "reconstruct_onepass.py", "slam": "reconstruct_slam.py"}
# Imported only by the slam engine's subprocess.
SLAM_MODULES = ("gtsam", "pytorch_lightning", "pytorch_metric_learning", "termcolor")
CLIP_MODEL = "ViT-L/14"
FRAME_FEATURES_DIR = "data/frame_features"
FRAME_EMBEDDINGS = f"{FRAME_FEATURES_DIR}/frame_embeddings.npz"
FRAME_TAGS = f"{FRAME_FEATURES_DIR}/frame_tags.json"
# Extras: a failure is recorded on the stage, and the rest of the job carries on without it.
OPTIONAL_STAGES = ("corners",)
_STATE_TTL = 24 * 3600
_LOG_TAIL = 15

_guard = threading.Lock()
_active: set = set()
_slots: Optional[threading.BoundedSemaphore] = None


class VggtUnavailable(RuntimeError):
    """The feature is disabled or its runtime is missing (HTTP 503)."""


class StageFailed(RuntimeError):
    pass


# ----------------------------------------------------------------------------- settings
def _setting(name: str, default):
    value = getattr(settings, name, default)
    return default if value in (None, "") else value


def _truthy(value) -> bool:
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def allowed() -> bool:
    return _truthy(_setting("VGGT_ALLOWED", "false"))


def engine() -> str:
    return str(_setting("DVSA_VGGT_ENGINE", "onepass")).strip().lower()


def default_voxel_size() -> float:
    return float(_setting("DVSA_VGGT_VOXEL_SIZE", 0.02))


def options(voxel_size: Optional[float] = None) -> Dict[str, Any]:
    eng = engine()
    # One pass holds every keyframe in GPU memory at once (60 fit in 8 GiB); the slam engine
    # holds one submap at a time, so it takes keyframes at the full rate for longer videos.
    frames = _setting("DVSA_VGGT_SLAM_MAX_FRAMES", 400) if eng == "slam" else _setting("DVSA_VGGT_MAX_FRAMES", 60)
    return dict(
        engine=eng,
        checkpoint=str(_setting("DVSA_VGGT_CHECKPOINT", "facebook/VGGT-1B-Commercial")),
        fps=float(_setting("DVSA_VGGT_FPS", 1.25)),
        max_frames=int(frames),
        voxel_size=float(voxel_size if voxel_size is not None else default_voxel_size()),
        precision=str(_setting("DVSA_VGGT_PRECISION", "bf16")).strip().lower(),
    )


def unavailable_reason() -> Optional[str]:
    """Why a job cannot run here (checked before any download), or ``None``."""
    from core.vggt_slam import runtime_missing  # noqa: PLC0415

    if not allowed():
        return "VGGT is disabled on this deployment (set VGGT_ALLOWED=true)"
    if engine() not in ENGINES:
        return f"DVSA_VGGT_ENGINE={engine()!r} is not implemented (available: {', '.join(ENGINES)})"
    missing = runtime_missing()
    if missing:
        return f"{missing} is not installed (pip install -r requirements/vggt.txt)"
    if engine() == "slam":
        missing = _first_missing(SLAM_MODULES)
        if missing:
            return (f"{missing} is not installed (the slam engine runs in docker/vggt, or: pip install -r "
                    "requirements/vggt-slam.txt and gtsam-develop)")
    if shutil.which("git") is None and not os.path.isdir(os.path.join(_home(), "vggt", ".git")):
        return "git is required to download the VGGT upstream repositories"
    return None


def _first_missing(modules) -> Optional[str]:
    import importlib.util  # noqa: PLC0415

    for name in modules:
        try:
            if importlib.util.find_spec(name) is None:
                return name
        except (ImportError, ValueError):
            return name
    return None


def _home() -> str:
    return str(_setting("DVSA_VGGT_HOME", os.path.join(str(settings.BASE_DIR), "models", "vggt")))


def _sas_hours() -> int:
    return int(_setting("DVSA_VGGT_SAS_HOURS", 24))


# ------------------------------------------------------------------------------ naming
def blob_prefix(account_id, video_pk) -> str:
    return f"{account_id}/images/{video_pk}/vggt"


def query_slug(query: str) -> str:
    """Folder name for a search term; must match query_and_visualize.py's ``query_slug``."""
    import re  # noqa: PLC0415

    return re.sub(r"[^a-z0-9_-]+", "_", query.strip().lower()).strip("_") or "query"


# ---------------------------------------------------------------------------- stages
def _fingerprint(name: str, params: Dict[str, Any], deps: List[str], fps: Dict[str, str]) -> str:
    body = json.dumps({"stage": name, "params": params, "deps": {d: fps[d] for d in deps}}, sort_keys=True)
    return hashlib.sha256(body.encode()).hexdigest()[:16]


def _reconstruct_params(opts: Dict[str, Any]) -> Dict[str, Any]:
    params = {"engine": opts["engine"], "checkpoint": opts["checkpoint"], "conf_percentile": 35.0,
              "precision": opts["precision"], "cameras": True}
    if opts["engine"] == "slam":  # onepass parameters (and so stored fingerprints) are unchanged
        params.update(SLAM_DEFAULTS)
    return params


# Points the occupancy and navigation stages load at most for the slam engine (one-pass loads ~6 M).
SLAM_MAX_POINTS = 8_000_000

# reconstruct_slam.py arguments: VGGT-SLAM's submap and retrieval defaults, the ORB/RANSAC loop
# check, and the loop guards measured on video 1 (LINEAGE.md): loop factors 10x looser than
# odometry, loops that disagree with the map by more than 50 dropped, height gate 1.5.
SLAM_DEFAULTS = {"submap_size": 16, "lc_thres": 0.95, "max_loops": 1, "min_inliers": 40,
                 "loop_sigma": 0.5, "loop_max_error": 50.0, "max_depth_ratio": 1.5}


def plan(opts: Dict[str, Any], queries: List[str]) -> List[Dict[str, Any]]:
    """Ordered stage specs with fingerprints for these options and search terms."""
    vs = opts["voxel_size"]
    # The slam engine keeps up to 400 keyframes (~38 M points); the stages that load every point
    # sample them down. One-pass (60 keyframes, ~6 M) is unchanged, and so are its fingerprints.
    cap = {"max_points": SLAM_MAX_POINTS} if opts["engine"] == "slam" else {}
    specs = [
        ("keyframes", {"fps": opts["fps"], "max_frames": opts["max_frames"]}, [],
         ["data/keyframes"]),
        # Survey-area corner frames (the /corners routine) from the source video; needs no GPU.
        ("corners", {"fps": 2.0, "width": 640}, [], []),
        ("reconstruct", _reconstruct_params(opts), ["keyframes"], ["data/pointclouds"]),
        ("occupancy", {"grid_res": 600, "obstacle_height": 0.025, "trajectory": True, "north_up": True, **cap},
         ["reconstruct"],
         ["output/orthomosaic_approx.png", "output/orthomosaic_approx_trajectory.png", "output/occupancy_grid.png",
          "output/scene_aligned.ply", "output/occupancy.json"]),
        ("clip_features", {"model": CLIP_MODEL}, ["keyframes"], ["data/clip_features"]),
        ("frame_features", {"model": CLIP_MODEL, "tags": aerial_tags.VERSION, "letterbox": True}, ["keyframes"],
         [FRAME_FEATURES_DIR]),
        ("fuse", {"voxel_size": vs}, ["reconstruct", "clip_features"], ["data/fused_semantic_pointcloud.npz"]),
        ("navigation", {"voxel_size": vs, "resolution": round(2.5 * vs, 6), "ortho_res": 600,
                        "trajectory": True, **cap}, ["fuse", "reconstruct"], ["data/navigation"]),
    ]
    for q in queries:
        slug = query_slug(q)
        specs.append((f"query:{slug}", {"query": q, "voxel_size": vs},
                      ["keyframes", "reconstruct", "clip_features", "fuse", "frame_features"], [f"output/{slug}"]))
    fps: Dict[str, str] = {}
    out = []
    for name, params, deps, outputs in specs:
        fps[name] = _fingerprint(name, params, deps, fps)
        out.append({"name": name, "params": params, "deps": deps, "outputs": outputs, "fingerprint": fps[name]})
    return out


def _stage_done(manifest: Dict[str, Any], spec: Dict[str, Any]) -> bool:
    st = (manifest.get("stages") or {}).get(spec["name"]) or {}
    return st.get("status") == COMPLETED and st.get("fingerprint") == spec["fingerprint"]


def pending_stages(manifest: Dict[str, Any], stages: List[Dict[str, Any]]) -> List[str]:
    return [s["name"] for s in stages if not _stage_done(manifest, s)]


# ------------------------------------------------------------------------------ state
def _state_key(account_id, video_pk) -> str:
    return f"vggt-slam:{account_id}:{video_pk}"


def get_state(account_id, video_pk) -> Dict[str, Any]:
    return cache.get(_state_key(account_id, video_pk)) or {"state": NONE}


def _set_state(account_id, video_pk, state: str, **extra) -> Dict[str, Any]:
    value = {"state": state, **extra}
    cache.set(_state_key(account_id, video_pk), value, _STATE_TTL)
    return value


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ------------------------------------------------------------------------- storage I/O
def _container_client(config: AzureEnvironmentConfig):
    from core.azure import blob as azure_blob  # noqa: PLC0415

    return azure_blob.service_client(config).get_container_client(config.input_container)


def load_manifest(config: AzureEnvironmentConfig, account_id, video_pk) -> Dict[str, Any]:
    """The stored manifest, or ``{}`` when none exists (or storage is unreachable)."""
    try:
        blob = _container_client(config).get_blob_client(f"{blob_prefix(account_id, video_pk)}/{MANIFEST}")
        if not blob.exists():
            return {}
        return json.loads(blob.download_blob().readall())
    except Exception as exc:  # noqa: BLE001 - treat as no checkpoint
        logger.info("vggt manifest unavailable: %s", exc)
        return {}


_CONTENT_TYPES = {".jpg": "image/jpeg", ".png": "image/png", ".json": "application/json",
                  ".yaml": "text/yaml", ".pgm": "image/x-portable-graymap"}


def _upload_paths(config, prefix: str, work_dir: str, rel_paths: List[str]) -> List[str]:
    """Upload files/directories (relative to ``work_dir``); return the uploaded relative files."""
    from azure.storage.blob import ContentSettings  # noqa: PLC0415

    container = _container_client(config)
    uploaded = []
    for rel in rel_paths:
        root = os.path.join(work_dir, *rel.split("/"))
        files = [root] if os.path.isfile(root) else [
            os.path.join(d, f) for d, _, names in os.walk(root) for f in sorted(names)]
        for path in files:
            name = os.path.relpath(path, work_dir).replace(os.sep, "/")
            ctype = _CONTENT_TYPES.get(os.path.splitext(name)[1].lower(), "application/octet-stream")
            with open(path, "rb") as fh:
                container.get_blob_client(f"{prefix}/{name}").upload_blob(
                    fh, overwrite=True, content_settings=ContentSettings(content_type=ctype))
            uploaded.append(name)
    return uploaded


class DownloadFailed(RuntimeError):
    """Some stored files could not be downloaded; the rest were, and stay cached for the next try."""

    def __init__(self, failed: Dict[str, str]):
        self.failed = failed
        names = ", ".join(sorted(failed))
        super().__init__(f"could not download {len(failed)} stored file(s): {names}")


def _download_files(config, prefix: str, work_dir: str, rel_files: List[str]) -> None:
    """Download each missing file. One failing file does not stop the others; failures are raised together."""
    container = _container_client(config)
    failed: Dict[str, str] = {}
    for name in rel_files:
        path = os.path.join(work_dir, *name.split("/"))
        if os.path.isfile(path):
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        part = f"{path}.part"  # a download cut short must not look like a finished file next time
        try:
            with open(part, "wb") as fh:
                container.get_blob_client(f"{prefix}/{name}").download_blob(max_concurrency=4).readinto(fh)
            os.replace(part, path)
        except Exception as exc:  # noqa: BLE001
            failed[name] = f"{type(exc).__name__}: {str(exc)[:200]}"
            logger.warning("vggt download of %s/%s failed: %s", prefix, name, failed[name])
        finally:
            if os.path.exists(part):
                os.remove(part)
    if failed:
        raise DownloadFailed(failed)


def _save_manifest(config, prefix: str, work_dir: str, manifest: Dict[str, Any]) -> None:
    manifest["updated_at"] = _now()
    with open(os.path.join(work_dir, MANIFEST), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=1)
    _upload_paths(config, prefix, work_dir, [MANIFEST])


def result_urls(config: AzureEnvironmentConfig, account_id, video_pk, manifest: Dict[str, Any]) -> Dict[str, str]:
    """Fresh read-SAS URLs for the headline outputs of completed stages."""
    from core.azure import blob as azure_blob  # noqa: PLC0415

    prefix = blob_prefix(account_id, video_pk)
    wanted = {"vggt_slam.json", "output/orthomosaic_approx.png", "output/orthomosaic_approx_trajectory.png",
              "output/occupancy_grid.png",
              "output/scene_aligned.ply", "data/fused_semantic_pointcloud.npz",
              "data/navigation/navigation.json",
              "data/navigation/exports/occupancy_map.png", "data/navigation/exports/occupancy_map.pgm",
              "data/navigation/exports/occupancy_map.yaml", "data/navigation/exports/orthomosaic_2d.png",
              "data/navigation/exports/orthomosaic_occupancy_overlay.png", FRAME_TAGS, FRAME_EMBEDDINGS}
    names = {MANIFEST} if manifest else set()
    for name, st in (manifest.get("stages") or {}).items():
        if st.get("status") != COMPLETED:
            continue
        for f in st.get("files") or []:
            if f in wanted or (name.startswith("query:") and f.rsplit("/", 1)[-1] in ("result.json", "highlight.ply")):
                names.add(f)
    return {n: azure_blob.read_sas_for_blob(config, f"{prefix}/{n}", ttl_hours=_sas_hours()) for n in sorted(names)}


# ---------------------------------------------------------------------------- corner frames
def corners_prefix(account_id, video_pk) -> str:
    """Folder of the four survey-area corner frames, shared with ``PUT /corners``."""
    return f"{account_id}/images/{video_pk}/corners"


def corners_blob_names(account_id, video_pk) -> Dict[str, str]:
    """Moniker (``bottom-left``, ``top-left``, ``top-right``, ``bottom-right``) -> blob name."""
    from core.azure.survey_corners import CORNER_LABELS  # noqa: PLC0415

    return {label.split("-", 1)[1]: f"{corners_prefix(account_id, video_pk)}/{label}.jpg"
            for label in CORNER_LABELS}


def corner_urls(config, account_id, video_pk) -> List[Dict[str, str]]:
    """Read links for the stored corner frames, ordered bottom-left, top-left, top-right, bottom-right."""
    from core.azure import blob as azure_blob  # noqa: PLC0415

    container = _container_client(config)
    return [{"label": moniker, "url": azure_blob.read_sas_for_blob(config, name, ttl_hours=_sas_hours())}
            for moniker, name in corners_blob_names(account_id, video_pk).items()
            if container.get_blob_client(name).exists()]


# ---------------------------------------------------------------------------- orthomosaic choice
ORTHO_APPROX = "output/orthomosaic_approx.png"
ODM_ORTHO = "orthomosaic.jpg"
# A flight path that crosses itself this often gives a fragmented top-down view from the 3D map.
ORTHO_MAX_CROSSINGS = 4
# Stitched vs 3D view: at least this many matching features means both show the same map.
ORTHO_MIN_MATCHES = 30
ORTHO_CHOICE = "orthomosaic_choice.json"
_ortho_lock = threading.Lock()


def path_crossings(points: List[List[float]]) -> int:
    """How many times a polyline crosses itself (proper crossings of non-adjacent segments)."""
    pts = [(float(p[0]), float(p[1])) for p in points or [] if p is not None and len(p) >= 2]
    segs = list(zip(pts, pts[1:]))

    def orient(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    n = 0
    for i, (p1, p2) in enumerate(segs):
        for q1, q2 in segs[i + 2:]:
            if orient(q1, q2, p1) * orient(q1, q2, p2) < 0 and orient(p1, p2, q1) * orient(p1, p2, q2) < 0:
                n += 1
    return n


def orthomosaic_quality(manifest: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Whether the 3D map's top-down view is coherent, judged by its stored flight path, or ``None``."""
    occ = (manifest.get("stages") or {}).get("occupancy") or {}
    if occ.get("status") != COMPLETED:
        return None
    pixels = ((occ.get("summary") or {}).get("trajectory") or {}).get("pixels_xy")
    if not pixels or len(pixels) < 4:
        return None
    crossings = path_crossings(pixels)
    if (manifest.get("engine") or (manifest.get("params") or {}).get("engine")) == "slam":
        # The pose graph keeps a SLAM path continuous, and its ~400 keyframes trace every pass of a
        # back-and-forth survey, which really does cross itself: crossings do not mean fragments.
        return {"crossings": crossings, "coherent": None, "reason": None}
    coherent = crossings < ORTHO_MAX_CROSSINGS
    reason = None if coherent else (f"The flight path crosses itself {crossings} times, so the top-down view "
                                    "from the 3D map is fragmented.")
    return {"crossings": crossings, "coherent": coherent, "reason": reason}


def orthomosaic_agreement(stitched: bytes, approx: bytes, long_edge: int = 900) -> Dict[str, Any]:
    """How well the stitched orthomosaic matches the 3D map's top-down view.

    SIFT features on both images at the same working size, ratio-tested, then a RANSAC similarity
    fit; ``matches`` is the inlier count. The 3D view may be mirrored, so both ways are tried.
    Measured: video 2 (same map) 131, video 1 (fragmented 3D) 7, video 3 (failed stitch) 4.
    """
    import cv2  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    def load(data):
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("unreadable image")
        h, w = img.shape[:2]
        s_ = long_edge / max(h, w)
        img = cv2.resize(img, (max(1, int(w * s_)), max(1, int(h * s_))),
                         interpolation=cv2.INTER_AREA if s_ < 1 else cv2.INTER_CUBIC)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        nodata = ((hsv[..., 2] > 235) & (hsv[..., 1] < 20)) | (hsv[..., 2] < 12)
        mask = cv2.erode((~nodata).astype(np.uint8) * 255, np.ones((5, 5), np.uint8))
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), mask

    sift = cv2.SIFT_create(4000)
    ga, ma = load(stitched)
    gb, mb = load(approx)
    ka, da = sift.detectAndCompute(ga, ma)
    best = {"matches": 0, "mirrored": False}
    for mirrored in (False, True):
        g2, m2 = (cv2.flip(gb, 1), cv2.flip(mb, 1)) if mirrored else (gb, mb)
        kb, db = sift.detectAndCompute(g2, m2)
        if da is None or db is None or len(da) < 2 or len(db) < 2:
            continue
        good = [m[0] for m in cv2.BFMatcher().knnMatch(da, db, k=2)
                if len(m) == 2 and m[0].distance < 0.8 * m[1].distance]
        if len(good) < 8:
            continue
        src = np.float32([ka[m.queryIdx].pt for m in good])
        dst = np.float32([kb[m.trainIdx].pt for m in good])
        _, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=8.0)
        n = int(inliers.sum()) if inliers is not None else 0
        if n > best["matches"]:
            best = {"matches": n, "mirrored": mirrored}
    return best


def choose_orthomosaic(manifest: Dict[str, Any], urls: Dict[str, str], odm_url: Optional[str],
                       agreement: Optional[Callable[[], Optional[Dict[str, Any]]]] = None
                       ) -> Optional[Dict[str, Any]]:
    """The better of the two orthomosaics for this video, decided per video.

    ``urls`` are the job's minted result URLs; ``odm_url`` is the stitched ``orthomosaic.jpg``
    (``/orthomosaic``) when it exists; ``agreement`` lazily returns :func:`orthomosaic_agreement`
    (only called when both images exist and the 3D view is coherent). Rules:

    1. only one exists -> that one;
    2. the 3D view is poor (flight path crosses itself) -> stitched;
    3. the stitched image matches the 3D view -> stitched (same map, far higher resolution);
    4. otherwise the stitched build failed (smeared / wrong geometry) -> 3D view.
    """
    quality = orthomosaic_quality(manifest)
    vggt_url = urls.get(ORTHO_APPROX)
    stitched = {"source": "odm", "file": ODM_ORTHO, "url": odm_url, "quality": quality}
    three_d = {"source": "vggt", "file": ORTHO_APPROX, "url": vggt_url, "quality": quality}
    if not (vggt_url and odm_url):
        if odm_url:
            return {**stitched, "rule": "only", "reason": None}
        if vggt_url:
            return {**three_d, "rule": "only", "reason": (quality or {}).get("reason")}
        return None
    if quality and quality.get("coherent") is False:
        return {**stitched, "rule": "3d_poor", "replaced": True,
                "reason": f"{quality['reason']} The stitched orthomosaic is shown instead."}
    agree = agreement() if agreement else None
    if agree is None:  # comparison unavailable this time: the 3D view is geometrically sound
        return {**three_d, "rule": "unchecked", "reason": None}
    n = agree.get("matches", 0)
    if n >= ORTHO_MIN_MATCHES:
        return {**stitched, "rule": "agrees", "replaced": True, "agreement": agree,
                "reason": (f"The stitched orthomosaic matches the 3D map ({n} matching features) "
                           "at a much higher resolution, so it is shown.")}
    return {**three_d, "rule": "disagrees", "agreement": agree,
            "reason": (f"The stitched orthomosaic does not match the 3D map (only {n} matching "
                       "features), so the 3D view is shown.")}


def _blob_etag(container, name: str) -> Optional[str]:
    try:
        return str(container.get_blob_client(name).get_blob_properties().etag)
    except Exception:  # noqa: BLE001 - missing blob or no access
        return None


def stored_agreement(config, account_id, video_pk) -> Optional[Dict[str, Any]]:
    """:func:`orthomosaic_agreement` for this video, computed once per pair of image versions.

    Cached in ``vggt/orthomosaic_choice.json`` keyed by both blobs' ETags, so the few-second
    comparison runs again only after either image is rebuilt. ``None`` if it cannot be computed.
    """
    from core.azure.orthomosaic import orthomosaic_blob_name  # noqa: PLC0415

    prefix = blob_prefix(account_id, video_pk)
    stitched_name = orthomosaic_blob_name(account_id, video_pk)
    approx_name = f"{prefix}/{ORTHO_APPROX}"
    cache_name = f"{prefix}/{ORTHO_CHOICE}"
    try:
        container = _container_client(config)
        key = {"stitched_etag": _blob_etag(container, stitched_name),
               "approx_etag": _blob_etag(container, approx_name)}
        if not all(key.values()):
            return None
        with _ortho_lock:
            cached = _read_blob_json(config, cache_name) or {}
            if all(cached.get(k) == v for k, v in key.items()) and cached.get("agreement"):
                return cached["agreement"]
            agree = orthomosaic_agreement(container.get_blob_client(stitched_name).download_blob().readall(),
                                          container.get_blob_client(approx_name).download_blob().readall())
            container.get_blob_client(cache_name).upload_blob(
                json.dumps({**key, "agreement": agree, "checked_at": _now()}).encode(), overwrite=True)
            return agree
    except Exception as exc:  # noqa: BLE001
        logger.info("orthomosaic comparison for video %s failed: %s", video_pk, exc)
        return None


def _odm_url(config, account_id, video_pk) -> Optional[str]:
    try:
        from apps.videos import orthomosaic_jobs  # noqa: PLC0415

        return orthomosaic_jobs.result_url(config, account_id, video_pk)
    except Exception as exc:  # noqa: BLE001
        logger.info("stitched orthomosaic lookup failed: %s", exc)
        return None


# ---------------------------------------------------------------------------- running
def _semaphore() -> threading.BoundedSemaphore:
    global _slots
    with _guard:
        if _slots is None:
            _slots = threading.BoundedSemaphore(max(1, int(_setting("DVSA_VGGT_MAX_JOBS", 1))))
        return _slots


def run_script(script: str, args: List[str], *, cwd: str, pythonpath: List[str]) -> str:
    """Run a pipeline script with dvsa-api's interpreter; return the stdout tail."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([*pythonpath, env.get("PYTHONPATH", "")]).strip(os.pathsep)
    env.setdefault("PYTHONIOENCODING", "utf-8")
    timeout = int(_setting("DVSA_VGGT_STAGE_TIMEOUT_S", 3600))
    try:
        proc = subprocess.run([sys.executable, script, *args], cwd=cwd, env=env, capture_output=True,
                              text=True, encoding="utf-8", errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise StageFailed(f"{os.path.basename(script)} timed out after {timeout}s") from exc
    tail = "\n".join((proc.stdout or "").strip().splitlines()[-_LOG_TAIL:])
    if proc.returncode != 0:
        lines = (proc.stderr or proc.stdout or "").strip().splitlines()
        # Lead with the final exception line; the traceback tail follows for the manifest.
        raise StageFailed(f"{os.path.basename(script)} exited with {proc.returncode}: "
                          f"{lines[-1] if lines else ''}\n" + "\n".join(lines[-_LOG_TAIL:-1]))
    return tail


def _stage_runners(ctx: Dict[str, Any]) -> Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]]:
    from core.vggt_slam import keyframes, lineage  # noqa: PLC0415

    w = ctx["work_dir"]

    def p(*parts):
        return os.path.join(w, *parts)

    def script(name, args, pythonpath=()):
        return {"log_tail": run_script(lineage.script_path(name), args, cwd=w, pythonpath=list(pythonpath))}

    def _keyframes(spec):
        shutil.rmtree(p("data", "keyframes"), ignore_errors=True)
        video = ctx["fetch_video"]()
        return {"summary": keyframes.extract_keyframes(video, p("data", "keyframes"), fps=spec["params"]["fps"],
                                                       max_frames=spec["params"]["max_frames"])}

    def _corners(spec):
        # The corner frames never change for a video: reuse the ones PUT /corners stored, else
        # extract them once into that same folder. Nothing is written under vggt/.
        from azure.storage.blob import ContentSettings  # noqa: PLC0415

        from core.azure.survey_corners import extract_corner_frames  # noqa: PLC0415

        container = _container_client(ctx["config"])
        names = corners_blob_names(ctx["account_id"], ctx["video_pk"])
        if all(container.get_blob_client(n).exists() for n in names.values()):
            return {"summary": {"corners": len(names), "reused": True}}
        frames = extract_corner_frames(ctx["fetch_video"](), fps=spec["params"]["fps"],
                                       width=spec["params"]["width"])
        folder = corners_prefix(ctx["account_id"], ctx["video_pk"])
        for label, jpg, _meta in frames:
            container.get_blob_client(f"{folder}/{label}.jpg").upload_blob(
                jpg, overwrite=True, content_settings=ContentSettings(content_type="image/jpeg"))
        from . import ledger  # noqa: PLC0415

        ledger.record(ctx["account_id"], ctx["video_pk"], "corners", f"{folder}/", producer="vggt-slam",
                      items=len(frames))
        return {"summary": {"corners": len(frames)}}

    def _reconstruct(spec):
        shutil.rmtree(p("data", "pointclouds"), ignore_errors=True)
        prm = spec["params"]
        args = ["--keyframes", p("data", "keyframes"), "--pointclouds", p("data", "pointclouds"),
                "--checkpoint", prm["checkpoint"], "--conf_percentile", str(prm["conf_percentile"]),
                "--precision", prm["precision"]]
        paths = [ctx["checkouts"]["vggt"]["path"]]
        if prm["engine"] == "slam":
            for key in SLAM_DEFAULTS:
                args += [f"--{key}", str(prm[key])]
            paths += [ctx["checkouts"]["vggt-slam"]["path"], ctx["checkouts"]["salad"]["path"]]
        return script(ENGINES[prm["engine"]], args, paths)

    def _occupancy(spec):
        prm = spec["params"]
        return script("occupancy_from_pointclouds.py",
                      ["--pointclouds", p("data", "pointclouds"), "--output", p("output"),
                       "--grid_res", str(prm["grid_res"]), "--obstacle_height", str(prm["obstacle_height"]),
                       *_cap_args(prm)])

    def _clip(spec):
        shutil.rmtree(p("data", "clip_features"), ignore_errors=True)
        return script("extract_dense_clip.py",
                      ["--input_dir", p("data", "keyframes"), "--output_dir", p("data", "clip_features")])

    def _frame_features(spec):
        shutil.rmtree(p(*FRAME_FEATURES_DIR.split("/")), ignore_errors=True)
        return script("frame_features.py",
                      ["--input_dir", p("data", "keyframes"), "--output_dir", p(*FRAME_FEATURES_DIR.split("/"))],
                      [str(settings.BASE_DIR)])  # imports core.vggt_slam.aerial_tags

    def _fuse(spec):
        upstream = ctx["checkouts"]["semantic-vggt-slam"]["path"]
        return {"log_tail": run_script(
            os.path.join(upstream, *lineage.UPSTREAM_SCRIPTS["lift_and_fuse.py"]["path"].split("/")),
            ["--npz_dir", p("data", "pointclouds"), "--pt_dir", p("data", "clip_features"),
             "--output", p("data", "fused_semantic_pointcloud.npz"),
             "--voxel_size", str(spec["params"]["voxel_size"])], cwd=w, pythonpath=[])}

    def _navigation(spec):
        shutil.rmtree(p("data", "navigation"), ignore_errors=True)
        return script("navigation_pipeline.py",
                      ["--fused", p("data", "fused_semantic_pointcloud.npz"), "--output_dir", p("data", "navigation"),
                       "--voxel_size", str(spec["params"]["voxel_size"]),
                       "--resolution", str(spec["params"]["resolution"]),
                       "--pointclouds", p("data", "pointclouds"), "--ortho_res", str(spec["params"]["ortho_res"]),
                       *_cap_args(spec["params"])])

    def _query(spec):
        prm = spec["params"]
        shutil.rmtree(p("output", query_slug(prm["query"])), ignore_errors=True)
        return script("query_and_visualize.py", query_args(w, prm["query"], p("output"), prm["voxel_size"]))

    return {"keyframes": _keyframes, "corners": _corners, "reconstruct": _reconstruct, "occupancy": _occupancy,
            "clip_features": _clip, "frame_features": _frame_features, "fuse": _fuse, "navigation": _navigation,
            "query": _query}


def _cap_args(params: Dict[str, Any]) -> List[str]:
    return ["--max_points", str(params["max_points"])] if params.get("max_points") else []


def query_args(root: str, term: str, output_dir: str, voxel_size) -> List[str]:
    """Arguments of query_and_visualize.py over the inputs under ``root``.

    ``--frame_features`` is passed only when the whole-frame vectors exist, so a reconstruction
    made before the ``frame_features`` stage is searched exactly as before.
    """
    p = lambda *parts: os.path.join(root, *parts)  # noqa: E731
    args = ["--fused", p("data", "fused_semantic_pointcloud.npz"), "--pt_dir", p("data", "clip_features"),
            "--kf_dir", p("data", "keyframes"), "--npz_dir", p("data", "pointclouds"),
            "--query", term, "--output_dir", output_dir, "--voxel_size", str(voxel_size), "--no_visualize"]
    emb = p(*FRAME_EMBEDDINGS.split("/"))
    if os.path.isfile(emb):
        args += ["--frame_features", emb]
    return args


def _summary_file(work_dir: str, spec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The JSON summary a stage writes (if any), for the manifest."""
    candidates = {"reconstruct": "data/pointclouds/reconstruction.json", "occupancy": "output/occupancy.json",
                  "navigation": "data/navigation/navigation.json"}
    rel = candidates.get(spec["name"])
    if spec["name"].startswith("query:"):
        rel = f"{spec['outputs'][0]}/result.json"
    path = os.path.join(work_dir, *rel.split("/")) if rel else None
    if path and os.path.isfile(path):
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        if spec["name"].startswith("query:"):
            data = {k: data.get(k) for k in ("highlighted", "selected_points", "centroid", "best_cluster")}
        return data
    return None


def _checkouts(engine_name: str = "onepass") -> Dict[str, Dict[str, str]]:
    from core.vggt_slam import lineage, upstream  # noqa: PLC0415

    hours = float(_setting("DVSA_VGGT_UPDATE_HOURS", 24))
    out = {}
    for name, repo in lineage.repos_for(engine_name).items():
        ref = str(_setting(repo["ref_setting"], repo.get("default_ref", "main")))
        out[name] = upstream.ensure_checkout(name, repo["url"], ref, _home(), hours)
    return out


def run_job(account_id, video_pk, source_url: str, *, voxel_size: Optional[float] = None,
            queries: Optional[List[str]] = None, force: bool = False) -> Dict[str, Any]:
    """Run (or resume) the pipeline for one video. Never raises; returns the final state."""
    from core.azure import blob as azure_blob  # noqa: PLC0415
    from core.vggt_slam import lineage  # noqa: PLC0415

    from .vehicles import fresh_source_url  # noqa: PLC0415 - reuse, unchanged

    key = (str(account_id), str(video_pk))
    persistent_root = str(_setting("DVSA_VGGT_WORK_DIR", ""))
    work_dir = None
    manifest: Dict[str, Any] = {}
    previous: Dict[str, Optional[Dict[str, Any]]] = {}  # stage records before this run replaced them
    current = None
    config = None
    prefix = blob_prefix(account_id, video_pk)
    try:
        with _semaphore():
            _set_state(account_id, video_pk, RUNNING, stage="setup")
            reason = unavailable_reason()
            if reason:
                raise VggtUnavailable(reason)
            config = AzureEnvironmentConfig.from_settings()
            opts = options(voxel_size)
            stages = plan(opts, list(queries or []))
            if persistent_root:
                work_dir = os.path.join(persistent_root, f"{account_id}-{video_pk}")
                if force:
                    shutil.rmtree(work_dir, ignore_errors=True)
                os.makedirs(work_dir, exist_ok=True)
            else:
                work_dir = tempfile.mkdtemp(prefix="dvsa-vggt-")

            manifest = {} if force else load_manifest(config, account_id, video_pk)
            manifest.update(version=1, engine=opts["engine"], account_id=str(account_id), video_pk=str(video_pk),
                            blob_prefix=prefix, state=RUNNING, error=None, started_at=_now())
            manifest.setdefault("stages", {})
            manifest["params"] = {**opts, "queries": list(queries or [])}

            checkouts = _checkouts(opts["engine"])
            manifest["upstream"] = {n: {k: c[k] for k in ("url", "ref", "commit")} for n, c in checkouts.items()}
            drift = lineage.drift({n: c["path"] for n, c in checkouts.items()})
            manifest["lineage"] = {"scripts_version": lineage.SCRIPTS_VERSION, "drift": drift}
            if drift:
                logger.warning("vggt vendored scripts differ from upstream: %s", drift)

            video_holder: Dict[str, str] = {}

            def fetch_video() -> str:
                if "path" not in video_holder:
                    path = os.path.join(work_dir, "source.mp4")
                    if not os.path.isfile(path):
                        tmp = azure_blob.download_blob_to_temp(fresh_source_url(config, source_url))
                        shutil.move(tmp, path)
                    video_holder["path"] = path
                return video_holder["path"]

            ctx = {"work_dir": work_dir, "checkouts": checkouts, "fetch_video": fetch_video,
                   "config": config, "account_id": account_id, "video_pk": video_pk}
            runners = _stage_runners(ctx)
            by_name = {s["name"]: s for s in stages}

            def ensure_local(name: str) -> None:
                st = manifest["stages"].get(name) or {}
                _download_files(config, prefix, work_dir, st.get("files") or [])

            executed: set = set()
            for spec in stages:
                current = spec["name"]
                if _stage_done(manifest, spec) and not executed.intersection(spec["deps"]):
                    continue
                executed.add(current)
                previous[current] = manifest["stages"].get(current)
                for dep in spec["deps"]:
                    if _stage_done(manifest, by_name[dep]):
                        ensure_local(dep)
                _set_state(account_id, video_pk, RUNNING, stage=current)
                t0 = time.perf_counter()
                manifest["stages"][current] = {"status": RUNNING, "fingerprint": spec["fingerprint"],
                                               "params": spec["params"], "started_at": _now()}
                _save_manifest(config, prefix, work_dir, manifest)
                runner = runners["query" if current.startswith("query:") else current]
                if current in OPTIONAL_STAGES:
                    try:
                        result = runner(spec) or {}
                    except Exception as exc:  # noqa: BLE001 - an extra must not stop the job
                        logger.warning("vggt-slam optional stage %s for video %s failed: %s", current, video_pk, exc)
                        old = previous.pop(current, None)
                        manifest["stages"][current] = (
                            {**old, "rerun_error": str(exc)[:1000], "rerun_failed_at": _now()}
                            if old and old.get("status") == COMPLETED
                            else {**manifest["stages"][current], "status": FAILED, "error": str(exc)[:1000]})
                        _save_manifest(config, prefix, work_dir, manifest)
                        continue
                else:
                    result = runner(spec) or {}
                previous.pop(current, None)  # uploading replaces the stored outputs
                files = _upload_paths(config, prefix, work_dir, spec["outputs"])
                manifest["stages"][current].update(
                    status=COMPLETED, completed_at=_now(), seconds=round(time.perf_counter() - t0, 2),
                    files=files, summary=result.get("summary") or _summary_file(work_dir, spec),
                    log_tail=result.get("log_tail"))
                _save_manifest(config, prefix, work_dir, manifest)
            current = None
            manifest.update(state=COMPLETED, completed_at=_now())
            _save_manifest(config, prefix, work_dir, manifest)
            logger.info("vggt-slam for video %s completed (%s)", video_pk, prefix)
            from . import ledger  # noqa: PLC0415

            # A map search re-runs the job but only its query stage: the map itself is unchanged, so
            # it is described again without marking what was built from it.
            rebuilt = any(not name.startswith("query:") for name in executed)
            ledger.record(account_id, video_pk, "reconstruction", f"{prefix}/", producer="vggt-slam",
                          params={k: v for k, v in manifest["params"].items() if k != "queries"},
                          items=sum(len(s.get("files") or []) for s in manifest["stages"].values()),
                          rebuilt=rebuilt)
            return _set_state(account_id, video_pk, COMPLETED, blob_prefix=prefix,
                              urls=result_urls(config, account_id, video_pk, manifest))
    except Exception as exc:  # noqa: BLE001 - must never impact the rest of the system
        unavailable = isinstance(exc, VggtUnavailable) or type(exc).__name__ == "UpstreamUnavailable"
        logger.warning("vggt-slam for video %s %s at stage %s: %s", video_pk,
                       "unavailable" if unavailable else "failed", current, exc)
        if manifest and config is not None and work_dir:
            try:
                old = previous.get(current) if current else None
                if old and old.get("status") == COMPLETED and old.get("files"):
                    # A re-run (e.g. a newer pipeline version on a host without the GPU runtime)
                    # failed before uploading anything, so the stored outputs are intact and stay
                    # usable (searches, chat). Keep the completed record; note the failure beside it.
                    manifest["stages"][current] = {**old, "rerun_error": str(exc)[:1000],
                                                   "rerun_failed_at": _now()}
                elif current and current in manifest.get("stages", {}):
                    manifest["stages"][current].update(status=FAILED, error=str(exc)[:1000])
                manifest.update(state=FAILED, error=str(exc)[:1000])
                _save_manifest(config, prefix, work_dir, manifest)
            except Exception as save_exc:  # noqa: BLE001
                logger.info("vggt manifest save after failure failed: %s", save_exc)
        return _set_state(account_id, video_pk, FAILED, stage=current, reason=str(exc)[:500],
                          unavailable=unavailable)
    finally:
        if work_dir and not persistent_root:
            shutil.rmtree(work_dir, ignore_errors=True)
        with _guard:
            _active.discard(key)


def status(account_id, video_pk, config: Optional[AzureEnvironmentConfig] = None) -> Dict[str, Any]:
    """Job state merged with the stored manifest (survives restarts / other workers)."""
    state = dict(get_state(account_id, video_pk))
    try:
        config = config or AzureEnvironmentConfig.from_settings()
        manifest = load_manifest(config, account_id, video_pk)
    except Exception as exc:  # noqa: BLE001
        logger.info("vggt status lookup failed: %s", exc)
        return state
    if not manifest:
        return state
    if state["state"] not in (QUEUED, RUNNING):
        state["state"] = manifest.get("state") or NONE
        if manifest.get("error"):
            state.setdefault("reason", manifest["error"])
    state["blob_prefix"] = blob_prefix(account_id, video_pk)
    state["stages"] = {n: {k: s.get(k) for k in ("status", "seconds", "summary", "error", "rerun_error")
                           if s.get(k) is not None}
                       for n, s in (manifest.get("stages") or {}).items()}
    state["params"] = manifest.get("params")
    state["upstream"] = manifest.get("upstream")
    state["lineage"] = manifest.get("lineage")
    try:
        state["urls"] = result_urls(config, account_id, video_pk, manifest)
    except Exception as exc:  # noqa: BLE001
        logger.info("vggt url minting failed: %s", exc)
    urls = state.get("urls") or {}
    odm_url = _odm_url(config, account_id, video_pk)
    if odm_url and "urls" in state:
        state["urls"][ODM_ORTHO] = odm_url
    state["orthomosaic"] = choose_orthomosaic(manifest, urls, odm_url,
                                              lambda: stored_agreement(config, account_id, video_pk))
    try:
        state["corners"] = corner_urls(config, account_id, video_pk)
    except Exception as exc:  # noqa: BLE001
        logger.info("corner frame lookup failed: %s", exc)
    from . import ledger  # noqa: PLC0415

    state.update(ledger.freshness(account_id, video_pk, "reconstruction"))
    return state


def start_job(account_id, video_pk, source_url: Optional[str], *, voxel_size: Optional[float] = None,
              queries: Optional[List[str]] = None, force: bool = False, wait: bool = False,
              config: Optional[AzureEnvironmentConfig] = None) -> Dict[str, Any]:
    """Start (or reuse) the background job for a video; returns the current state immediately.

    Returns the stored result without starting anything when every requested stage is already
    complete with the same fingerprint (unless ``force``). With ``wait=True`` the job runs inline.
    """
    if not source_url:
        return {"state": FAILED, "reason": "no source video url"}
    key = (str(account_id), str(video_pk))
    with _guard:
        busy = key in _active
    if busy:
        return get_state(account_id, video_pk)
    if not force:
        try:
            config = config or AzureEnvironmentConfig.from_settings()
            manifest = load_manifest(config, account_id, video_pk)
        except Exception as exc:  # noqa: BLE001
            logger.info("vggt manifest lookup failed: %s", exc)
            manifest = {}
        if manifest and not pending_stages(manifest, plan(options(voxel_size), list(queries or []))):
            return {**status(account_id, video_pk, config), "state": COMPLETED, "cached": True}
    with _guard:
        if key in _active:
            return get_state(account_id, video_pk)
        _active.add(key)
    _set_state(account_id, video_pk, QUEUED)
    kwargs = dict(voxel_size=voxel_size, queries=queries, force=force)
    if wait:
        return run_job(account_id, video_pk, source_url, **kwargs)
    try:
        threading.Thread(target=run_job, args=(account_id, video_pk, source_url), kwargs=kwargs,
                         name=f"vggt-slam-{video_pk}", daemon=True).start()
    except Exception as exc:  # noqa: BLE001
        with _guard:
            _active.discard(key)
        return _set_state(account_id, video_pk, FAILED, reason=str(exc)[:500])
    return get_state(account_id, video_pk)


# ----------------------------------------------------------------------- scene search
# Text search over a finished reconstruction, used by PUT /vggt-slam/ with ``queries`` and by the
# chat (``core.azure.agents``). It is independent of the per-video job lock and of Azure AI
# Search: a stored result is read straight from blob storage; a new term runs the query script
# in a worker thread against inputs cached in the system temp folder (last few videos only),
# then stores ``output/<term>/`` plus a ``query.json`` fingerprint next to the job's outputs.
SEARCH_CORE_STAGES = ("keyframes", "reconstruct", "clip_features", "fuse")
# Used when completed; a reconstruction made before they existed is searched exactly as before.
SEARCH_OPTIONAL_STAGES = ("frame_features",)
_SEARCH_CACHE_VIDEOS = 2
_SEARCH_SIDECAR = "query.json"
_search_pool = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="vggt-search")
_search_guard = threading.Lock()
_search_inflight: Dict[tuple, concurrent.futures.Future] = {}
_cache_locks: Dict[str, threading.Lock] = {}
_HEATMAP_RE = re.compile(r"rank(\d+)_(.+)\.png$")


def _search_cache_root() -> str:
    return os.path.join(tempfile.gettempdir(), "dvsa-vggt-cache")


def _manifest_options(manifest: Dict[str, Any]) -> Dict[str, Any]:
    """The options a stored reconstruction was built with (fingerprints are derived from them)."""
    params = manifest.get("params") or {}
    opts = options(params.get("voxel_size"))
    opts.update({k: params[k] for k in ("engine", "checkpoint", "fps", "max_frames", "precision")
                 if params.get(k) is not None})
    return opts


def _search_spec(opts: Dict[str, Any], term: str, manifest: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The query stage for ``term``, fingerprinted on the stored reconstruction's own stages.

    A pipeline change that adds an output (e.g. ``cameras.json``) changes the planned fingerprints
    but not the stored point clouds, CLIP features or fused cloud a search reads; using the
    stored fingerprints keeps older reconstructions searchable and their stored results valid.
    """
    spec = plan(opts, [term])[-1]
    if not manifest:
        return spec
    stages = manifest.get("stages") or {}
    # An optional input that was never built is not a dependency of this search: the fingerprint
    # then equals the one stored before that input existed, so earlier results stay valid.
    deps = [d for d in spec["deps"]
            if d not in SEARCH_OPTIONAL_STAGES or (stages.get(d) or {}).get("status") == COMPLETED]
    stored = {d: (stages.get(d) or {}).get("fingerprint") for d in deps}
    if all(stored.values()):
        spec = {**spec, "deps": deps, "fingerprint": _fingerprint(spec["name"], spec["params"], deps, stored)}
    return spec


def search_ready(manifest: Dict[str, Any], opts: Optional[Dict[str, Any]] = None) -> Optional[str]:
    """``None`` when the stages a text search needs are complete, else why not.

    Only completion counts: a search reads the stored outputs of these stages, which stay valid
    when a later pipeline version adds outputs (and so new fingerprints) to them.
    """
    if not manifest:
        return "no 3D reconstruction exists for this video"
    stored = manifest.get("stages") or {}
    for name in SEARCH_CORE_STAGES:
        if (stored.get(name) or {}).get("status") != COMPLETED:
            return f"the 3D reconstruction is not finished (stage {name})"
    return None


def _read_blob_json(config, name: str) -> Optional[Dict[str, Any]]:
    try:
        blob = _container_client(config).get_blob_client(name)
        if not blob.exists():
            return None
        return json.loads(blob.download_blob().readall())
    except Exception as exc:  # noqa: BLE001
        logger.info("vggt search blob %s unreadable: %s", name, exc)
        return None


def _frame_time(frame_id: str, interval_s: Optional[float]) -> Optional[float]:
    digits = re.findall(r"\d+", frame_id)
    if not digits or not interval_s:
        return None
    return round((int(digits[-1]) - 1) * float(interval_s), 1)  # frame_0001 is at t = 0


def _summarize_search(term: str, slug: str, data: Dict[str, Any], manifest: Dict[str, Any],
                      files: List[str], cached: bool) -> Dict[str, Any]:
    kf = ((manifest.get("stages") or {}).get("keyframes") or {}).get("summary") or {}
    interval, duration = kf.get("interval_s"), kf.get("duration_s")
    frame_matches = [{"frame": m["frame_id"], "t": _frame_time(m["frame_id"], interval),
                      "score": m.get("score"), "rank": m.get("rank")}
                     for m in data.get("frame_matches") or [] if m.get("frame_id")]
    matches = []
    for name in data.get("heatmaps") or []:
        m = _HEATMAP_RE.match(name)
        if m:
            matches.append({"rank": int(m.group(1)), "frame": m.group(2), "t": _frame_time(m.group(2), interval),
                            "heatmap": f"output/{slug}/heatmaps/{name}"})
    matches.sort(key=lambda x: x["rank"])
    return {"term": term, "slug": slug, "state": COMPLETED, "cached": cached,
            "highlighted": data.get("highlighted"), "selected_points": data.get("selected_points"),
            "centroid": data.get("centroid"), "guide_frames": data.get("guide_frames") or [],
            "matches": matches, "frame_matches": frame_matches, "interval_s": interval, "duration_s": duration,
            "files": files}


def _stored_frame_tags(config, prefix: str, manifest: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    st = (manifest.get("stages") or {}).get("frame_features") or {}
    if st.get("status") != COMPLETED or FRAME_TAGS not in (st.get("files") or []):
        return None
    return _read_blob_json(config, f"{prefix}/{FRAME_TAGS}")


def tag_matches(term: str, frame_tags: Optional[Dict[str, Any]], manifest: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Keyframes whose stored aerial tags match ``term`` (every one, even a single frame), with times."""
    interval = (((manifest.get("stages") or {}).get("keyframes") or {}).get("summary") or {}).get("interval_s")
    return [{**m, "t": _frame_time(m["frame"], interval)} for m in aerial_tags.match_frames(term, frame_tags)]


def _cached_search(config, prefix: str, manifest: Dict[str, Any], spec: Dict[str, Any],
                   term: str) -> Optional[Dict[str, Any]]:
    """A stored result for this term and reconstruction (job stage or earlier search), or ``None``."""
    slug = query_slug(term)
    files = None
    st = (manifest.get("stages") or {}).get(spec["name"]) or {}
    if st.get("status") == COMPLETED and st.get("fingerprint") == spec["fingerprint"]:
        files = st.get("files") or []
    else:
        side = _read_blob_json(config, f"{prefix}/output/{slug}/{_SEARCH_SIDECAR}")
        if side and side.get("fingerprint") == spec["fingerprint"]:
            files = side.get("files") or []
    if files is None:
        return None
    data = _read_blob_json(config, f"{prefix}/output/{slug}/result.json")
    if data is None:
        return None
    return _summarize_search(term, slug, data, manifest, files, cached=True)


def _cache_lock(key: str) -> threading.Lock:
    with _search_guard:
        return _cache_locks.setdefault(key, threading.Lock())


def _prune_search_cache(root: str, keep: str) -> None:
    try:
        dirs = sorted((os.path.join(root, d) for d in os.listdir(root)), key=os.path.getmtime, reverse=True)
    except OSError:
        return
    for path in dirs[_SEARCH_CACHE_VIDEOS:]:
        name = os.path.basename(path)
        lock = _cache_lock(name)
        if name != keep and lock.acquire(blocking=False):
            try:
                shutil.rmtree(path, ignore_errors=True)
            finally:
                lock.release()


def _run_search(config, account_id, video_pk, manifest: Dict[str, Any], opts: Dict[str, Any],
                spec: Dict[str, Any], term: str) -> Dict[str, Any]:
    """Run one query over cached inputs and store it. Raises on failure (the future carries it)."""
    from core.vggt_slam import lineage  # noqa: PLC0415

    prefix = blob_prefix(account_id, video_pk)
    slug = query_slug(term)
    key = f"{account_id}-{video_pk}-{manifest['stages']['fuse']['fingerprint']}"
    root = _search_cache_root()
    cache_dir = os.path.join(root, key)
    with _cache_lock(key):
        os.makedirs(cache_dir, exist_ok=True)
        for name in SEARCH_CORE_STAGES + SEARCH_OPTIONAL_STAGES:
            st = manifest["stages"].get(name) or {}
            if st.get("status") == COMPLETED:
                _download_files(config, prefix, cache_dir, st.get("files") or [])
        os.utime(cache_dir)
    _prune_search_cache(root, keep=key)
    work = tempfile.mkdtemp(prefix="query-", dir=cache_dir)
    try:
        run_script(lineage.script_path("query_and_visualize.py"),
                   query_args(cache_dir, term, os.path.join(work, "output"), opts["voxel_size"]),
                   cwd=cache_dir, pythonpath=[])
        out_dir = os.path.join(work, "output", slug)
        with open(os.path.join(out_dir, "result.json"), encoding="utf-8") as fh:
            data = json.load(fh)
        files = _upload_paths(config, prefix, work, [f"output/{slug}"])
        with open(os.path.join(out_dir, _SEARCH_SIDECAR), "w", encoding="utf-8") as fh:
            json.dump({"term": term, "fingerprint": spec["fingerprint"], "files": files,
                       "voxel_size": opts["voxel_size"], "completed_at": _now()}, fh, indent=1)
        _upload_paths(config, prefix, work, [f"output/{slug}/{_SEARCH_SIDECAR}"])
        logger.info("vggt search %r for video %s stored under %s/output/%s", term, video_pk, prefix, slug)
        return _summarize_search(term, slug, data, manifest, files, cached=False)
    finally:
        shutil.rmtree(work, ignore_errors=True)
        _close_db()


def _close_db() -> None:
    try:
        from django.db import connection  # noqa: PLC0415

        connection.close()
    except Exception:  # noqa: BLE001
        pass


def _submit_search(config, account_id, video_pk, manifest, opts, spec, term) -> concurrent.futures.Future:
    """One run per (video, term, reconstruction); concurrent callers share its future."""
    key = (str(account_id), str(video_pk), spec["fingerprint"])
    with _search_guard:
        fut = _search_inflight.get(key)
        if fut is None or fut.done():
            fut = _search_pool.submit(_run_search, config, account_id, video_pk, manifest, opts, spec, term)
            _search_inflight[key] = fut
            fut.add_done_callback(lambda f, k=key: _search_inflight.pop(k, None))
        return fut


def search(account_id, video_pk, terms: List[str], *, timeout_s: Optional[float] = None,
           config: Optional[AzureEnvironmentConfig] = None,
           keyframe: Optional[int] = None) -> Dict[str, Dict[str, Any]]:
    """Text search over a video's 3D semantic map. Never raises.

    Returns ``{term: {"state": completed | running | unavailable | failed, ...}}``. ``completed``
    carries ranked keyframe matches with times (``matches``), counts, the centroid and a fresh
    ``heatmap_url`` for the best frame. ``running`` means the search continues in the background
    and its result will be stored; ask again later. ``keyframe`` (a number the question names)
    adds ``keyframe``: that frame's time and own tags, and whether it is among the best matches.
    """
    out: Dict[str, Dict[str, Any]] = {}
    try:
        config = config or AzureEnvironmentConfig.from_settings()
        manifest = load_manifest(config, account_id, video_pk)
    except Exception as exc:  # noqa: BLE001
        return {t: {"term": t, "state": FAILED, "reason": str(exc)[:300]} for t in terms}
    prefix = blob_prefix(account_id, video_pk)
    opts = _manifest_options(manifest) if manifest else None
    deadline = time.monotonic() + (float(_setting("DVSA_VGGT_SEARCH_TIMEOUT_S", 90)) if timeout_s is None
                                   else timeout_s)
    pending: Dict[str, concurrent.futures.Future] = {}
    for term in terms:
        if not manifest:
            out[term] = {"term": term, "state": "unavailable", "reason": search_ready(manifest)}
            continue
        spec = _search_spec(opts, term, manifest)
        cached = _cached_search(config, prefix, manifest, spec, term)
        if cached:
            out[term] = cached
            continue
        reason = search_ready(manifest, opts) or unavailable_reason()
        if reason:
            out[term] = {"term": term, "state": "unavailable", "reason": reason}
            continue
        pending[term] = _submit_search(config, account_id, video_pk, manifest, opts, spec, term)
    for term, fut in pending.items():
        try:
            out[term] = fut.result(timeout=max(0.0, deadline - time.monotonic()))
        except concurrent.futures.TimeoutError:
            out[term] = {"term": term, "state": RUNNING,
                         "reason": "the 3D search is still running; its result will be stored"}
        except Exception as exc:  # noqa: BLE001
            logger.warning("vggt search %r for video %s failed: %s", term, video_pk, exc)
            out[term] = {"term": term, "state": FAILED, "reason": str(exc)[:500]}
    # Tag matches are plain lookups in stored data: they come back whatever happened to the 3D
    # search (still running, runtime missing, an input unreadable), so a frame is never missed.
    frame_tags = _stored_frame_tags(config, prefix, manifest) if manifest else None
    if frame_tags:
        for term, res in out.items():
            res["tag_matches"] = tag_matches(term, frame_tags, manifest)
            res["tag_frames"] = len(frame_tags.get("frames") or [])
    if keyframe is not None and manifest:
        for res in out.values():
            res["keyframe"] = keyframe_info(keyframe, frame_tags, manifest, res)
    for res in out.values():
        if res.get("state") == COMPLETED and res.get("matches"):
            try:
                from core.azure import blob as azure_blob  # noqa: PLC0415

                res["heatmap_url"] = azure_blob.read_sas_for_blob(
                    config, f"{prefix}/{res['matches'][0]['heatmap']}", ttl_hours=_sas_hours())
            except Exception as exc:  # noqa: BLE001
                logger.info("vggt heatmap url failed: %s", exc)
    return out


def keyframe_info(number: int, frame_tags: Optional[Dict[str, Any]], manifest: Dict[str, Any],
                  res: Dict[str, Any]) -> Dict[str, Any]:
    """What is known about keyframe ``number``: whether it exists, its time, its own top tags, and
    its place among the 3D map's matches for the search term."""
    kf = ((manifest.get("stages") or {}).get("keyframes") or {}).get("summary") or {}
    frames = kf.get("frames")
    name = f"frame_{number:04d}"
    exists = 1 <= number <= int(frames) if frames else number >= 1  # older manifests: count unknown
    info: Dict[str, Any] = {"number": number, "frame": name, "exists": exists, "frames": frames}
    if not info["exists"]:
        return info
    info["t"] = _frame_time(name, kf.get("interval_s"))
    entry = next((e for e in (frame_tags or {}).get("frames") or [] if e.get("frame") == name), None)
    info["tags"] = [t.get("tag") for t in (entry or {}).get("tags") or []][:3]
    for key, field in (("match_rank", "matches"), ("frame_rank", "frame_matches")):
        ranked = [m.get("frame") for m in res.get(field) or []]
        info[key] = ranked.index(name) + 1 if name in ranked else None
    return info


def _keyframe_sentence(term: str, info: Optional[Dict[str, Any]]) -> Optional[str]:
    if not info:
        return None
    n = info["number"]
    if not info.get("exists"):
        total = info.get("frames")
        return (f"This video has no keyframe {n}" + (f" (it has {total})" if total else "") + ".")
    text = f"Keyframe {n} is at about {info['t']:g} s into the flight" if info.get("t") is not None \
        else f"Keyframe {n}"
    if info.get("tags"):
        text += f"; its own tags are {', '.join(_clean_tag(t) for t in info['tags'])}"
    text += ". "
    if info.get("match_rank"):
        text += f"It is the {_ordinal(info['match_rank'])} 3D map match for “{term}”."
    elif info.get("frame_rank"):
        text += f"It is the {_ordinal(info['frame_rank'])} whole-frame match for “{term}”."
    else:
        text += f"It is not among the best matches for “{term}”."
    return text


def _clean_tag(tag: str) -> str:
    return re.sub(r"^an? aerial photo of (an? )?", "", tag or "").strip()


def _ordinal(n: int) -> str:
    """'best', 'second-best', 'third-best', '4th-best'."""
    return "best" if n == 1 else {2: "second", 3: "third"}.get(n, f"{n}th") + "-best"


def format_search_answer(term: str, res: Dict[str, Any]) -> Optional[str]:
    """Plain-language answer for one search result, in flight time (no metric scale), or ``None``."""
    text = _format_search_answer(term, res)
    note = _keyframe_sentence(term, res.get("keyframe"))
    if text and note and res.get("state") == COMPLETED:
        return f"{note} {text}"
    if note and not text:
        return note
    return f"{text} {note}" if text and note else text


def _format_search_answer(term: str, res: Dict[str, Any]) -> Optional[str]:
    state = res.get("state")
    tags = _tag_sentence(res.get("tag_matches"), res.get("tag_frames"))
    if state == RUNNING:
        return (f"A 3D map search for “{term}” has started for this video; ask again in about a "
                f"minute to get where it appears." + (f" Meanwhile, {tags}" if tags else ""))
    if state != COMPLETED:
        return f"In this video's keyframes, {tags}" if tags else None
    matches = [m for m in res.get("matches") or [] if m.get("t") is not None]
    duration = res.get("duration_s")
    if not matches:
        return (f"In the 3D semantic map of this video there is no strong visual match for “{term}” "
                f"in the sampled keyframes." + (f" However, {tags}" if tags else ""))
    best = matches[0]
    others = ", ".join(f"{_frame_label(m)} (≈{m['t']:g} s)" for m in matches[1:3])
    first = min(matches[:3], key=lambda m: m["t"])
    text = (f"In the 3D semantic map of this video, “{term}” is clearest in {_frame_label(best)} "
            f"(≈{best['t']:g} s into the flight)" + (f", followed by {others}" if others else "") + ". ")
    if duration:
        text += (f"Its first strong appearance is about {first['t']:g} s from the start of the "
                 f"{duration:g} s flight, roughly {100 * first['t'] / duration:.0f}% of the way along. ")
    else:
        text += f"Its first strong appearance is about {first['t']:g} s from the start. "
    if res.get("selected_points"):
        text += f"It matched {res['selected_points']} points of the reconstructed scene. "
    if tags and not _tags_too_common(res.get("tag_matches"), res.get("tag_frames")):
        text += tags[0].upper() + tags[1:] + " "
    text += ("Distances in metres need drone telemetry, so the position is given in flight time.")
    return text


# A tag found in more than this share of the keyframes does not single out a place (counted only
# from 30 keyframes up: in a short video one tagged frame is already a large share).
_TAG_COMMON_SHARE = 1 / 3
_TAG_COMMON_MIN_FRAMES = 30


def _tags_too_common(tag_hits: Optional[List[Dict[str, Any]]], total: Optional[int]) -> bool:
    return (bool(total) and total >= _TAG_COMMON_MIN_FRAMES
            and len(tag_hits or []) > _TAG_COMMON_SHARE * total)


def _tag_sentence(tag_hits: Optional[List[Dict[str, Any]]], total: Optional[int] = None) -> Optional[str]:
    """``the frame tags show “parking garage” in keyframe 12 (≈8.8 s) …`` or ``None``."""
    hits = [m for m in tag_hits or [] if m.get("t") is not None]
    if not hits:
        return None
    if _tags_too_common(hits, total):
        return (f"the frame tags list “{hits[0]['tag']}” in {len(hits)} of {total} keyframes, too many to "
                "single out where it is.")
    shown = ", ".join(f"{_frame_label(m)} (≈{m['t']:g} s)" for m in sorted(hits[:3], key=lambda m: m["t"]))
    more = f", {len(hits)} keyframes in all" if len(hits) > 3 else ""
    return f"the frame tags show “{hits[0]['tag']}” in {shown}{more}."


def _frame_label(match: Dict[str, Any]) -> str:
    digits = re.findall(r"\d+", match["frame"])
    return f"keyframe {int(digits[-1])}" if digits else match["frame"]


# --------------------------------------------------------------------------- overview
_OVERVIEW_MAX_OBJECTS = 6


def _stored_searches(config, prefix: str, manifest: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Every search already stored for the video (job queries and chat searches), newest first."""
    try:
        blobs = [b for b in _container_client(config).list_blobs(name_starts_with=f"{prefix}/output/")
                 if b.name.endswith("/result.json")]
    except Exception as exc:  # noqa: BLE001
        logger.info("vggt stored searches unavailable: %s", exc)
        return []
    blobs.sort(key=lambda b: getattr(b, "last_modified", None) or 0, reverse=True)
    out = []
    for blob in blobs[:_OVERVIEW_MAX_OBJECTS]:
        data = _read_blob_json(config, blob.name)
        if not data:
            continue
        slug = blob.name.rsplit("/", 2)[-2]
        term = str(data.get("query") or slug.replace("_", " "))
        out.append(_summarize_search(term, slug, data, manifest, [], cached=True))
    return out


def overview(account_id, video_pk, config: Optional[AzureEnvironmentConfig] = None) -> Optional[Dict[str, Any]]:
    """A plain-language overview of the video from its stored 3D reconstruction, or ``None``.

    Built only from what is already in storage (manifest summaries and stored searches), so it
    needs no search index, GPU or model and returns in about a second. ``image_url`` is a fresh
    read SAS for the orthomosaic when one exists.
    """
    try:
        config = config or AzureEnvironmentConfig.from_settings()
        manifest = load_manifest(config, account_id, video_pk)
    except Exception as exc:  # noqa: BLE001
        logger.info("vggt overview unavailable: %s", exc)
        return None
    stages = manifest.get("stages") or {}
    kf = stages.get("keyframes") or {}
    if kf.get("status") != COMPLETED:
        return None
    kfs = kf.get("summary") or {}
    occ_stage = stages.get("occupancy") or {}
    occ = (occ_stage.get("summary") or {}) if occ_stage.get("status") == COMPLETED else {}
    prefix = blob_prefix(account_id, video_pk)

    parts = []
    duration, frames = kfs.get("duration_s"), kfs.get("frames")
    flight = f"This {duration:.0f} s drone flight" if duration else "This drone flight"
    sentence = f"{flight} was sampled into {frames} keyframes" if frames else f"{flight} was sampled into keyframes"
    if occ.get("points"):
        sentence += f" and reconstructed in 3D from about {occ['points'] / 1e6:.1f} million points"
    parts.append(sentence + ".")
    free, occupied = occ.get("free_cells"), occ.get("occupied_cells")
    if free is not None and occupied is not None and free + occupied > 0:
        share = 100 * occupied / (free + occupied)
        parts.append(f"Seen from above, about {100 - share:.0f}% of the mapped ground is open and about "
                     f"{share:.0f}% is taken up by raised structures such as buildings and trees.")
    located = []
    for res in _stored_searches(config, prefix, manifest):
        timed = [m for m in res.get("matches") or [] if m.get("t") is not None]
        if timed:
            first = min(timed[:3], key=lambda m: m["t"])
            where = f"{res['term']} at about {first['t']:g} s"
            if duration:
                where += f" ({100 * first['t'] / duration:.0f}% of the way along)"
            located.append(where)
    if located:
        parts.append("Located in the 3D map so far (time into the flight): " + "; ".join(located) + ".")
    parts.append("Ask about a specific object or place, for example “where is the footbridge?”, "
                 "to find where it appears in the flight.")

    urls = {}
    if ORTHO_APPROX in (occ_stage.get("files") or []):
        try:
            from core.azure import blob as azure_blob  # noqa: PLC0415

            urls[ORTHO_APPROX] = azure_blob.read_sas_for_blob(config, f"{prefix}/{ORTHO_APPROX}",
                                                              ttl_hours=_sas_hours())
        except Exception as exc:  # noqa: BLE001
            logger.info("vggt orthomosaic url failed: %s", exc)
    # The better of the stitched orthomosaic and the 3D map's view (same choice as the status).
    chosen = choose_orthomosaic(manifest, urls, _odm_url(config, account_id, video_pk),
                                lambda: stored_agreement(config, account_id, video_pk))
    return {"text": " ".join(parts), "image_url": chosen["url"] if chosen else None}
