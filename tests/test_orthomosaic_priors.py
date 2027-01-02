"""Flight-record camera priors for the OpenDroneMap orthomosaic (PUT /orthomosaic/ flight_log)."""

from __future__ import annotations

import math
import struct
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from django.core.cache import cache
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from rest_framework import status
from rest_framework.test import APIClient

from apps.users.models import User
from apps.videos import orthomosaic_jobs as jobs
from apps.videos import orthomosaic_priors as priors_mod
from apps.videos.models import VideoEntity
from core.azure import dji_flight_log as djilog
from core.azure import orthomosaic as ortho

SAS = "https://sa.blob.core.windows.net/input/7/v.mp4?sig=abc"


# ------------------------------------------------------------------ a synthetic flight record
def _record(rtype: int, payload: bytes, seed: int = 0x5A) -> bytes:
    key = djilog._key(rtype, seed)
    body = bytes([seed]) + bytes(b ^ key[i % 8] for i, b in enumerate(payload))
    return bytes([rtype, len(body)]) + body + b"\xff"


def _osd(lat: float, lon: float, h: float, t: float) -> bytes:
    d = bytearray(53)
    struct.pack_into("<dd", d, 0, math.radians(lon), math.radians(lat))
    struct.pack_into("<h", d, 16, int(round(h * 10)))
    struct.pack_into("<H", d, 42, int(round(t * 10)))
    return bytes(d)


def _gimbal(pitch: float) -> bytes:
    return struct.pack("<hhh", int(pitch * 10), 0, 0) + bytes(15)


def _flight_record(points, version: int = 8, pitch: float = -27.0) -> bytes:
    """``points``: [(t, lat, lon, h)] as OSD records (10 Hz is not needed), each with a gimbal record."""
    body = b"".join(_record(1, _osd(lat, lon, h, t)) + _record(3, _gimbal(pitch)) for t, lat, lon, h in points)
    body += _record(1, _osd(0.0, 0.0, 0.0, 1.0))  # a no-fix record: dropped
    header = bytearray(100)
    struct.pack_into("<QHB", header, 0, 100 + len(body), 0, version)
    return bytes(header) + body


LAT0, LON0 = 29.5772, -95.7543


def _survey_path(t: float):
    """A wandering path at 77 m that never repeats its shape (a real survey's repeated legs are
    ambiguous by design; that case is the owner's sample flight, not a unit test)."""
    east = 120.0 * math.sin(t / 23.0) + 2.0 * t
    north = 80.0 * math.sin(t / 9.0 + 0.002 * t * t) + 1.5 * t
    k = 6378137.0
    return LAT0 + math.degrees(north / k), LON0 + math.degrees(east / (k * math.cos(math.radians(LAT0)))), 77.0


def _points(duration=200.0, step=0.5):
    return [(t, *_survey_path(t)) for t in np.arange(0.0, duration, step)]


# ------------------------------------------------------------------ decoder
def test_decoder_reads_positions_heights_times_and_gimbal_pitch():
    raw = _flight_record(_points(20.0, 1.0))
    track = djilog.track(raw)
    assert track["version"] == 8 and len(track["fixes"]) == 20          # the no-fix record is dropped
    first = track["fixes"][0]
    assert first["t"] == 0.0 and first["h"] == 77.0
    assert first["lat"] == pytest.approx(LAT0, abs=1e-9) and first["lon"] == pytest.approx(LON0, abs=1e-9)
    assert track["gimbal"][0][1] == -27.0


def test_decoder_descrambles_records_and_skips_damaged_bytes():
    payload = _osd(29.577192, -95.754259, 0.0, 0.0)
    raw = bytearray(_flight_record([(0.0, 29.577192, -95.754259, 0.0)]))
    raw[100:100] = b"\x07\x07\x07"                    # damaged bytes before the first record
    struct.pack_into("<Q", raw, 0, len(raw))
    rtype, decoded = next(djilog.records(bytes(raw)))
    assert rtype == 1 and decoded == payload
    assert djilog._key(1, 0x5A) != djilog._key(3, 0x5A)  # the key depends on the record type


@pytest.mark.parametrize("version", [5, 13, 14])
def test_decoder_rejects_unsupported_versions(version):
    with pytest.raises(djilog.FlightLogError, match="not supported"):
        djilog.track(_flight_record(_points(5.0), version=version))


def test_decoder_rejects_a_file_without_a_track():
    with pytest.raises(djilog.FlightLogError):
        djilog.track(b"\x00" * 50)
    with pytest.raises(djilog.FlightLogError, match="no GPS track"):
        djilog.track(_flight_record([]))


# ------------------------------------------------------------------ alignment
def _slam_view(track, start, times, seed=0):
    """The GPS window seen by SLAM: rotated, scaled, shifted, with noise."""
    fixes = track["fixes"]
    t = np.array([f["t"] for f in fixes])
    enu = priors_mod._local_enu(fixes, fixes[0]["lat"], fixes[0]["lon"])
    g = np.stack([np.interp(start + times, t, enu[:, i]) for i in range(3)], 1)
    a = math.radians(40)
    rot = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    rng = np.random.default_rng(seed)
    return 0.01 * (g @ rot.T) + 3.0 + rng.normal(0, 0.005, g.shape)


def test_align_finds_where_the_video_starts_in_the_flight():
    track = djilog.track(_flight_record(_points()))
    times = np.arange(0, 60, 0.8)
    fit = priors_mod.align(track, _slam_view(track, 70.0, times), times)
    assert abs(fit["start_s"] - 70.0) <= 0.4 and fit["relative"] < 0.02


def test_align_returns_the_middle_of_a_flat_stretch_not_its_first_point():
    # A straight, steady leg: every start along it fits equally well. The old code compared
    # rounded errors and returned the earliest tie (video 3: 304.2 s, 7 matches, not 304.6 s, 31).
    k = 6378137.0
    pts = [(t, LAT0, LON0 + math.degrees(5.0 * t / (k * math.cos(math.radians(LAT0)))), 77.0)
           for t in np.arange(0.0, 120.0, 0.5)]
    track = djilog.track(_flight_record(pts))
    times = np.arange(0, 30, 0.8)
    fit = priors_mod.align(track, _slam_view(track, 40.0, times), times)
    assert fit["flat_to_s"] - fit["flat_from_s"] >= 1.0
    assert fit["start_s"] == pytest.approx((fit["flat_from_s"] + fit["flat_to_s"]) / 2, abs=0.11)


def test_position_at_interpolates_by_video_time():
    track = djilog.track(_flight_record(_points()))
    lon, lat, h = priors_mod.position_at(track, 70.0)(5.0)
    exp_lat, exp_lon, exp_h = _survey_path(75.0)
    assert lat == pytest.approx(exp_lat, abs=1e-7) and lon == pytest.approx(exp_lon, abs=1e-7) and h == exp_h


def test_median_pitch_over_the_video_window():
    track = djilog.track(_flight_record(_points(20.0, 1.0), pitch=-30.0))
    assert priors_mod.median_pitch(track, 2.0, 10.0) == -30.0
    assert priors_mod.median_pitch(track, 500.0, 600.0) is None


# ------------------------------------------------------------------ gating
class _Store:
    """The vggt_slam seams priors() reads: manifest, camera positions, the flight-record blob."""

    def __init__(self, *, engine="slam", log=None, cameras=None, status="completed"):
        self.manifest = {"stages": {
            "keyframes": {"status": "completed", "summary": {"interval_s": 0.8}},
            "reconstruct": {"status": status, "summary": {"engine": engine},
                            "files": ["data/pointclouds/cameras.json"]}}}
        self.log, self.cameras = log, cameras or []

    def patches(self, allowed=True):
        blob = MagicMock()
        blob.exists.return_value = self.log is not None
        blob.download_blob.return_value.readall.return_value = self.log
        container = MagicMock()
        container.get_blob_client.return_value = blob
        return [patch("apps.videos.vggt_slam.allowed", return_value=allowed),
                patch("apps.videos.vggt_slam.load_manifest", return_value=self.manifest),
                patch("apps.videos.vggt_slam._container_client", return_value=container),
                patch("apps.videos.vggt_slam._read_blob_json", return_value={"cameras": self.cameras})]


def _run_priors(store, allowed=True):
    ps = store.patches(allowed)
    for p in ps:
        p.start()
    try:
        return priors_mod.priors("7", 42, config=SimpleNamespace())
    finally:
        for p in ps:
            p.stop()


def _cameras(track, start=70.0, n=75):
    times = np.arange(n) * 0.8
    view = _slam_view(track, start, times)
    return [{"frame": f"frame_{i + 1:04d}", "center": list(map(float, c))} for i, c in enumerate(view)]


def test_priors_from_a_matching_flight_record():
    raw = _flight_record(_points())
    store = _Store(log=raw, cameras=_cameras(djilog.track(raw)))
    found, reason = _run_priors(store)
    assert reason is None and found["source"] == "flight-record"
    assert abs(found["start_s"] - 70.0) <= 0.4
    assert found["mask_keep_bottom"] == 0.55          # camera tilted 27 degrees down: oblique
    assert found["gps_accuracy_m"] == 10.0
    lon, lat, _ = found["position_at"](0.0)
    assert lat == pytest.approx(_survey_path(found["start_s"])[0], abs=1e-7)


def test_a_camera_looking_straight_down_gets_no_masks():
    raw = _flight_record(_points(), pitch=-90.0)
    found, _ = _run_priors(_Store(log=raw, cameras=_cameras(djilog.track(raw))))
    assert found["mask_keep_bottom"] is None


@pytest.mark.parametrize("store,allowed,why", [
    (_Store(), False, "not enabled"),
    (_Store(status="running"), True, "no completed 3D reconstruction"),
    (_Store(engine="onepass"), True, "did not use the slam engine"),
    (_Store(log=None), True, "no flight record was uploaded"),
])
def test_priors_fall_back_with_a_reason(store, allowed, why):
    found, reason = _run_priors(store, allowed)
    assert found is None and why in reason


def test_priors_fall_back_when_the_track_does_not_match():
    raw = _flight_record(_points())
    rng = np.random.default_rng(1)
    cams = [{"frame": f"frame_{i + 1:04d}", "center": list(map(float, rng.normal(size=3)))} for i in range(60)]
    found, reason = _run_priors(_Store(log=raw, cameras=cams))
    assert found is None and "does not match the flight record" in reason


def test_priors_never_raise_on_a_bad_record():
    found, reason = _run_priors(_Store(log=b"garbage" * 30, cameras=_cameras(djilog.track(_flight_record(_points())))))
    assert found is None and "could not be used" in reason


# ------------------------------------------------------------------ ODM inputs
def test_write_masks_keep_the_bottom_share(tmp_path):
    import cv2

    cv2.imwrite(str(tmp_path / "frame_0000000.jpg"), np.zeros((100, 160, 3), np.uint8))
    ortho.write_masks(tmp_path, ["frame_0000000.jpg"], 0.55)
    mask = cv2.imread(str(tmp_path / "frame_0000000_mask.png"), cv2.IMREAD_GRAYSCALE)
    assert mask.shape == (100, 160)
    assert mask[:45].max() == 0 and mask[45:].min() == 255


def test_docker_mount_uses_the_named_volume_when_the_api_runs_in_a_container(tmp_path, monkeypatch):
    project = tmp_path / "7-42" / "work" / "project"
    assert ortho.docker_mount(project) == (f"{project.parent}:/datasets", "/datasets")
    monkeypatch.setenv("DVSA_ORTHOMOSAIC_WORK_DIR", str(tmp_path))
    monkeypatch.setenv("DVSA_ORTHOMOSAIC_DOCKER_VOLUME", "dvsa-odm-work")
    assert ortho.docker_mount(project) == ("dvsa-odm-work:/datasets", "/datasets/7-42/work")
    engine = {"backend": "docker", "docker": "docker", "image_id": "sha256:x"}
    cmd = ortho.odm_command(project, engine, ["--fast-orthophoto"])
    assert cmd[cmd.index("-v") + 1] == "dvsa-odm-work:/datasets"
    assert cmd[cmd.index("--project-path") + 1] == "/datasets/7-42/work"
    plan = {"pixels_per_model_unit": 2.0}
    model = project / "odm_texturing_25d" / "m.obj"
    render = ortho.renderer_command(project, model, project / "o.tif", plan, engine, 2)
    assert render[render.index("-v") + 1] == "dvsa-odm-work:/datasets"
    assert "/datasets/7-42/work/project/odm_texturing_25d/m.obj" in render


def test_reconstruct_stages_geo_txt_and_masks_for_odm(tmp_path):
    import cv2

    frames = []
    for i in range(5):
        p = tmp_path / f"in{i}.jpg"
        cv2.imwrite(str(p), np.full((40, 60, 3), i * 40, np.uint8))
        frames.append(p)
    seen = {}

    def fake_run(command, log_path):
        seen["command"] = command
        raise RuntimeError("stop after staging")  # the staged project is what is checked

    project = tmp_path / "work" / "project-geo-x"
    geo = [(-95.75 + i * 1e-5, 29.57, 77.0) for i in range(5)]
    with patch.object(ortho, "resolve_engine", return_value={"backend": "docker", "docker": "docker",
                                                             "image_id": "sha256:x"}), \
            patch.object(ortho, "run_logged", side_effect=fake_run), \
            pytest.raises(RuntimeError, match="stop after staging"):
        ortho.reconstruct(frames, project, geo_rows=geo, mask_keep_bottom=0.5, gps_accuracy=10)
    lines = (project / "geo.txt").read_text().splitlines()
    assert lines[0] == "EPSG:4326" and lines[1] == "frame_0000000.jpg -95.75000000 29.57000000 77.00"
    assert len(list((project / "images").glob("*_mask.png"))) == 5
    cmd = seen["command"]
    assert cmd[cmd.index("--geo") + 1] == "/datasets/project-geo-x/geo.txt"
    assert cmd[cmd.index("--gps-accuracy") + 1] == "10"
    # a re-run with the same inputs reuses the staged project (masks do not count as frames)
    with patch.object(ortho, "resolve_engine", return_value={"backend": "docker", "docker": "docker",
                                                             "image_id": "sha256:x"}), \
            patch.object(ortho, "run_logged", side_effect=fake_run), \
            pytest.raises(RuntimeError, match="stop after staging"):
        ortho.reconstruct(frames, project, geo_rows=geo, mask_keep_bottom=0.5, gps_accuracy=10)


def test_reconstruct_rejects_a_position_list_of_the_wrong_length(tmp_path):
    frames = [tmp_path / f"f{i}.jpg" for i in range(5)]
    for f in frames:
        f.write_bytes(b"x")
    with pytest.raises(ValueError, match="one position per frame"):
        ortho.reconstruct(frames, tmp_path / "p", geo_rows=[(0, 0, 0)])


# ------------------------------------------------------------------ the job
@pytest.fixture(autouse=True)
def _fresh_job_state():
    cache.clear()
    jobs._active.clear()
    yield
    cache.clear()
    jobs._active.clear()


def _found():
    return {"source": "flight-record", "start_s": 304.6, "rms_m": 9.7, "relative": 0.04,
            "gimbal_pitch_deg": -27.0, "mask_keep_bottom": 0.55, "gps_accuracy_m": 10.0,
            "position_at": lambda s: (-95.75, 29.57, 77.0)}


def test_job_builds_with_flight_record_priors():
    with patch.object(priors_mod, "priors", return_value=(_found(), None)), \
            patch.object(ortho, "build_orthomosaic", return_value=(b"jpg", {"output": {}})) as build:
        jpeg, _, used = jobs._build("7", 42, "v.mp4", "w", {"long_edge": 6000}, SimpleNamespace())
    assert jpeg == b"jpg" and used["priors"] == "flight-record"
    assert used["priorsInfo"]["start_s"] == 304.6 and "position_at" not in used["priorsInfo"]
    assert build.call_args.kwargs["mask_keep_bottom"] == 0.55 and build.call_args.kwargs["gps_accuracy"] == 10.0


def test_job_without_priors_runs_opendronemap_alone_and_says_why():
    with patch.object(priors_mod, "priors", return_value=(None, "no flight record was uploaded for this video")), \
            patch.object(ortho, "build_orthomosaic", return_value=(b"jpg", {"output": {}})) as build:
        _, _, used = jobs._build("7", 42, "v.mp4", "w", {}, SimpleNamespace())
    assert used == {"priors": "none", "priorsReason": "no flight record was uploaded for this video"}
    assert "position_at" not in build.call_args.kwargs


def test_job_retries_without_priors_when_the_build_with_them_fails():
    calls = []

    def build(video, work, **kw):
        calls.append(kw)
        if "position_at" in kw:
            raise RuntimeError("ODM exited with 1")
        return b"plain", {"output": {}}

    with patch.object(priors_mod, "priors", return_value=(_found(), None)), \
            patch.object(ortho, "build_orthomosaic", side_effect=build):
        jpeg, _, used = jobs._build("7", 42, "v.mp4", "w", {}, SimpleNamespace())
    assert jpeg == b"plain" and len(calls) == 2
    assert used["priors"] == "none" and used["priorsReason"] == "the build with flight-record positions failed"


def test_status_keeps_an_earlier_image_apart_from_a_failed_attempt():
    jobs._set_state("7", 42, jobs.FAILED, reason="Docker not found.", unavailable=True)
    with patch.object(jobs, "result_url", return_value="https://x/input/7/images/42/orthomosaic.jpg?sig"):
        state = jobs.status("7", 42, SimpleNamespace())
    assert state["state"] == jobs.COMPLETED and "reason" not in state
    assert state["lastAttempt"] == {"reason": jobs.REASONS["unavailable"], "reasonCode": "unavailable",
                                    "unavailable": True, "state": jobs.FAILED}


# ------------------------------------------------------------------ endpoint
class FlightLogUpload(TestCase):
    url = "/api/v1/videos/orthomosaic/"

    def setUp(self):
        cache.clear()
        self.client = APIClient()
        self.user = User.objects.create_user(id=7, email="geo@example.com", password="testpass123",
                                             first_name="Ge", last_name="O")
        self.client.force_authenticate(user=self.user)
        # Creating the video fires its indexing signal; keep it off the network.
        with override_settings(DVSA_ORTHOMOSAIC_AUTO="false"), \
                patch("core.azure.create_session_azure_environment"):
            self.entity = VideoEntity()
            self.entity.create_video(account_id="7", sas_url=SAS)

    def _put(self, payload: bytes):
        log = SimpleUploadedFile("DJIFlightRecord_2019-01-09_[13-16-53].txt", payload)
        return self.client.put(self.url, {"account_id": "7", "video_id": str(self.entity.pk), "flight_log": log},
                               format="multipart")

    def test_a_valid_flight_log_is_stored_and_forces_a_rebuild(self):
        container = MagicMock()
        with patch("core.azure.blob.service_client") as svc, \
                patch.object(jobs, "start_job", return_value={"state": jobs.QUEUED}) as start:
            svc.return_value.get_container_client.return_value = container
            resp = self._put(_flight_record(_points(20.0, 1.0)))
        assert resp.status_code == status.HTTP_202_ACCEPTED
        assert container.get_blob_client.call_args.args[0] == f"7/images/{self.entity.pk}/flight_record.txt"
        assert start.call_args.kwargs["force"] is True

    def test_an_unreadable_flight_log_is_400_and_starts_nothing(self):
        with patch.object(jobs, "start_job") as start:
            resp = self._put(_flight_record(_points(5.0), version=13))
        assert resp.status_code == status.HTTP_400_BAD_REQUEST and "not supported" in resp.json()["error"]
        start.assert_not_called()
