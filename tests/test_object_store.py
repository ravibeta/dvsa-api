"""Object store: derived figures, scene filters, heatmaps, georeferencing, writers, endpoints, chat.

All offline: the detector is the synthetic colour detector, blob storage and the orthomosaic are
mocked, and the database is the test database.
"""

from __future__ import annotations

import datetime as dt
import os
from unittest.mock import patch

import cv2
import numpy as np
import pytest
from django.test import TestCase, override_settings
from rest_framework.test import APIClient

from apps.users.models import User
from apps.videos import object_store
from apps.videos.models import ObjectTrack, TrackPoint, Video, VideoEntity, Zone
from core.objects import derive, georef, heatmap, scene
from core.objects.collect import Keyframe, ObjectCollector, crop_box
from core.vehicles.ffmpeg import find_ffmpeg
from tests.vehicle_fixtures import ColourDetector, SynthVehicle, make_scene_video, texture

needs_ffmpeg = pytest.mark.skipif(find_ffmpeg() is None, reason="ffmpeg not available")


def _pts(path, states=None, dt_s=0.5, box=20.0):
    """Points from ``[(x, y), ...]`` at ``dt_s`` spacing, with optional states."""
    out = []
    for i, (x, y) in enumerate(path):
        out.append({"t": round(i * dt_s, 3), "box": [x - box / 2, y - box / 4, x + box / 2, y + box / 4],
                    "ref_x": float(x), "ref_y": float(y), "map_x": None, "map_y": None,
                    "state": (states[i] if states else "MOVING"), "speed_bl_s": 1.0})
    return out


# ----- derive -----------------------------------------------------------------------------------
def test_stops_and_longest_stop():
    states = ["MOVING", "STATIONARY", "STATIONARY", "STATIONARY", "MOVING", "STATIONARY"]
    pts = _pts([(i, 0) for i in range(6)], states, dt_s=1.0)
    assert derive.stops(pts) == [[1.0, 4.0]]  # the last single stationary sighting is < 0.5 s
    s = derive.summarize(pts, 20.0)
    assert s["longest_stop_s"] == 3.0


def test_heading_path_and_bbox():
    right = derive.summarize(_pts([(10 + 10 * i, 50) for i in range(10)]), 20.0)
    assert right["heading_deg"] == 90.0 and right["ref_bbox"] == [10.0, 50.0, 100.0, 50.0]
    assert right["path_length_bl"] == pytest.approx(right["net_displacement_bl"], rel=0.05)
    up = derive.summarize(_pts([(50, 200 - 10 * i) for i in range(10)]), 20.0)
    assert up["heading_deg"] == 0.0
    still = derive.summarize(_pts([(50, 50)] * 10), 20.0)
    assert still["heading_deg"] is None  # no direction without movement


def test_speeds_from_positions_mark_parked_and_moving():
    parked = _pts([(50, 50)] * 8)
    moving = _pts([(10 * i, 0) for i in range(8)])  # 20 px/s, body 20 px => 1 BL/s
    for pts in (parked, moving):
        for p in pts:
            p.pop("state"), p.pop("speed_bl_s")
        derive.speeds_from_positions(pts, 20.0)
    assert derive.dominant_state(parked) == "STATIONARY"
    assert derive.dominant_state(moving) == "MOVING"
    assert moving[3]["speed_bl_s"] == pytest.approx(1.0, rel=0.05)


@pytest.mark.parametrize("bgr,name", [((0, 0, 230), "red"), ((240, 240, 240), "white"), ((20, 20, 20), "black"),
                                      ((128, 128, 128), "gray"), ((200, 80, 20), "blue"), ((40, 180, 40), "green")])
def test_color_name(bgr, name):
    assert derive.color_name(bgr) == name


def test_crop_colors_of_red_vehicle():
    img = np.full((40, 60, 3), 120, np.uint8)
    img[8:32, 10:50] = (0, 0, 230)
    out = derive.crop_colors(img)
    assert out["color_name"] == "red" and out["colors"][0]["hex"] == "#e60000"


# ----- scene filters ----------------------------------------------------------------------------
SQUARE = [[40, 40], [60, 40], [60, 60], [40, 60]]


def _path(xy, dt_s=0.5):
    xy = np.array(xy, dtype=float)
    return np.arange(len(xy)) * dt_s, xy


def test_enters_avoids_and_time_window():
    ts, xy = _path([[10 * i, 50] for i in range(11)])  # passes through the square at t=2..3
    assert scene.enters(SQUARE, ts, xy) and not scene.avoids(SQUARE, ts, xy)
    assert scene.enters(SQUARE, ts, xy, t_from=2.0, t_to=3.0)
    assert not scene.enters(SQUARE, ts, xy, t_from=4.0)
    ts2, xy2 = _path([[10 * i, 90] for i in range(11)])
    assert scene.avoids(SQUARE, ts2, xy2)


def test_dwell_inside():
    ts, xy = _path([[0, 0]] + [[50, 50]] * 9 + [[100, 100]])
    assert scene.dwell(SQUARE, ts, xy) == pytest.approx(4.0)


def test_crossing_direction():
    line = [[50, 0], [50, 100]]  # walking down the image: right-hand side is x < 50
    ts, xy = _path([[10 * i, 50] for i in range(11)])  # moving right
    assert scene.crossings(line, ts, xy)[0]["direction"] == "right_to_left"
    assert scene.crosses(line, ts, xy, "right_to_left") and not scene.crosses(line, ts, xy, "left_to_right")
    ts, xy = _path([[100 - 10 * i, 50] for i in range(11)])
    assert scene.crosses(line, ts, xy, "left_to_right")
    ts, xy = _path([[10 * i, 50] for i in range(4)])
    assert not scene.crosses(line, ts, xy)


def test_sequence_of_areas():
    a = [[0, 0], [20, 0], [20, 20], [0, 20]]
    b = [[80, 0], [100, 0], [100, 20], [80, 20]]
    ts, xy = _path([[10 * i, 10] for i in range(11)])
    assert scene.sequence([a, b], ts, xy) and not scene.sequence([b, a], ts, xy)


def test_turn_pattern():
    path = [[0, 100 - 10 * i] for i in range(8)] + [[-10 * i, 30] for i in range(1, 8)] \
        + [[-70, 30 - 10 * i] for i in range(1, 8)]  # up, then left, then up again
    ts, xy = _path(path, dt_s=0.6)
    events = scene.turns(ts, xy, body_len=8.0)
    assert events == ["left", "right"]
    assert scene.matches_turns("left_then_right", events)
    assert not scene.matches_turns("right_then_left", events)


def test_frechet_similar_paths():
    a = np.array([[i, 0.0] for i in range(10)])
    assert scene.frechet(a, a + [0, 1.0]) == pytest.approx(1.0)
    assert scene.frechet(a, a[::-1]) > 5


# ----- heatmaps ---------------------------------------------------------------------------------
def test_heatmap_kinds():
    ts = np.arange(5) * 1.0
    xy = np.array([[5, 5]] * 5, dtype=float)
    moving = (ts, np.array([[i * 10 + 5, 25] for i in range(5)], dtype=float), ["MOVING"] * 5)
    parked = (ts, xy, ["STATIONARY"] * 5)
    extent = (0, 0, 50, 50)
    act = heatmap.build("activity", [moving, parked], extent, cell=10)
    assert act.shape == (5, 5) and act[0, 0] == 5 and act[2].sum() == 5
    dwell = heatmap.build("dwell", [moving, parked], extent, cell=10)
    assert dwell[0, 0] == pytest.approx(5.0) and dwell[2].sum() == 0
    paths = heatmap.build("paths", [moving, moving], extent, cell=10)
    assert paths[2].max() == 2
    png = heatmap.to_png(act, (50, 50))
    img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
    assert img.shape == (50, 50, 4) and img[45, 45, 3] == 0 and img[5, 5, 3] > 0
    assert heatmap.summary(act, extent, 10)[0] == {"x": 5.0, "y": 5.0, "value": 5.0}
    with pytest.raises(ValueError):
        heatmap.build("speed", [], extent)


# ----- georeferencing ---------------------------------------------------------------------------
def test_georef_recovers_keyframe_placement():
    ortho = texture(900, 1200, seed=3)
    # The first frame is the orthomosaic's window at (300, 200), at half the map's resolution.
    frame = cv2.resize(ortho[200:560, 300:940], (320, 180), interpolation=cv2.INTER_AREA)
    kf = Keyframe(t=0.0, image=frame, scale=1.0, H_cur_to_ref=np.eye(3))
    geo = georef.register([kf], ortho)
    assert geo is not None and geo["inliers"] >= georef.MIN_INLIERS
    got = georef.apply(geo["H_ref_to_map"], np.array([[0, 0], [160, 90]]))
    assert np.allclose(got, [[300, 200], [620, 380]], atol=3.0)
    assert geo["map_size"] == [1200, 900]


def test_georef_refuses_unrelated_map():
    frame = texture(180, 320, seed=1)
    other = texture(900, 1200, seed=2)
    assert georef.register([Keyframe(0.0, frame, 1.0, np.eye(3))], other) is None


# ----- collector + vehicle records ---------------------------------------------------------------
def test_crop_box_pads_and_clips():
    img = np.zeros((100, 100, 3), np.uint8)
    assert crop_box(img, [90, 90, 99, 99]).shape[:2] == (12, 12)  # 88..100, clipped at the edge
    assert crop_box(img, [100, 100, 101, 101]) is None  # outside the frame


@pytest.fixture
def scene_video(tmp_path):
    path = tmp_path / "scene.mp4"
    make_scene_video(str(path), [SynthVehicle(320, 200), SynthVehicle(150, 120, vx=60.0)], seconds=4.0)
    return str(path)


def _run_with_collector(scene_video, out_dir):
    from core.vehicles.pipeline import VehiclePipelineConfig, run_vehicle_pipeline

    col = ObjectCollector(keyframe_every_s=1.0)
    rep = run_vehicle_pipeline(scene_video, str(out_dir), VehiclePipelineConfig(), lambda f: ColourDetector(),
                               observer=col)
    return rep, col


@needs_ffmpeg
def test_collector_keeps_crops_keyframes_and_tracks(scene_video, tmp_path):
    rep, col = _run_with_collector(scene_video, tmp_path / "o")
    assert len(col.tracks) == 2 and len(col.crops) >= 2
    assert 3 <= len(col.keyframes) <= col.max_keyframes and col.frame_size == (640, 360)
    recs = object_store.vehicle_records(rep, col)
    assert sorted(r["track_no"] for r in recs) == [1, 2]
    driving = max(recs, key=lambda r: r["moving_s"])
    parked = min(recs, key=lambda r: r["moving_s"])
    d, p = object_store._finish(driving), object_store._finish(parked)
    assert d["color_name"] == "red" and p["color_name"] == "red"
    assert 80 <= d["heading_deg"] <= 100  # drives right (+x) on the ground
    assert p["longest_stop_s"] > 2.0 and d["longest_stop_s"] < 1.0
    assert all(pt["box"] is not None for pt in driving["points"])


# ----- writers ----------------------------------------------------------------------------------
def _record(no, path, cls="car", color_crop=(0, 0, 230), states=None, map_offset=None):
    pts = _pts(path, states)
    if map_offset is not None:
        for p in pts:
            p["map_x"], p["map_y"] = p["ref_x"] + map_offset[0], p["ref_y"] + map_offset[1]
    crop = np.full((20, 30, 3), color_crop, np.uint8)
    durs = derive.state_durations(pts)
    return {"track_no": no, "object_class": cls, "first_t": pts[0]["t"], "last_t": pts[-1]["t"],
            "duration_s": pts[-1]["t"] - pts[0]["t"], "dominant_state": derive.dominant_state(pts),
            "moving_s": durs["MOVING"], "stationary_s": durs["STATIONARY"], "unknown_s": durs["UNKNOWN"],
            "body_len": 20.0, "points": pts, "crop": crop,
            "quality": {"ground_compensated": True, "map_registered": map_offset is not None,
                        **({"map_size": [400, 300]} if map_offset is not None else {})}}


class StoreFixture(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(id=5, email="objects@example.com", password="testpass123",
                                             first_name="Ob", last_name="Jects")
        self.other = User.objects.create_user(id=6, email="other@example.com", password="testpass123",
                                              first_name="Ot", last_name="Her")
        # bulk_create sends no post_save, so no indexing or orthomosaic job starts.
        self.entity, self.entity2, self.foreign = VideoEntity.objects.bulk_create([
            VideoEntity(account_id="5", sas_url="https://x.blob.core.windows.net/input/5/v.mp4"),
            VideoEntity(account_id="5", sas_url="https://x.blob.core.windows.net/input/5/w.mp4"),
            VideoEntity(account_id="6", sas_url="https://x.blob.core.windows.net/input/6/v.mp4")])
        self.client = APIClient()
        self.client.force_authenticate(user=self.user)
        recs = [
            _record(1, [(10 * i, 50) for i in range(11)]),  # red car driving right through the square
            _record(2, [(50, 50)] * 11, cls="truck", color_crop=(240, 240, 240), states=["STATIONARY"] * 11),
            _record(3, [(10 * i, 90) for i in range(11)], cls="car", color_crop=(200, 80, 20)),  # blue, avoids
            _record(4, [(100 - 10 * i, 52) for i in range(11)], cls="truck", color_crop=(0, 0, 230)),  # drives left
        ]
        for r in recs:
            r["quality"]["map_registered"] = True
            for p in r["points"]:
                p["map_x"], p["map_y"] = p["ref_x"] + 100, p["ref_y"] + 100
        put = lambda no, data: f"5/images/{self.entity.pk}/vehicles/thumbs/track_{no:03d}.jpg"  # noqa: E731
        object_store.write_tracks({"video": self.entity, "account_id": "5"}, "vehicles", recs,
                                  dt.datetime(2026, 12, 1, tzinfo=dt.timezone.utc),
                                  {"map_registered": True, "map_size": [400, 300]}, put)
        object_store.write_tracks({"video": self.entity2, "account_id": "5"}, "vehicles", [_record(1, [(0, 0), (1, 0)])],
                                  dt.datetime(2026, 12, 20, tzinfo=dt.timezone.utc), {}, put)
        object_store.write_tracks({"video": self.foreign, "account_id": "6"}, "vehicles", [_record(1, [(0, 0), (1, 0)])],
                                  None, {}, put)

    def get(self, url, **params):
        with patch("core.azure.blob.read_sas_for_blob", side_effect=lambda c, n, **k: f"https://x/{n}?sig=1"), \
                patch("core.azure.config.AzureEnvironmentConfig.from_settings", return_value=object()):
            return self.client.get(url, params)

    def ids(self, **params):
        resp = self.get("/api/v1/videos/objects/", account_id="5", video_id=self.entity.pk, **params)
        assert resp.status_code == 200, resp.content
        return sorted(r["track_no"] for r in resp.json()["results"])


class WriterTests(StoreFixture):
    def test_rows_points_and_derived_fields(self):
        assert ObjectTrack.objects.filter(video=self.entity).count() == 4
        t1 = ObjectTrack.objects.get(video=self.entity, track_no=1)
        assert t1.color_name == "red" and t1.heading_deg == 90.0 and t1.points.count() == 11
        assert t1.map_min_x == 100.0 and t1.thumbnail_blob.endswith("track_001.jpg")
        t2 = ObjectTrack.objects.get(video=self.entity, track_no=2)
        assert t2.dominant_state == "STATIONARY" and t2.longest_stop_s == 5.0 and t2.color_name == "white"

    def test_rerun_replaces_rows(self):
        object_store.write_tracks({"video": self.entity, "account_id": "5"}, "vehicles",
                                  [_record(9, [(0, 0), (5, 0)])], None, {}, lambda no, d: None)
        assert list(ObjectTrack.objects.filter(video=self.entity).values_list("track_no", flat=True)) == [9]
        assert TrackPoint.objects.filter(track__video=self.entity).count() == 2

    def test_save_vehicle_run_without_map(self):
        col = ObjectCollector()
        rep = {"tracks": []}
        with patch.object(object_store, "load_map_image", return_value=(None, None)):
            out = object_store.save_vehicle_run("5", self.entity.pk, rep, col, config=object())
        assert out == {"saved": True, "tracks": 0, "points": 0, "mapRegistered": False, "mapSource": None}
        assert object_store.save_vehicle_run("5", 999999, rep, col, config=object())["saved"] is False

    def test_georeference_places_points(self):
        recs = [_record(1, [(0, 0), (10, 0)])]
        object_store.georeference(recs, np.array([[2, 0, 5], [0, 2, 7], [0, 0, 1]], dtype=float))
        assert [(p["map_x"], p["map_y"]) for p in recs[0]["points"]] == [(5.0, 7.0), (25.0, 7.0)]

    def test_sort_run_for_upload(self):
        from apps.analytics.routines.tracking import trajectory_reconstruction_routine

        dets = [[{"bbox": [10 + 8 * i, 40, 20, 10], "label": "car", "score": 0.9},
                 {"bbox": [200, 100, 20, 10], "label": "car", "score": 0.9}] for i in range(12)]
        frames = [np.zeros((240, 320, 3), np.uint8)] * 12
        result = trajectory_reconstruction_routine(frames, detections_per_frame=dets, fps=10.0, min_hits=1)
        upload = Video.objects.create(user=self.user, title="clip", file="videos/clip.mp4")
        out = object_store.save_sort_run(upload, result, video_path=None, fps=10.0, frame_step=1)
        assert out["saved"] and out["tracks"] == 2
        rows = ObjectTrack.objects.filter(upload=upload, source="sort")
        assert set(rows.values_list("dominant_state", flat=True)) == {"MOVING", "STATIONARY"}
        assert all(r.quality["ground_compensated"] is False for r in rows)
        resp = self.get("/api/v1/videos/objects/", upload_id=upload.pk, state="moving")
        assert resp.status_code == 200 and resp.json()["count"] == 1
        assert resp.json()["results"][0]["ground_compensated"] is False
        self.client.force_authenticate(user=self.other)
        assert self.get("/api/v1/videos/objects/", upload_id=upload.pk).status_code == 404

    def test_analysis_hook_writes_store(self):
        from apps.analytics.tasks import _store_trajectories

        upload = Video.objects.create(user=self.user, title="clip", file="videos/clip.mp4")

        class A:  # the parts of Analysis the hook reads
            id, video = 1, upload

        traj = {"trajectories": [{"track_id": 1, "label": "object", "points": [
            {"frame": i, "t": None, "centroid": [10 + i, 10], "bbox": [5 + i, 5, 10, 10], "score": 1.0}
            for i in range(5)]}]}
        _store_trajectories(A, {"video_routines": {"trajectory_reconstruction": traj}},
                            {"trajectory_reconstruction": {"fps": 5.0}}, "missing.mp4", 1, 10)
        row = ObjectTrack.objects.get(upload=upload)
        assert row.last_t == pytest.approx(0.8)
        _store_trajectories(A, {"video_routines": {}}, None, "missing.mp4", 1, 10)  # no SORT run: no-op


class QueryTests(StoreFixture):
    def test_scope_and_isolation(self):
        assert self.get("/api/v1/videos/objects/").status_code == 400
        assert self.get("/api/v1/videos/objects/", account_id="6").status_code == 403
        assert self.get("/api/v1/videos/objects/", account_id="5", video_id=self.foreign.pk).status_code == 404
        resp = self.get("/api/v1/videos/objects/", account_id="5")
        assert resp.json()["count"] == 5  # both of account 5's videos, none of account 6's
        assert resp.json()["results"][0]["thumbnailUrl"].startswith("https://x/5/images/")
        self.client.logout()
        assert self.client.get("/api/v1/videos/objects/", {"account_id": "5"}).status_code in (401, 403)

    def test_attribute_filters_and_ordering(self):
        assert self.ids(**{"class": "truck"}) == [2, 4]
        assert self.ids(color="red") == [1, 4]
        assert self.ids(color="red", **{"class": "car"}) == [1]
        assert self.ids(state="stationary") == [2]
        assert self.ids(min_stop=3) == [2]
        assert self.ids(heading=90, heading_tol=20) == [1, 3]
        assert self.ids(heading=270) == [4]
        resp = self.get("/api/v1/videos/objects/", account_id="5", video_id=self.entity.pk, ordering="-track", limit=2)
        body = resp.json()
        assert [r["track_no"] for r in body["results"]] == [4, 3] and body["count"] == 4

    def test_time_and_recorded_filters(self):
        resp = self.get("/api/v1/videos/objects/", account_id="5", recorded_from="2026-12-10")
        assert [r["video_id"] for r in resp.json()["results"]] == [self.entity2.pk]
        resp = self.get("/api/v1/videos/objects/", account_id="5", recorded_to="2026-12-01")
        assert resp.json()["count"] == 4
        assert self.ids(t_from=100) == []

    def test_bbox_and_area_filters(self):
        assert self.ids(bbox="140,140,160,160") == [1, 2, 4]
        assert self.ids(bbox="140,140,160,160", space="ref") == []
        square_map = "140,140;160,140;160,160;140,160"
        assert self.ids(enters=square_map) == [1, 2, 4]
        assert self.ids(avoids=square_map) == [3]
        assert self.ids(enters="40,40;60,40;60,60;40,60", space="ref") == [1, 2, 4]
        assert self.ids(dwell_in=square_map, min_dwell=3) == [2]
        assert self.ids(in_area=square_map, t_from=4.5, t_to=5) == [2]

    def test_line_sequence_turn_and_similar(self):
        line = "150,100;150,200"
        assert self.ids(crosses=line) == [1, 3, 4]
        assert self.ids(crosses=line, direction="right_to_left") == [1, 3]
        assert self.ids(crosses=line, direction="left_to_right") == [4]
        za = Zone.objects.create(user=self.user, name="west", kind="polygon", coords=[[95, 140], [125, 140], [125, 160], [95, 160]])
        zb = Zone.objects.create(user=self.user, name="east", kind="polygon", coords=[[175, 140], [205, 140], [205, 160], [175, 160]])
        assert self.ids(sequence=f"{za.pk},{zb.pk}") == [1]
        assert self.ids(sequence=f"{zb.pk},{za.pk}") == [4]
        assert self.ids(turn="left") == []
        t1 = ObjectTrack.objects.get(video=self.entity, track_no=1)
        assert self.ids(similar_path_to=t1.pk, max_frechet=5) == []
        assert self.ids(similar_path_to=t1.pk, max_frechet=45) == [3]

    def test_bad_parameters(self):
        for params in ({"min_speed": "fast"}, {"bbox": "1,2,3"}, {"space": "geo"}, {"enters": "1,2;3,4"},
                       {"crosses": "abc"}, {"direction": "up"}, {"turn": "around"}, {"ordering": "colour"},
                       {"enters": "99999"}, {"sequence": "1"}, {"limit": "-1"}):
            resp = self.get("/api/v1/videos/objects/", account_id="5", video_id=self.entity.pk, **params)
            assert resp.status_code == 400, params
        line_zone = Zone.objects.create(user=self.user, name="l", kind="line", coords=[[0, 0], [1, 1]])
        resp = self.get("/api/v1/videos/objects/", account_id="5", enters=str(line_zone.pk))
        assert resp.status_code == 400 and "line" in resp.json()["error"]
        foreign_zone = Zone.objects.create(user=self.other, name="f", kind="polygon", coords=SQUARE)
        assert self.get("/api/v1/videos/objects/", account_id="5", enters=str(foreign_zone.pk)).status_code == 400
        foreign_track = ObjectTrack.objects.get(video=self.foreign)
        assert self.get("/api/v1/videos/objects/", account_id="5",
                        similar_path_to=str(foreign_track.pk)).status_code == 400

    def test_include_points(self):
        resp = self.get("/api/v1/videos/objects/", account_id="5", video_id=self.entity.pk, include="points",
                        **{"class": "truck"}, state="stationary")
        pts = resp.json()["results"][0]["points"]
        assert len(pts) == 11 and pts[0]["map"] == [150.0, 150.0] and pts[0]["state"] == "STATIONARY"

    def test_stats(self):
        resp = self.get("/api/v1/videos/objects/stats/", account_id="5", video_id=self.entity.pk)
        body = resp.json()
        assert body["total"] == 4 and {g["key"]: g["count"] for g in body["groups"]} == {"car": 2, "truck": 2}
        assert body["peak_simultaneous"] == 4
        body = self.get("/api/v1/videos/objects/stats/", account_id="5", video_id=self.entity.pk,
                        group_by="color").json()
        assert {g["key"]: g["count"] for g in body["groups"]} == {"red": 2, "white": 1, "blue": 1}
        body = self.get("/api/v1/videos/objects/stats/", account_id="5", video_id=self.entity.pk,
                        group_by="minute", in_area="140,140;160,140;160,160;140,160").json()
        assert body["groups"] == [{"minute": 0, "count": 3}]
        assert self.get("/api/v1/videos/objects/stats/", account_id="5", group_by="speed").status_code == 400

    def test_heatmap(self):
        with patch("core.azure.blob.put_blob_and_sas", return_value="https://x/heat.png?sig=1") as put:
            resp = self.get("/api/v1/videos/objects/heatmap/", account_id="5", video_id=self.entity.pk,
                            kind="dwell", cell=10)
        body = resp.json()
        assert resp.status_code == 200 and body["pngUrl"] == "https://x/heat.png?sig=1"
        assert body["extent"] == [0.0, 0.0, 400.0, 300.0] and body["hotspots"][0]["x"] == 155.0
        assert put.call_args.args[1] == f"5/images/{self.entity.pk}/objects/heatmap_dwell.png"
        assert self.get("/api/v1/videos/objects/heatmap/", account_id="5").status_code == 400
        assert self.get("/api/v1/videos/objects/heatmap/", account_id="5", video_id=self.entity.pk,
                        kind="speed").status_code == 400
        with patch("core.azure.blob.put_blob_and_sas", return_value="u"):
            body = self.get("/api/v1/videos/objects/heatmap/", account_id="5", video_id=self.entity.pk,
                            kind="paths", space="ref", include="grid").json()
        assert body["tracks"] == 4 and isinstance(body["grid"], list)


class ZoneTests(StoreFixture):
    url = "/api/v1/videos/zones/"

    def test_crud_and_isolation(self):
        resp = self.client.post(self.url, {"name": "lot", "kind": "polygon", "coords": SQUARE, "space": "ref",
                                           "video_id": self.entity.pk}, format="json")
        assert resp.status_code == 201, resp.content
        zid = resp.json()["id"]
        assert self.client.get(self.url, {"video_id": self.entity.pk}).json()[0]["name"] == "lot"
        resp = self.client.patch(f"{self.url}{zid}/", {"name": "car park"}, format="json")
        assert resp.status_code == 200 and resp.json()["name"] == "car park"
        assert self.ids(enters=str(zid), space="ref") == [1, 2, 4]
        self.client.force_authenticate(user=self.other)
        assert self.client.get(f"{self.url}{zid}/").status_code == 404
        assert self.client.delete(f"{self.url}{zid}/").status_code == 404
        self.client.force_authenticate(user=self.user)
        assert self.client.delete(f"{self.url}{zid}/").status_code == 204

    def test_validation(self):
        bad = [{"name": "x", "kind": "polygon", "coords": [[0, 0], [1, 1]]},
               {"name": "x", "kind": "polygon", "coords": [[0, 0], [10, 10], [10, 0], [0, 10]]},  # bow tie
               {"name": "x", "kind": "line", "coords": "nope"},
               {"name": "x", "kind": "line", "coords": [[0, 0], [1, 1]], "video_id": self.foreign.pk}]
        for body in bad:
            assert self.client.post(self.url, body, format="json").status_code == 400, body
        assert self.client.post(self.url, {"name": "gate", "kind": "line", "coords": [[0, 0], [1, 1]]},
                                format="json").status_code == 201


class ChatTests(StoreFixture):
    def test_filters_from_question(self):
        from apps.videos.object_chat import filters_from_question

        assert filters_from_question("How many red trucks were parked?") == {
            "class": ["truck"], "color": ["red"], "state": ["STATIONARY"]}
        assert filters_from_question("cars not moving")["state"] == ["STATIONARY"]

    def test_chat_facts_and_tracking_context(self):
        from apps.videos.object_chat import chat_facts
        from core.azure import chat_tracking

        text = chat_facts("how many red trucks?", "5", self.entity.pk)
        assert "4 tracked objects" in text and "class=truck, color=red" in text
        assert "Tracks matching the question (class=truck, color=red): 1." in text
        assert chat_facts("how many cars?", "6", self.entity.pk) is None  # another account's video
        report = {"vehicles": {"unique_track_ids": 4}, "tracks": []}
        with patch.object(chat_tracking, "load_report", return_value=report), \
                patch("core.azure.config.AzureEnvironmentConfig.from_settings", return_value=object()):
            ctx = chat_tracking.tracking_context("how many red trucks?", "5", self.entity.pk)
        assert ctx.index("Object store") < ctx.index(chat_tracking.HEADING)
        with patch.object(chat_tracking, "load_report", return_value=None), \
                patch("core.azure.config.AzureEnvironmentConfig.from_settings", side_effect=RuntimeError):
            ctx = chat_tracking.tracking_context("parked cars?", "5", self.entity.pk)
        assert ctx.startswith("Object store") and "state=stationary" in ctx



@override_settings(DVSA_OBJECTS_STORE="false")
class SwitchedOffTests(StoreFixture):
    """With the store off nothing reads or writes it; the rest of the API is unchanged."""

    def test_endpoints_return_503_after_authentication(self):
        urls = [("/api/v1/videos/objects/", {"account_id": "5", "video_id": self.entity.pk}),
                ("/api/v1/videos/objects/stats/", {"account_id": "5", "video_id": self.entity.pk}),
                ("/api/v1/videos/objects/heatmap/", {"account_id": "5", "video_id": self.entity.pk}),
                ("/api/v1/videos/zones/", {}), ("/api/v1/videos/zones/1/", {})]
        for url, params in urls:
            resp = self.get(url, **params)
            assert resp.status_code == 503, url
            assert resp.json()["unavailable"] is True and "DVSA_OBJECTS_STORE" in resp.json()["reason"]
        resp = self.client.post("/api/v1/videos/zones/", {"name": "lot", "kind": "line", "coords": [[0, 0], [1, 1]]},
                                format="json")
        assert resp.status_code == 503 and not Zone.objects.exists()
        anon = APIClient()
        assert anon.get("/api/v1/videos/objects/", {"account_id": "5"}).status_code == 401

    def test_chat_gets_only_the_report(self):
        from core.azure import chat_tracking

        report = {"vehicles": {"unique_track_ids": 4}, "tracks": []}
        with patch.object(chat_tracking, "load_report", return_value=report), \
                patch("core.azure.config.AzureEnvironmentConfig.from_settings", return_value=object()), \
                patch("apps.videos.object_chat.chat_facts") as facts:
            ctx = chat_tracking.tracking_context("how many red trucks?", "5", self.entity.pk)
        facts.assert_not_called()
        assert ctx.startswith(chat_tracking.HEADING) and "Object store" not in ctx

    def test_analysis_hook_does_not_write(self):
        from apps.analytics.tasks import _store_trajectories

        upload = Video.objects.create(user=self.user, title="clip", file="videos/clip.mp4")

        class A:
            id, video = 1, upload

        traj = {"trajectories": [{"track_id": 1, "label": "object", "points": [
            {"frame": i, "t": None, "centroid": [10 + i, 10], "bbox": [5 + i, 5, 10, 10], "score": 1.0}
            for i in range(5)]}]}
        _store_trajectories(A, {"video_routines": {"trajectory_reconstruction": traj}},
                            {"trajectory_reconstruction": {"fps": 5.0}}, "missing.mp4", 1, 10)
        assert not ObjectTrack.objects.filter(upload=upload).exists()

# ----- the /vehicles endpoint fills the store ----------------------------------------------------
class VehiclesEndpointStore(StoreFixture):
    def _put(self, data, pipeline):
        tmp = os.path.join(os.environ.get("TEMP", "/tmp"), "objects-test.mp4")
        with open(tmp, "wb") as fh:
            fh.write(b"x")
        with patch("apps.videos.vehicles.existing_result", return_value=None), \
                patch("core.vehicles.detector.runtime_missing", return_value=None), \
                patch("core.azure.blob.download_blob_to_temp", return_value=tmp), \
                patch("core.vehicles.pipeline.run_vehicle_pipeline", side_effect=pipeline), \
                patch("core.azure.blob.put_blob_and_sas", return_value="https://x/y?sig=1"), \
                patch("core.azure.config.AzureEnvironmentConfig.from_settings", return_value=object()), \
                patch.object(object_store, "save_vehicle_run", return_value={"saved": True, "tracks": 0}) as save:
            resp = self.client.put("/api/v1/videos/vehicles/", data, format="json")
        return resp, save

    @staticmethod
    def _pipeline(video_path, out_dir, cfg, make_detector, progress=None, observer=None):
        os.makedirs(out_dir, exist_ok=True)
        for name in ("vehicles_tracked.mp4", "vehicles_tracking.json"):
            with open(os.path.join(out_dir, name), "w") as fh:
                fh.write("{}")
        VehiclesEndpointStore.observer = observer
        return {"tracks": []}

    def test_whole_video_run_saves_and_clip_run_does_not(self):
        resp, save = self._put({"account_id": "5", "video_id": self.entity.pk}, self._pipeline)
        assert resp.status_code == 200 and resp.json()["objectStore"]["saved"] is True
        assert isinstance(self.observer, ObjectCollector) and save.call_count == 1
        resp, save = self._put({"account_id": "5", "video_id": self.entity.pk, "start_s": 1}, self._pipeline)
        assert resp.status_code == 200 and "objectStore" not in resp.json()
        assert self.observer is None and save.call_count == 0
        with self.settings(DVSA_OBJECTS_STORE="false"):
            resp, save = self._put({"account_id": "5", "video_id": self.entity.pk}, self._pipeline)
        assert "objectStore" not in resp.json() and save.call_count == 0
