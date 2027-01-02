"""Artifact ledger step 4: the catalog endpoint, chat's planner, exact counts, and the local index
of the extracted frames (search without a 3D reconstruction). See docs/object_store_plan.md §3.1.

Offline: blob storage is the in-memory fake from test_ledger; pgvector, the models and Ollama are mocked.
"""

from __future__ import annotations

import datetime
from contextlib import nullcontext
from types import SimpleNamespace
from unittest import mock
from unittest.mock import patch

import numpy as np
from django.test import override_settings

from apps.videos import ledger, object_chat
from apps.videos.models import ImageEntity, ObjectTrack, VideoArtifact
from core.azure import agents as agents_mod
from core.azure.agents import FoundryAgents
from core.local_rag import answer, indexer, planner
from core.local_rag.planner import Plan
from core.vehicles.render import draw_summary, summary_lines
from tests.test_ledger import CONFIG, LedgerFixture


# ----- catalog endpoint ----------------------------------------------------------------------------
class CatalogEndpointTests(LedgerFixture):
    def setUp(self):
        super().setUp()
        p = patch("core.azure.blob.read_sas_for_blob", side_effect=lambda cfg, name, **kw: f"https://link/{name}")
        p.start()
        self.addCleanup(p.stop)
        v = self.video.pk
        ledger.record("5", v, "orthomosaic", f"5/images/{v}/orthomosaic.jpg")
        ledger.record("5", v, "tracks", "videos_objecttrack", store="db")
        ledger.record("5", v, "reconstruction", f"5/images/{v}/vggt/")  # after the tracks: they go stale

    def _get(self, pk=None, **params):
        return self.client.get(f"/api/v1/videos/{pk or self.video.pk}/catalog/", params)

    def test_lists_artifacts_with_state_links_and_why_stale(self):
        r = self._get()
        assert r.status_code == 200, r.content
        body = r.json()
        by_kind = {a["kind"]: a for a in body["artifacts"]}
        assert set(by_kind) == {"orthomosaic", "tracks", "reconstruction"}
        assert by_kind["orthomosaic"]["url"] == f"https://link/5/images/{self.video.pk}/orthomosaic.jpg"
        assert "url" not in by_kind["reconstruction"]  # a folder, not one file
        assert by_kind["tracks"]["stale"] is True and by_kind["tracks"]["state"] == "stale"
        assert "3D reconstruction" in by_kind["tracks"]["staleBecause"]
        assert by_kind["tracks"]["dependsOn"] == ["orthomosaic", "reconstruction"]
        assert by_kind["orthomosaic"]["stale"] is False and by_kind["orthomosaic"]["builtAt"]
        assert body["stale"] == 1 and body["count"] == 3 and body["objectStore"] is True

    def test_refuses_another_accounts_video(self):
        assert self._get(self.foreign.pk).status_code == 404
        assert self._get(account_id="6").status_code == 403

    def test_needs_sign_in(self):
        from rest_framework.test import APIClient

        assert APIClient().get(f"/api/v1/videos/{self.video.pk}/catalog/").status_code in (401, 403)

    def test_leaves_out_tracks_while_the_object_store_is_off(self):
        with override_settings(DVSA_OBJECTS_STORE="false"):
            body = self._get().json()
        assert {a["kind"] for a in body["artifacts"]} == {"orthomosaic", "reconstruction"}
        assert body["objectStore"] is False


# ----- planner ------------------------------------------------------------------------------------
class PlannerTests(LedgerFixture):
    def test_unknown_video_tries_everything_as_before(self):
        p = planner.plan("5", self.video.pk)
        assert not p.known and p.may_have("map") and p.may_have("reconstruction") and p.may_have("tracks")
        assert p.best_index is None and not p.wants_rebuild()
        assert not planner.plan("5", None).known

    def test_extracted_frames_only(self):
        ledger.record("5", self.video.pk, "keyframes", "frame")
        p = planner.plan("5", self.video.pk)
        assert p.known and p.best_index == "frames" and p.may_have("frames")
        assert not p.may_have("reconstruction") and not p.may_have("map") and not p.may_have("tracks")

    def test_a_reconstruction_makes_the_frames_index_worth_rebuilding(self):
        v = self.video.pk
        ledger.record("5", v, "keyframes", "frame")
        ledger.record("5", v, "frame_docs", "dvsa_frame_docs", store="pgvector", variant="frames")
        p = planner.plan("5", v)
        assert p.index == "frames" and not p.index_stale and not p.wants_rebuild()
        ledger.record("5", v, "reconstruction", "vggt/")
        p = planner.plan("5", v)
        assert p.best_index == "local" and p.wants_rebuild() and p.may_have("map")

    def test_re_extracted_frames_make_their_index_stale(self):
        v = self.video.pk
        ledger.record("5", v, "keyframes", "frame")
        ledger.record("5", v, "frame_docs", "dvsa_frame_docs", store="pgvector", variant="frames")
        ledger.record("5", v, "keyframes", "frame")
        p = planner.plan("5", v)
        assert p.index_stale and p.wants_rebuild()
        note = ledger.stale_note("5", v, ["frame_docs:frames"])
        assert "key frames changed" in note and "ask again in a few minutes" in note

    def test_tracks_only_while_the_object_store_is_on(self):
        ledger.record("5", self.video.pk, "tracks", "videos_objecttrack", store="db")
        assert planner.plan("5", self.video.pk).may_have("tracks")
        with override_settings(DVSA_OBJECTS_STORE="false"):
            assert not planner.plan("5", self.video.pk).may_have("tracks")


# ----- exact counts from the object store -----------------------------------------------------------
class ExactAnswerTests(LedgerFixture):
    def setUp(self):
        super().setUp()
        ObjectTrack.objects.bulk_create([
            ObjectTrack(account_id="5", video=self.video, source="vehicles", track_no=n, object_class=cls,
                        color_name=colour, first_t=0.0, last_t=2.0, duration_s=2.0, dominant_state=state)
            for n, cls, colour, state in ((2, "car", "red", "STATIONARY"), (3, "truck", "red", "STATIONARY"),
                                          (4, "truck", "white", "MOVING"))])

    def test_plain_counts(self):
        v = self.video.pk
        text = object_chat.exact_answer("How many cars were there in the video?", "5", v)
        assert text.startswith("2 cars were tracked in this video") and "exact count" in text
        text = object_chat.exact_answer("how many red trucks were parked?", "5", v)
        assert text.startswith("1 red truck was tracked in this video, mostly parked or stopped")
        text = object_chat.exact_answer("How many vehicles?", "5", v)
        assert text.startswith("4 vehicles were tracked") and "By type: car 2, truck 2." in text

    def test_anything_more_than_a_plain_count_goes_on_to_the_other_sources(self):
        v = self.video.pk
        for q in ("how many cars are on the parking garage roof?", "how many storeys has the brown building?",
                  "what colour are the cars?", "how many cars near the bridge at 10 s?"):
            assert object_chat.exact_answer(q, "5", v) is None, q
        assert object_chat.exact_answer("how many cars?", "6", self.foreign.pk) is None  # no tracks there


# ----- the local index of the extracted frames ----------------------------------------------------
class ExtractedFrameIndexTests(LedgerFixture):
    def test_frame_ids_tell_the_sources_apart(self):
        assert indexer.is_extracted("frame12") and not indexer.is_extracted("frame_0012")
        assert indexer.source_of(["frame0", "frame1"]) == "frames"
        assert indexer.source_of(["frame_0001"]) == "local" and indexer.source_of([]) == "local"

    def test_lists_only_this_videos_extracted_frames(self):
        v = self.video.pk
        assert indexer.extracted_frames(CONFIG, "5", v) == {
            "frame0": f"5/images/{v}/frame0.jpg", "frame1": f"5/images/{v}/frame1.jpg"}

    def test_best_source(self):
        with patch("apps.videos.vggt_slam.load_manifest", return_value={"state": "none"}):
            assert indexer.best_source(CONFIG, "5", self.video.pk) == "frames"
            assert indexer.best_source(CONFIG, "6", 999) is None
        manifest = {"state": "completed", "stages": {"keyframes": {"files": ["vggt/data/keyframes/frame_0001.jpg"]}}}
        with patch("apps.videos.vggt_slam.load_manifest", return_value=manifest):
            assert indexer.best_source(CONFIG, "5", self.video.pk) == "local"

    def test_index_video_from_extracted_frames(self):
        v = self.video.pk
        ImageEntity.objects.bulk_create([
            ImageEntity(video=self.video, account_id="5", index_name="", sas_url="u", timestamp=datetime.time(0, 0, s))
            for s in (0, 10)])
        ledger.record("5", v, "keyframes", f"5/images/{v}/frame")
        ledger.record("5", v, "frame_docs", "dvsa_frame_docs", store="pgvector", variant="local")  # replaced
        stored = {}
        from core.local_rag import captions, embed, store
        from apps.videos import snapshots

        with patch.object(captions, "caption_blobs",
                          return_value={"frame0": "A bridge over a river.", "frame1": "Cars on a road", }) as cap, \
                patch.object(embed, "embed_documents", side_effect=lambda texts: [[0.1] * 4 for _ in texts]), \
                patch.object(store, "delete_video"), \
                patch.object(store, "upsert", side_effect=lambda a, b, docs, m: stored.setdefault("docs", docs)
                             and len(docs)), \
                patch.object(snapshots, "snapshot_local_docs", return_value="snap"):
            summary = indexer.index_video("5", v, config=CONFIG, source="frames")
        assert cap.call_args.kwargs["path"] == f"5/images/{v}/captions/frame_captions.json"
        assert summary["source"] == "frames" and summary["documents"] == 2
        assert [d["content"] for d in stored["docs"]] == [
            "Frame 0 at 0.0 s into the video: A bridge over a river.",
            "Frame 1 at 10.0 s into the video: Cars on a road."]
        rows = VideoArtifact.objects.filter(account_id="5", video_pk=v, kind="frame_docs")
        assert [r.variant for r in rows] == ["frames"]
        assert [d.kind for d in rows.get().depends_on.all()] == ["keyframes"]

    def test_no_frames_at_all(self):
        with patch("apps.videos.vggt_slam.load_manifest", return_value={}):
            try:
                indexer.index_video("6", 999, config=CONFIG)
            except RuntimeError as exc:
                assert "extract its frames" in str(exc)
            else:
                raise AssertionError("expected RuntimeError")

    def test_looking_at_an_extracted_frame_reads_its_blob(self):
        from core.local_rag import look

        v = self.video.pk
        self.container.data[f"5/images/{v}/frame1.jpg"] = b"jpeg"
        assert look._images("5", v, ["frame1", "frame_0001"]) == [b"jpeg", None]  # extracted: the video folder
        assert look._label({"frame": "frame1", "t": 10.0}) == "frame 1 (10.0 s into the flight)"
        assert look._label({"frame": "frame_0003", "t": None}) == "keyframe 3"


# ----- chat: local hits with a plan -----------------------------------------------------------------
KNOWN_FRAMES = Plan(known=True, kinds={"keyframes"})


@override_settings(DVSA_LOCAL_RAG="true", DVSA_PGVECTOR_URL="postgresql://x")
def test_a_missing_index_is_built_from_the_extracted_frames():
    why = {}
    with patch.object(indexer, "index_status", return_value=indexer.MISSING), \
            patch.object(indexer, "get_state", return_value={"state": "none"}), \
            patch.object(indexer, "start") as start:
        assert agents_mod._local_rag_hits("q", "1", "4", 1e12, plan=KNOWN_FRAMES, why=why) == []
    start.assert_called_once_with("1", "4", source="frames")
    assert why["reason"] == "indexing"


@override_settings(DVSA_LOCAL_RAG="true", DVSA_PGVECTOR_URL="postgresql://x")
def test_a_video_with_no_frames_says_so():
    why = {}
    with patch.object(indexer, "index_status", return_value=indexer.MISSING), \
            patch.object(indexer, "get_state", return_value={"state": "none"}), \
            patch.object(indexer, "start"):
        agents_mod._local_rag_hits("q", "1", "4", 1e12, plan=Plan(known=True, kinds={"orthomosaic"}), why=why)
    assert why["reason"] == "no_frames"


@override_settings(DVSA_LOCAL_RAG="true", DVSA_PGVECTOR_URL="postgresql://x")
def test_a_stale_index_still_answers_while_it_is_rebuilt():
    plan = Plan(known=True, kinds={"keyframes", "reconstruction"}, index="frames")
    with patch.object(indexer, "index_status", return_value=indexer.READY), \
            patch.object(indexer, "get_state", return_value={"state": "completed"}), \
            patch.object(indexer, "start") as start, \
            patch.object(answer, "gather", return_value=["hit"]):
        assert agents_mod._local_rag_hits("q", "1", "4", 1e12, plan=plan) == ["hit"]
    start.assert_called_once_with("1", "4", source="local")
    why = {}
    with patch.object(indexer, "index_status", return_value=indexer.READY), \
            patch.object(answer, "gather", return_value=[]):
        assert agents_mod._local_rag_hits("q", "1", "4", 1e12, plan=KNOWN_FRAMES, why=why) == []
    assert why["reason"] == "no_match"


# ----- chat: the planner decides ------------------------------------------------------------------
def _agents(monkeypatch, plan, vggt=False):
    a = FoundryAgents(SimpleNamespace(chat_agent_name="c", agent_model="m"))
    monkeypatch.setattr(type(a), "configured", property(lambda self: True))
    monkeypatch.setattr(agents_mod, "search_service_up", lambda cfg: False)
    monkeypatch.setattr(agents_mod, "_vggt_enabled", lambda: vggt)
    monkeypatch.setattr(agents_mod, "_chat_plan", lambda *x: plan)
    monkeypatch.setattr(agents_mod, "_exact_answer", lambda *x: None)
    monkeypatch.setattr(a, "_agents_client", lambda: nullcontext(mock.MagicMock()))
    return a


def test_search_down_without_3d_answers_from_the_extracted_frames(monkeypatch):
    a = _agents(monkeypatch, KNOWN_FRAMES)
    hits = [{"frame": "frame1", "content": "Frame 1: a bridge.", "t": 10.0}]
    monkeypatch.setattr(agents_mod, "_local_rag_hits", lambda *x, **k: hits)
    monkeypatch.setattr(agents_mod, "_local_rag_look", lambda *x: [])
    seen = {}

    def local_answer(q, h, scene, deadline, looks=None, *_ids):
        seen["scene"], seen["hits"] = scene, h
        return "There is a footbridge at 10 s."

    monkeypatch.setattr(agents_mod, "_local_rag_answer", local_answer)
    monkeypatch.setattr(a, "run_scene_map_agent", mock.Mock(side_effect=AssertionError("no 3D here")))
    media = {}
    assert a.synthesize_from_chat_agent("is there a bridge?", "1", "4", media=media) == \
        "There is a footbridge at 10 s."
    assert seen["scene"] is None and seen["hits"] == hits
    assert media["usedKinds"] == ["frame_docs:frames"]


def test_search_down_without_3d_says_why_nothing_came_back(monkeypatch):
    a = _agents(monkeypatch, KNOWN_FRAMES)

    def hits(*x, why=None, **k):
        why["reason"] = "indexing"
        return []

    monkeypatch.setattr(agents_mod, "_local_rag_hits", hits)
    assert a.synthesize_from_chat_agent("is there a bridge?", "1", "4") == agents_mod._FRAMES_MESSAGES["indexing"]
    assert a.synthesize_from_chat_agent("is there a bridge?", "1", None) == agents_mod._SEARCH_DOWN_MESSAGE


def test_3d_on_but_no_reconstruction_uses_the_frames_too(monkeypatch):
    a = _agents(monkeypatch, KNOWN_FRAMES, vggt=True)
    monkeypatch.setattr(agents_mod, "_local_rag_hits", lambda *x, **k: [{"frame": "frame0", "content": "c", "t": 0}])
    monkeypatch.setattr(agents_mod, "_local_rag_look", lambda *x: [])
    monkeypatch.setattr(agents_mod, "_local_rag_answer", lambda *x: "FRAMES")
    monkeypatch.setattr(a, "run_scene_map_agent", mock.Mock(side_effect=AssertionError("no reconstruction")))
    assert a.synthesize_from_chat_agent("is there a bridge?", "1", "4") == "FRAMES"


def test_an_exact_count_needs_no_model(monkeypatch):
    a = _agents(monkeypatch, Plan(known=True, kinds={"tracks"}))
    monkeypatch.setattr(agents_mod, "_exact_answer", lambda *x: "2 cars were tracked in this video.")
    monkeypatch.setattr(agents_mod, "search_service_up", mock.Mock(side_effect=AssertionError("not needed")))
    monkeypatch.setattr(agents_mod, "_local_rag_answer", mock.Mock(side_effect=AssertionError("no model")))
    media = {}
    assert a.synthesize_from_chat_agent("how many cars?", "1", "4", media=media).startswith("2 cars")
    assert media == {"exactAnswer": True, "usedKinds": ["tracks"]}


def test_no_map_no_map_answer(monkeypatch):
    a = _agents(monkeypatch, KNOWN_FRAMES)
    monkeypatch.setattr(agents_mod, "_map_answer", mock.Mock(side_effect=AssertionError("no map to read")))
    monkeypatch.setattr(agents_mod, "_local_rag_hits", lambda *x, why=None, **k: why.update(reason="no_frames") or [])
    assert a.synthesize_from_chat_agent("use the orthomosaic: where is the bridge?", "1", "4") == \
        agents_mod._FRAMES_MESSAGES["no_frames"]


# ----- tracked video: the closing card ------------------------------------------------------------
VEHICLES = {"unique_track_ids": 101, "unique_track_ids_lasting_ge_1s": 86, "peak_simultaneous_tracked": 49,
            "peak_at_t": 0.667, "by_class": {"car": 94, "truck": 5, "bus": 2, "motorcycle": 0, "bicycle": 0},
            "tracks_by_dominant_state": {"moving": 66, "stationary": 28, "unknown": 7}}


def test_closing_card_shows_the_whole_runs_totals():
    text = [s for s, _ in summary_lines(VEHICLES, 14.2)]
    assert text[0] == "Whole video (00:14.20): vehicle tracking totals"
    assert "vehicles tracked: 101 IDs (86 lasting at least 1 s)" in text
    assert "most at once: 49 (at 00:00.67)" in text
    assert "car 94  truck 5  bus 2  moto 0  bike 0" in text
    assert "mostly MOVING 66" in text and "mostly STATIONARY 28" in text and "UNKNOWN 7" in text
    frame = np.full((360, 640, 3), 200, np.uint8)
    card = draw_summary(frame, VEHICLES, 14.2, (320, 180))
    assert card.shape == (180, 320, 3) and card.mean() < frame.mean()  # dimmed, with text on it
