"""Ask about this video must keep working when Azure AI Search is down: answer from the 3D map.

Live symptom (account 5 / video 2): the search service was deleted, every agent timed out and the
chat answered "no pedestrian overpass is visible" although the frames show one.
"""

import json
import os
import urllib.error
from contextlib import nullcontext
from types import SimpleNamespace
from unittest import mock

import pytest
from django.test import override_settings

from apps.videos import vggt_slam
from core.azure import agents as agents_mod
from core.azure.agents import FoundryAgents, extract_search_phrase, search_service_up


# ------------------------------------------------------------------ phrase extraction
@pytest.mark.parametrize("question,phrase", [
    ("How far from the start is the pedestrian overpass across the railway track?", "pedestrian overpass"),
    ("Where is the red car?", "red car"),
    ("Can you see a footbridge over the tracks", "footbridge"),
    ("Provide a complete analysis of this drone video: describe the scene.", None),
    ("How many trucks?", "trucks"),
    ("How many buildings are encountered in this video?", "buildings"),
    ("where is the factory?", "factory"),
    # descriptive detail is kept; CLIP matches the whole description better than the head noun
    ("How far away from the start is a parking garage with cars on rooftop", "parking garage with cars on rooftop"),
    ("How far away from the start is a building with circular roof structure?",
     "building with circular roof structure"),
    ("How big is the triangular parking garage?", "triangular parking garage"),
    # "show me the ...", a named keyframe, and bare terms (live test on video 1, 2026-12-17)
    ("show me the parking garage keyframe 117", "parking garage"),
    ("show me the parking garage", "parking garage"),
    ("Find me a red car in frame #12", "red car"),
    ("parking garage", "parking garage"),
    ("show me parking garage", "parking garage"),
    ("summarise the video", None),
    ("what is in keyframe 12?", None),
])
def test_heuristic_phrase(question, phrase):
    assert agents_mod._heuristic_phrase(question) == phrase


@pytest.mark.parametrize("question,number", [
    ("show me the parking garage keyframe 117", 117), ("what is in key frame no. 3?", 3),
    ("frame #12 please", 12), ("where is the parking garage?", None)])
def test_keyframe_reference(question, number):
    assert agents_mod.keyframe_reference(question) == number


def test_phrase_uses_azure_openai_when_available():
    cfg = SimpleNamespace(openai_endpoint="https://oai", openai_api_key="k", gpt_deployment="gpt")
    with mock.patch("apps.observability.llm.AzureOpenAIChatClient.complete", return_value=" 'Pedestrian Overpass'. "):
        assert extract_search_phrase(cfg, "How far is it?") == "pedestrian overpass"
    with mock.patch("apps.observability.llm.AzureOpenAIChatClient.complete", return_value="NONE"):
        assert extract_search_phrase(cfg, "Where is the car?") is None


def test_phrase_falls_back_when_openai_is_unreachable():
    cfg = SimpleNamespace(openai_endpoint="https://oai", openai_api_key="k", gpt_deployment="gpt")
    with mock.patch("apps.observability.llm.AzureOpenAIChatClient.complete", side_effect=OSError("down")):
        assert extract_search_phrase(cfg, "Where is the pedestrian overpass?") == "pedestrian overpass"
    assert extract_search_phrase(SimpleNamespace(), "Where is the pedestrian overpass?") == "pedestrian overpass"


# ----------------------------------------------------------------------- health probe
@pytest.fixture(autouse=True)
def _fresh_probe_cache():
    agents_mod._search_probe_cache.clear()
    yield
    agents_mod._search_probe_cache.clear()


def test_probe_detects_a_deleted_service_and_caches_it():
    cfg = SimpleNamespace(search_endpoint="https://srch-gone.search.windows.net")
    with mock.patch("socket.getaddrinfo", side_effect=OSError("getaddrinfo failed")) as dns:
        assert search_service_up(cfg) is False
        assert search_service_up(cfg) is False
    assert dns.call_count == 1


def test_probe_counts_http_errors_as_up_and_no_endpoint_as_up():
    cfg = SimpleNamespace(search_endpoint="https://srch.search.windows.net")
    err = urllib.error.HTTPError("https://srch", 403, "Forbidden", {}, None)
    with mock.patch("socket.getaddrinfo"), mock.patch("urllib.request.urlopen", side_effect=err):
        assert search_service_up(cfg) is True
    assert search_service_up(SimpleNamespace()) is True


# ------------------------------------------------------------------- chat orchestration
SCENE = {"text": "In the 3D semantic map of this video, “pedestrian overpass” is clearest in keyframe 31.",
         "image_url": "https://sa/heat.png?sig=x", "state": "completed", "term": "pedestrian overpass"}


def _agents(monkeypatch, *, search_up, scene):
    a = FoundryAgents(SimpleNamespace(chat_agent_name="chat-agent-in-a-team", agent_model="m"))
    monkeypatch.setattr(type(a), "configured", property(lambda self: True))
    team = mock.Mock(return_value="TEAM says tracks")
    for name in ("run_connected_agent", "run_function_tools", "run_analyzer_tools", "run_qwen_agent"):
        monkeypatch.setattr(a, name, team)
    monkeypatch.setattr(a, "run_scene_map_agent", lambda *args, **kw: scene)
    monkeypatch.setattr(agents_mod, "search_service_up", lambda cfg: search_up)
    monkeypatch.setattr(agents_mod, "_vggt_enabled", lambda: True)
    monkeypatch.setattr(a, "_agents_client", lambda: nullcontext(mock.MagicMock()))
    monkeypatch.setattr(a, "_find_agent", lambda client, name: SimpleNamespace(id="chat"))
    return a, team


def test_search_down_answers_from_the_3d_map_without_the_team(monkeypatch):
    a, team = _agents(monkeypatch, search_up=False, scene=SCENE)
    media = {}
    out = a.synthesize_from_chat_agent("How far is the pedestrian overpass?", "5", "2", media=media)
    assert out == SCENE["text"] and media == {"imageUrl": SCENE["image_url"]}
    team.assert_not_called()


OVERVIEW = {"text": "This 46 s drone flight was sampled into 58 keyframes …", "image_url": "https://sa/ortho.png?sig=x"}


def _no_internal_names(text):
    return all(word not in text.lower() for word in ("search service", "azure", "agent", "index"))


def test_search_down_without_a_3d_map_says_so_instead_of_guessing(monkeypatch):
    a, team = _agents(monkeypatch, search_up=False, scene=None)
    monkeypatch.setattr(a, "_scene_overview", lambda *x: None)
    monkeypatch.setattr(a, "_has_scene_map", lambda *x: False)
    out = a.synthesize_from_chat_agent("How far is the pedestrian overpass?", "5", "2")
    assert out.startswith("Frame search is unavailable right now.") and "no such" not in out.lower()
    assert "3D reconstruction (VGGT)" in out and _no_internal_names(out)
    team.assert_not_called()


def test_search_down_overview_answers_analyze_from_the_stored_map(monkeypatch):
    a, team = _agents(monkeypatch, search_up=False, scene=None)   # Analyze names no object
    monkeypatch.setattr(a, "_scene_overview", lambda *x: OVERVIEW)
    media = {}
    out = a.synthesize_from_chat_agent("Provide a complete analysis of this drone video", "5", "2", media=media)
    # The overview's image is the orthomosaic, already shown in the 3D panel: not repeated here.
    assert out == OVERVIEW["text"] and media == {}
    team.assert_not_called()


def test_search_down_with_a_map_but_no_overview_asks_for_an_object(monkeypatch):
    a, _ = _agents(monkeypatch, search_up=False, scene=None)
    monkeypatch.setattr(a, "_scene_overview", lambda *x: None)
    monkeypatch.setattr(a, "_has_scene_map", lambda *x: True)
    out = a.synthesize_from_chat_agent("Describe it", "5", "2")
    assert out.startswith("Frame search is unavailable right now. Ask about a specific object")
    assert _no_internal_names(out)


def test_search_down_with_vggt_disabled_is_a_plain_message(monkeypatch):
    a, team = _agents(monkeypatch, search_up=False, scene=SCENE)
    monkeypatch.setattr(agents_mod, "_vggt_enabled", lambda: False)
    assert a.synthesize_from_chat_agent("Where is the bridge?", "5", "2") == "Frame search is unavailable right now."
    team.assert_not_called()


def test_search_up_consolidates_the_3d_map_with_the_team(monkeypatch):
    a, team = _agents(monkeypatch, search_up=True, scene=SCENE)
    seen = {}
    monkeypatch.setattr(a, "_run_agent",
                        lambda client, agent, content, ex, deadline=None: seen.update(c=content) or "Merged.")
    media = {}
    assert a.synthesize_from_chat_agent("How far is the overpass?", "5", "2", media=media) == "Merged."
    assert "[3D Semantic Map Agent Output]:\n" + SCENE["text"] in seen["c"]
    assert "TEAM says tracks" in seen["c"] and media["imageUrl"] == SCENE["image_url"]


def test_no_video_or_vggt_disabled_keeps_the_old_flow(monkeypatch):
    a, team = _agents(monkeypatch, search_up=True, scene=SCENE)
    monkeypatch.setattr(agents_mod, "_vggt_enabled", lambda: False)
    monkeypatch.setattr(a, "_run_agent", lambda *x, **k: "Team only.")
    assert a.synthesize_from_chat_agent("q", "5", "2") == "Team only."


# ------------------------------------------------------------ re-entrant 3D map search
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

    def list_blobs(self, name_starts_with=""):
        return [SimpleNamespace(name=n, last_modified=i) for i, n in enumerate(self.store)
                if n.startswith(name_starts_with)]


PREFIX = "5/images/2/vggt"
RESULT = {"query": "x", "highlighted": 80, "selected_points": 41, "centroid": [0, 0, 0.5],
          "guide_frames": ["frame_0031"], "heatmaps": ["rank01_frame_0031.png", "rank02_frame_0039.png",
                                                       "rank03_frame_0035.png"]}


@pytest.fixture
def store(monkeypatch, tmp_path):
    container = FakeContainer()
    opts = {"engine": "onepass", "checkpoint": "facebook/VGGT-1B-Commercial", "fps": 1.25, "max_frames": 60,
            "voxel_size": 0.02, "precision": "bf16"}
    stages = {s["name"]: s for s in vggt_slam.plan(opts, ["railway track"])}
    files = {"keyframes": ["data/keyframes/frame_0001.jpg"], "reconstruct": ["data/pointclouds/frame_0001.npz"],
             "clip_features": ["data/clip_features/frame_0001_clip.pt"],
             "fuse": ["data/fused_semantic_pointcloud.npz"],
             "query:railway_track": ["output/railway_track/result.json"]}
    manifest = {"state": "completed", "params": {**opts, "queries": ["railway track"]}, "stages": {
        name: {"status": "completed", "fingerprint": stages[name]["fingerprint"], "files": files.get(name, []),
               **({"summary": {"interval_s": 0.8, "duration_s": 46.133}} if name == "keyframes" else {})}
        for name in stages}}
    container.store[f"{PREFIX}/vggt_slam.json"] = json.dumps(manifest).encode()
    for rels in files.values():
        for rel in rels:
            container.store[f"{PREFIX}/{rel}"] = b"x"
    container.store[f"{PREFIX}/output/railway_track/result.json"] = json.dumps(RESULT).encode()
    monkeypatch.setattr(vggt_slam, "_container_client", lambda cfg: container)
    monkeypatch.setattr(vggt_slam, "unavailable_reason", lambda: None)
    monkeypatch.setattr(vggt_slam, "_search_cache_root", lambda: str(tmp_path / "cache"))
    monkeypatch.setattr("core.azure.blob.read_sas_for_blob", lambda cfg, name, **kw: f"https://sa/{name}?sig=x")
    runs = []

    def fake_run_script(script, args, *, cwd, pythonpath):
        runs.append(args)
        term = args[args.index("--query") + 1]
        out = os.path.join(args[args.index("--output_dir") + 1], vggt_slam.query_slug(term))
        os.makedirs(os.path.join(out, "heatmaps"), exist_ok=True)
        extra = {}
        if "--frame_features" in args:
            assert os.path.isfile(args[args.index("--frame_features") + 1])  # restored into the cache
            extra["frame_matches"] = [{"frame_id": "frame_0012", "score": 0.271, "rank": 1},
                                      {"frame_id": "frame_0040", "score": 0.248, "rank": 2}]
        with open(os.path.join(out, "result.json"), "w", encoding="utf-8") as fh:
            json.dump({**RESULT, "query": term, **extra}, fh)
        # inputs were restored into the cache before the script ran
        assert os.path.isfile(os.path.join(cwd, "data", "fused_semantic_pointcloud.npz"))
        return "ok"

    monkeypatch.setattr(vggt_slam, "run_script", fake_run_script)
    return SimpleNamespace(container=container, runs=runs, config=mock.Mock(input_container="input"))


def test_job_query_is_served_from_storage_without_running_anything(store):
    out = vggt_slam.search("5", 2, ["railway track"], config=store.config)["railway track"]
    assert out["state"] == "completed" and out["cached"] is True and store.runs == []
    assert [m["t"] for m in out["matches"]] == [24.0, 30.4, 27.2]
    assert out["heatmap_url"].endswith("output/railway_track/heatmaps/rank01_frame_0031.png?sig=x")


def test_new_term_runs_once_then_is_cached_with_a_sidecar(store):
    first = vggt_slam.search("5", 2, ["pedestrian overpass"], config=store.config)["pedestrian overpass"]
    assert first["state"] == "completed" and first["cached"] is False and len(store.runs) == 1
    side = json.loads(store.container.store[f"{PREFIX}/output/pedestrian_overpass/query.json"])
    assert side["term"] == "pedestrian overpass" and side["fingerprint"]
    again = vggt_slam.search("5", 2, ["pedestrian overpass"], config=store.config)["pedestrian overpass"]
    assert again["cached"] is True and len(store.runs) == 1


def test_stored_results_are_served_even_when_the_gpu_stack_is_missing(store, monkeypatch):
    monkeypatch.setattr(vggt_slam, "unavailable_reason", lambda: "open3d is not installed")
    res = vggt_slam.search("5", 2, ["railway track", "bus stop"], config=store.config)
    assert res["railway track"]["state"] == "completed"
    assert res["bus stop"] == {"term": "bus stop", "state": "unavailable", "reason": "open3d is not installed"}


def test_slow_search_reports_running_and_still_stores_its_result(store, monkeypatch):
    import threading

    gate = threading.Event()
    real = vggt_slam.run_script
    monkeypatch.setattr(vggt_slam, "run_script", lambda *a, **k: (gate.wait(5), real(*a, **k))[1])
    res = vggt_slam.search("5", 2, ["level crossing"], timeout_s=0.05, config=store.config)["level crossing"]
    assert res["state"] == "running"
    gate.set()
    for fut in list(vggt_slam._search_inflight.values()):
        fut.result(timeout=5)
    assert f"{PREFIX}/output/level_crossing/result.json" in store.container.store


def _as_older_pipeline(store):
    """Rewrite the stored manifest as a previous pipeline version wrote it: other fingerprints and
    no ``frame_features`` stage (which did not exist yet), its query fingerprinted on the four
    core stages only."""
    name = f"{PREFIX}/vggt_slam.json"
    manifest = json.loads(store.container.store[name])
    manifest["stages"].pop("frame_features", None)
    old = {n: f"old-{n}" for n in manifest["stages"]}
    query = vggt_slam.plan(vggt_slam._manifest_options(manifest), ["railway track"])[-1]
    legacy_deps = [d for d in query["deps"] if d != "frame_features"]
    old["query:railway_track"] = vggt_slam._fingerprint(query["name"], query["params"], legacy_deps, old)
    for n, st in manifest["stages"].items():
        st["fingerprint"] = old[n]
    store.container.store[name] = json.dumps(manifest).encode()
    return manifest


def test_older_reconstruction_is_still_searchable(store):
    # A pipeline change that adds an output (e.g. cameras.json) changes the planned fingerprints;
    # the stored point clouds, CLIP features and fused cloud a search reads are still valid.
    manifest = _as_older_pipeline(store)
    assert vggt_slam.search_ready(manifest) is None
    out = vggt_slam.search("5", 2, ["railway track", "factory"], config=store.config)
    assert out["railway track"]["state"] == "completed" and out["railway track"]["cached"] is True
    assert out["factory"]["state"] == "completed" and out["factory"]["cached"] is False
    assert [a[a.index("--query") + 1] for a in store.runs] == ["factory"]


FRAME_TAGS = {"model": "ViT-L/14", "frames": [
    {"frame": "frame_0003", "tags": [{"tag": "road", "score": 0.25, "prob": 0.4}]},
    {"frame": "frame_0012", "tags": [{"tag": "rooftop", "score": 0.26, "prob": 0.3},
                                     {"tag": "parking garage", "score": 0.25, "prob": 0.2}]},
]}


def _with_frame_features(store):
    name = f"{PREFIX}/vggt_slam.json"
    manifest = json.loads(store.container.store[name])
    manifest["stages"]["frame_features"]["files"] = [vggt_slam.FRAME_EMBEDDINGS, vggt_slam.FRAME_TAGS]
    store.container.store[name] = json.dumps(manifest).encode()
    store.container.store[f"{PREFIX}/{vggt_slam.FRAME_EMBEDDINGS}"] = b"npz"
    store.container.store[f"{PREFIX}/{vggt_slam.FRAME_TAGS}"] = json.dumps(FRAME_TAGS).encode()


def test_without_frame_features_the_search_is_unchanged(store):
    out = vggt_slam.search("5", 2, ["pedestrian overpass"], config=store.config)["pedestrian overpass"]
    assert "--frame_features" not in store.runs[0]
    assert out["frame_matches"] == [] and "tag_matches" not in out


def test_frame_features_add_whole_frame_and_tag_matches(store):
    _with_frame_features(store)
    out = vggt_slam.search("5", 2, ["triangular parking garage"], config=store.config)["triangular parking garage"]
    assert "--frame_features" in store.runs[0]
    assert out["frame_matches"][0] == {"frame": "frame_0012", "t": 8.8, "score": 0.271, "rank": 1}
    # the term is matched literally: its words contain the tag "parking garage" (frame 12 only)
    assert out["tag_matches"] == [{"frame": "frame_0012", "tag": "parking garage", "rank": 2, "score": 0.25,
                                   "prob": 0.2, "t": 8.8}]
    text = vggt_slam.format_search_answer("triangular parking garage", out)
    assert "frame tags show “parking garage” in keyframe 12 (≈8.8 s)" in text


def test_tag_matches_come_back_even_when_the_3d_search_cannot_run(store, monkeypatch):
    _with_frame_features(store)
    monkeypatch.setattr(vggt_slam, "unavailable_reason", lambda: "open3d is not installed")
    out = vggt_slam.search("5", 2, ["parking garages"], config=store.config)["parking garages"]
    assert out["state"] == "unavailable" and [m["frame"] for m in out["tag_matches"]] == ["frame_0012"]
    assert vggt_slam.format_search_answer("parking garages", out) == (
        "In this video's keyframes, the frame tags show “parking garage” in keyframe 12 (≈8.8 s).")


def test_named_keyframe_is_described_with_the_answer(store):
    _with_frame_features(store)
    out = vggt_slam.search("5", 2, ["triangular parking garage"], config=store.config,
                           keyframe=12)["triangular parking garage"]
    assert out["keyframe"]["t"] == 8.8 and out["keyframe"]["tags"][0] == "rooftop"
    text = vggt_slam.format_search_answer("triangular parking garage", out)
    assert text.startswith("Keyframe 12 is at about 8.8 s into the flight; its own tags are rooftop")
    assert "It is the best whole-frame match for “triangular parking garage”." in text


def test_keyframe_beyond_the_video_is_reported():
    info = {"number": 500, "frame": "frame_0500", "exists": False, "frames": 385}
    assert vggt_slam._keyframe_sentence("parking garage", info) == "This video has no keyframe 500 (it has 385)."


def test_tag_found_in_most_keyframes_is_not_offered_as_a_location():
    hits = [{"frame": f"frame_{i:04d}", "tag": "parking garage", "t": i * 0.8} for i in range(1, 349)]
    text = vggt_slam._tag_sentence(hits, 385)
    assert "in 348 of 385 keyframes, too many to single out where it is" in text
    assert "348 of 385" not in vggt_slam._tag_sentence(hits[:3], 385)
    res = {"state": "completed", "duration_s": 307.0, "tag_matches": hits, "tag_frames": 385,
           "matches": [{"frame": "frame_0020", "t": 15.2}]}
    assert "frame tags" not in vggt_slam.format_search_answer("parking garage", res)
    assert "keyframe 20 (≈15.2 s" in vggt_slam.format_search_answer("parking garage", res)


def test_scene_search_still_running_at_the_deadline_says_ask_again():
    import concurrent.futures

    fut = concurrent.futures.Future()  # never finishes
    out = FoundryAgents._collect_scene(fut, deadline=0.0)
    assert out["state"] == "running" and "ask again in about a minute" in out["text"]


def test_frame_features_make_earlier_results_rerun_once_to_add_frame_matches(store):
    manifest = _as_older_pipeline(store)  # railway track was stored before frame_features existed
    assert vggt_slam.search("5", 2, ["railway track"], config=store.config)["railway track"]["cached"] is True
    assert store.runs == []
    # a PUT then builds frame_features: the next search for the term runs once with them
    manifest["stages"]["frame_features"] = {"status": "completed", "fingerprint": "ff",
                                            "files": [vggt_slam.FRAME_EMBEDDINGS, vggt_slam.FRAME_TAGS]}
    store.container.store[f"{PREFIX}/vggt_slam.json"] = json.dumps(manifest).encode()
    store.container.store[f"{PREFIX}/{vggt_slam.FRAME_EMBEDDINGS}"] = b"npz"
    store.container.store[f"{PREFIX}/{vggt_slam.FRAME_TAGS}"] = json.dumps(FRAME_TAGS).encode()
    out = vggt_slam.search("5", 2, ["railway track"], config=store.config)["railway track"]
    assert out["cached"] is False and "--frame_features" in store.runs[0] and out["frame_matches"]
    assert vggt_slam.search("5", 2, ["railway track"], config=store.config)["railway track"]["cached"] is True


def test_search_needs_the_core_stages_completed(store):
    manifest = json.loads(store.container.store[f"{PREFIX}/vggt_slam.json"])
    manifest["stages"]["fuse"]["status"] = "running"
    assert vggt_slam.search_ready(manifest) == "the 3D reconstruction is not finished (stage fuse)"


def test_no_reconstruction_is_unavailable(store):
    del store.container.store[f"{PREFIX}/vggt_slam.json"]
    out = vggt_slam.search("5", 2, ["car"], config=store.config)["car"]
    assert out["state"] == "unavailable" and "no 3D reconstruction" in out["reason"]


def test_answer_is_given_in_flight_time():
    res = {"state": "completed", "duration_s": 46.133, "selected_points": 41,
           "matches": [{"frame": "frame_0031", "t": 24.0}, {"frame": "frame_0039", "t": 30.4},
                       {"frame": "frame_0035", "t": 27.2}]}
    text = vggt_slam.format_search_answer("pedestrian overpass", res)
    assert "keyframe 31 (≈24 s into the flight)" in text and "keyframe 39 (≈30.4 s)" in text
    assert "about 24 s from the start of the 46.133 s flight, roughly 52% of the way along" in text
    assert "metres need drone telemetry" in text
    assert "ask again" in vggt_slam.format_search_answer("x", {"state": "running"})
    assert vggt_slam.format_search_answer("x", {"state": "unavailable"}) is None


# ------------------------------------------------------------------ PUT with search terms
@pytest.mark.django_db
class TestPutWithQueries:
    URL = "/api/v1/videos/vggt-slam/"

    @pytest.fixture
    def client(self):
        from rest_framework.test import APIClient

        from apps.users.models import User

        c = APIClient()
        c.force_authenticate(User.objects.create_user(id=5, email="q@example.com", password="pw-123456"))
        return c

    @pytest.fixture
    def video(self):
        from apps.videos.models import VideoEntity

        e = VideoEntity()
        e.create_video(account_id="5", sas_url="https://sadronevideo.blob.core.windows.net/input/5/v.mp4")
        return e

    def test_answers_inline_without_starting_a_job(self, client, video, store, monkeypatch):
        monkeypatch.setattr(vggt_slam, "blob_prefix", lambda a, v: PREFIX)
        monkeypatch.setattr(vggt_slam.AzureEnvironmentConfig, "from_settings", classmethod(lambda cls: store.config))
        with override_settings(VGGT_ALLOWED="true"), mock.patch.object(vggt_slam, "start_job") as start:
            res = client.put(self.URL, {"account_id": "5", "video_id": video.pk,
                                        "queries": ["railway track", "pedestrian overpass"]}, format="json")
        assert res.status_code == 200, res.content
        body = res.json()
        assert set(body["queries"]) == {"railway track", "pedestrian overpass"}
        assert body["queries"]["railway track"]["matches"][0]["frame"] == "frame_0031"
        start.assert_not_called()

    def test_other_voxel_size_or_no_reconstruction_runs_the_job(self, client, video, store, monkeypatch):
        monkeypatch.setattr(vggt_slam, "blob_prefix", lambda a, v: PREFIX)
        monkeypatch.setattr(vggt_slam.AzureEnvironmentConfig, "from_settings", classmethod(lambda cls: store.config))
        with override_settings(VGGT_ALLOWED="true"), \
                mock.patch.object(vggt_slam, "start_job", return_value={"state": "queued"}) as start:
            res = client.put(self.URL, {"account_id": "5", "video_id": video.pk, "voxel_size": 0.004,
                                        "queries": ["car"]}, format="json")
            assert res.status_code == 202 and start.called
            del store.container.store[f"{PREFIX}/vggt_slam.json"]
            res = client.put(self.URL, {"account_id": "5", "video_id": video.pk, "queries": ["car"]}, format="json")
            assert res.status_code == 202 and start.call_count == 2


# ---------------------------------------------------------------------------- overview
def _with_occupancy(store):
    key = f"{PREFIX}/vggt_slam.json"
    manifest = json.loads(store.container.store[key])
    manifest["stages"]["occupancy"].update(
        files=["output/orthomosaic_approx.png"],
        summary={"points": 5513052, "free_cells": 165527, "occupied_cells": 12006, "unknown_cells": 172926})
    store.container.store[key] = json.dumps(manifest).encode()


def test_overview_is_built_from_storage_only(store):
    _with_occupancy(store)
    store.container.store[f"{PREFIX}/output/railway_track/result.json"] = json.dumps(
        {**RESULT, "query": "railway track"}).encode()
    store.container.store[f"{PREFIX}/output/pedestrian_overpass/result.json"] = json.dumps(
        {**RESULT, "query": "pedestrian overpass", "heatmaps": ["rank01_frame_0015.png"]}).encode()
    out = vggt_slam.overview("5", 2, config=store.config)
    text = out["text"]
    assert text.startswith("This 46 s drone flight was sampled into")
    assert "about 5.5 million points" in text and "about 93% of the mapped ground is open" in text
    assert "pedestrian overpass at about 11.2 s (24% of the way along)" in text
    assert "railway track at about 24 s (52% of the way along)" in text
    assert out["image_url"].endswith("output/orthomosaic_approx.png?sig=x")
    assert store.runs == []                                      # nothing was computed
    assert _no_internal_names(text)


def test_overview_shows_the_stitched_orthomosaic_when_the_flight_criss_crosses(store, monkeypatch):
    _with_occupancy(store)
    key = f"{PREFIX}/vggt_slam.json"
    manifest = json.loads(store.container.store[key])
    manifest["stages"]["occupancy"]["summary"]["trajectory"] = {"pixels_xy": [
        [0, 0], [100, 0], [100, 10], [0, 10], [0, 20], [100, 20],
        [50, 30], [50, -10], [60, -10], [60, 30], [70, 30], [70, -10]]}
    store.container.store[key] = json.dumps(manifest).encode()
    monkeypatch.setattr(vggt_slam, "_odm_url", lambda cfg, a, v: "https://sa/orthomosaic.jpg?sig=y")
    assert vggt_slam.overview("5", 2, config=store.config)["image_url"] == "https://sa/orthomosaic.jpg?sig=y"


def test_overview_needs_a_reconstruction(store):
    del store.container.store[f"{PREFIX}/vggt_slam.json"]
    assert vggt_slam.overview("5", 2, config=store.config) is None
