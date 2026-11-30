"""Tests for examples/knowledge_graph/index_to_graph.py (no Azure needed)."""

import importlib.util
import pathlib

import pytest

nx = pytest.importorskip("networkx")

_PATH = pathlib.Path(__file__).resolve().parents[1] / "examples" / "knowledge_graph" / "index_to_graph.py"
_spec = importlib.util.spec_from_file_location("index_to_graph", _PATH)
kg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(kg)


@pytest.fixture
def graph():
    return kg.build_graph(kg.demo_documents())


def test_normalize_derives_fields_build_document_leaves_empty():
    doc = kg.demo_documents()[4]  # video 21, frame 0, stored under id 2-1000
    f = kg.normalize(doc)
    assert (f["account_id"], f["video_id"], f["frame_number"]) == ("2", "21", 0)
    assert f["latlon"] == pytest.approx((47.67415, -122.12101))
    assert "sv=" not in f["path"]  # SAS token stripped
    assert f["objects"] == ["car", "tree"]


def test_unknown_geotags_are_skipped():
    assert kg._parse_latlon("('', '')") is None
    assert kg._parse_latlon("47.6, -122.1") == (47.6, -122.1)


def test_object_timeline_is_ordered_across_flights(graph):
    rows = kg.object_timeline(graph, "car")
    assert [(r["video"], r["frame_number"]) for r in rows] == [("17", 0), ("17", 30), ("21", 0)]
    assert rows[0]["count"] == 2


def test_revisits_link_second_flight_to_first(graph):
    revisited = kg.revisited_places(graph)
    assert revisited and revisited[0]["videos"] == ["17", "21"]
    assert graph.has_edge("frame:2-1000", "frame:2-0000", key="REVISITS")


def test_frames_near_with_time_window(graph):
    first_flight_end = kg._parse_time("2026-11-01T11:00:00+00:00")
    hits = kg.frames_near(graph, 47.67412, -122.12105, rings=0, end=first_flight_end)
    assert hits == ["frame:2-0000"]


def test_context_includes_neighbours_and_revisit(graph):
    text = kg.spatiotemporal_context(graph, ["2-0060"])
    assert "before: #30" in text and "after: #90" in text
    assert "another flight" in text


def test_fetch_scopes_like_the_search_agent():
    class FakeClient:
        def search(self, **kw):
            self.kw = kw
            return []

    client = FakeClient()
    kg.fetch_index_documents(client, account_id="2", video_id="17")
    assert "account_id eq '2'" in client.kw["filter"]
    assert "startswith(path, '2/images/17/')" in client.kw["filter"]
    assert "vector" not in client.kw["select"]


def test_exports(tmp_path, graph):
    paths = kg.export_graph(graph, str(tmp_path))
    assert nx.read_graphml(paths["graphml"]).number_of_nodes() == graph.number_of_nodes()
    assert "MERGE (n:Frame" in pathlib.Path(paths["cypher"]).read_text()
