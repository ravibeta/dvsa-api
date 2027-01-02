"""Answers from the orthomosaic (core/local_rag/map_answer.py). Offline: the models are patched."""

from __future__ import annotations

import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from core.local_rag import map_answer as ma

# The live question (LastRun23), asked of video 5/2, which has a stitched orthomosaic.
LIVE = ("Using the orthomosaic image for this question, find the distance in feet between the building with "
        "red roof and the building with blue roof given that the mean size of cars that appears between them "
        "is 16 feet and occupy a fraction of the pixels between the buildings")


def test_wanted_only_when_the_map_is_named():
    assert ma.wanted(LIVE) and ma.wanted("Use the ortho-mosaic to find the depot")
    assert ma.wanted("On the top-down map, where is the footbridge?")
    assert not ma.wanted("How far apart are the buildings with red roof and blue roof?")


def test_targets_from_the_model_then_from_the_wording():
    until = time.monotonic() + 60
    with patch.object(ma, "_chat", return_value='["building with red roof", "building with blue roof"]'):
        assert ma.targets(LIVE, until) == ["building with red roof", "building with blue roof"]
    with patch.object(ma, "_chat", return_value="I think it's the two buildings"):
        assert ma.targets(LIVE, until) == ["building with red roof", "building with blue roof"]
    with patch.object(ma, "_chat") as chat:
        assert ma.targets("Use the orthomosaic: where is the depot?", until) == []
    chat.assert_not_called()  # not a distance question: no model call


def test_measure_in_pixels_car_lengths_and_feet():
    a, b = (0, 0, 100, 100), (300, 400, 400, 500)  # centres 500 px apart
    near = [(100 + i * 10, 200, 100 + i * 10 + 25, 210) for i in range(3)]  # 25 px cars between them
    far = [(900, 900, 950, 910)] * 5  # 50 px cars elsewhere: ignored while 3 are between
    m = ma.measure(LIVE, a, b, near + far)
    assert m["pixels"] == pytest.approx(500) and m["car_px"] == 25 and m["cars_near"] is True
    assert m["car_lengths"] == pytest.approx(20) and m["unit"] == "ft" and m["distance"] == pytest.approx(320)
    m = ma.measure("how far apart, in car lengths?", a, b, far)
    assert m["car_px"] == 50 and m["cars_near"] is False and "distance" not in m
    assert ma.measure(LIVE, a, b, []) == {"pixels": pytest.approx(500)}


def test_describe_says_what_was_measured_and_how():
    places = ["building with red roof", "building with blue roof"]
    text = ma.describe(places, {"pixels": 500, "car_px": 25, "cars": 3, "cars_near": True, "car_lengths": 20,
                                "unit": "ft", "car_size": 16, "distance": 320})
    assert text.startswith("Measured on the orthomosaic, the building with red roof and the building with blue "
                           "roof are about 320 ft apart (500 map pixels between their centres, 20.0 car lengths).")
    assert "3 cars found between the two places, 25 pixels long (median), taken as 16 ft each" in text
    assert "Give a car's length" in ma.describe(places, {"pixels": 500, "car_px": 25, "cars": 3,
                                                         "cars_near": False, "car_lengths": 20})
    assert "can't be given in feet" in ma.describe(places, {"pixels": 500}, "vggt")
    assert ma.describe(places, {"pixels": 500}, "vggt").startswith("Measured on the top-down view of the 3D")


def _ground(prompt, images, timeout, num_predict):
    """The model: the two places for the targets prompt, then one box per place (on the 1288 px map)."""
    if images is None:
        return '["building with red roof", "building with blue roof"]'
    if "red roof" in prompt:
        return '[{"bbox_2d": [100, 100, 160, 160], "label": "red"}]'
    return '[{"bbox_2d": [400, 500, 460, 560], "label": "blue"}]'


def test_answer_measures_on_the_map_and_draws_it():
    img = np.full((2000, 2576, 3), 90, dtype=np.uint8)  # half scale on the 1288 px grounding image
    cars = [(500 + i * 60, 500, 500 + i * 60 + 40, 520) for i in range(4)]  # 40 px cars between the places
    with patch("apps.videos.object_store.load_map_image", return_value=(img, "odm")), \
            patch("core.azure.config.AzureEnvironmentConfig.from_settings", return_value=SimpleNamespace()), \
            patch.object(ma, "_chat", side_effect=_ground), \
            patch.object(ma, "cars", return_value=cars), \
            patch("core.azure.blob.put_blob_and_sas", return_value="https://sa/5/2/map_answer.jpg?s") as put:
        out = ma.answer(LIVE, "5", "2", time.monotonic() + 70)
    # Boxes at full size: (200, 200)-(320, 320) and (800, 1000)-(920, 1120); centres 1000 px apart.
    assert out["measure"]["pixels"] == pytest.approx(1000, rel=0.01)
    assert out["measure"]["car_px"] == 40 and out["measure"]["distance"] == pytest.approx(400, rel=0.01)
    assert "about 398 ft apart" in out["text"] and out["imageUrl"].startswith("https://sa/")
    assert put.call_args.args[1] == "5/images/2/objects/map_answer.jpg"
    assert put.call_args.args[2][:2] == b"\xff\xd8"


def test_answer_says_when_a_place_is_not_found():
    img = np.full((1000, 1288, 3), 90, dtype=np.uint8)

    def chat(prompt, images, timeout, num_predict):
        return _ground(prompt, images, timeout, num_predict) if images is None or "red" in prompt else "[]"

    with patch("apps.videos.object_store.load_map_image", return_value=(img, "odm")), \
            patch("core.azure.config.AzureEnvironmentConfig.from_settings", return_value=SimpleNamespace()), \
            patch.object(ma, "_chat", side_effect=chat), patch.object(ma, "cars", return_value=[]):
        out = ma.answer(LIVE, "5", "2", time.monotonic() + 70)
    assert out["text"].startswith("I couldn't find the building with blue roof on the orthomosaic")
    assert out["imageUrl"] is None


def test_no_map_or_not_asked_leaves_chat_alone():
    with patch("apps.videos.object_store.load_map_image", return_value=(None, None)), \
            patch("core.azure.config.AzureEnvironmentConfig.from_settings", return_value=SimpleNamespace()):
        assert ma.answer(LIVE, "5", "2", time.monotonic() + 70) is None
    assert ma.answer("how far apart are the red and blue roofs?", "5", "2", time.monotonic() + 70) is None


def test_other_map_questions_are_answered_looking_at_it():
    img = np.full((1000, 1288, 3), 90, dtype=np.uint8)
    with patch("apps.videos.object_store.load_map_image", return_value=(img, "vggt")), \
            patch("core.azure.config.AzureEnvironmentConfig.from_settings", return_value=SimpleNamespace()), \
            patch.object(ma, "_chat", return_value="The railway runs diagonally across the map.") as chat:
        out = ma.answer("Use the orthomosaic: which way does the railway run?", "5", "2", time.monotonic() + 70)
    assert out["text"] == ("Looking at the top-down view of the 3D reconstruction: "
                           "The railway runs diagonally across the map.")
    assert chat.call_args.args[1] and chat.call_args.args[1][0][:2] == b"\xff\xd8"


def test_chat_uses_the_map_answer_and_skips_the_rewrite():
    from core.azure import agents

    with patch("core.local_rag.map_answer.answer", return_value={"text": "About 400 ft.", "imageUrl": "u"}):
        assert agents._map_answer(LIVE, "5", "2", time.monotonic() + 70)["text"] == "About 400 ft."
    assert agents._map_answer(LIVE, "5", None, time.monotonic() + 70) is None


class _FakeDetector:
    """A car at each (x, y) of the map given, 40x20 px, found by whichever tile holds it whole."""

    def __init__(self, img, centres):
        self.calls, self.img, self.centres = [], img, centres

    def detect(self, tile):
        self.calls.append(tile.shape)
        # Recover the tile's offset from its marker pixels (each map pixel holds its own x, y).
        y0, x0 = int(tile[0, 0, 1]) * 256 + int(tile[0, 0, 2]), int(tile[0, 0, 0]) * 16
        boxes = [(x - x0 - 20, y - y0 - 10, x - x0 + 20, y - y0 + 10) for x, y in self.centres
                 if x0 + 20 <= x <= x0 + tile.shape[1] - 20 and y0 + 10 <= y <= y0 + tile.shape[0] - 10]
        return np.array(boxes, dtype=float).reshape(-1, 4), np.full(len(boxes), 0.9), ["car"] * len(boxes)


def test_cars_are_found_tile_by_tile_in_the_region_only():
    h, w = 2000, 3200
    img = np.zeros((h, w, 3), dtype=np.uint8)
    xs, ys = np.arange(w) // 16, np.arange(h)
    img[:, :, 0] = xs[None, :]
    img[:, :, 1] = (ys // 256)[:, None]
    img[:, :, 2] = (ys % 256)[:, None]
    centres = [(400, 400), (1275, 600), (2800, 1800)]  # one straddles a tile seam; one is outside
    fake = _FakeDetector(img, centres)
    with patch.object(ma, "_get_detector", return_value=fake):
        found = ma.cars(img, (0, 0, 2000, 1200))
    assert sorted((round((b[0] + b[2]) / 2), round((b[1] + b[3]) / 2)) for b in found) == [(400, 400), (1275, 600)]
    assert all(max(s[:2]) <= ma.TILE for s in fake.calls)  # never the whole map at once
    with patch.object(ma, "_get_detector", side_effect=RuntimeError("CUDA out of memory")):
        assert ma.cars(img) == []
