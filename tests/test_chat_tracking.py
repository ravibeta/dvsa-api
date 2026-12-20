"""Tests for the vehicle tracking report summary used by the chat (core/azure/chat_tracking.py).

Fully offline: blob storage is faked.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest import mock

from django.test import override_settings

from core.azure import chat_tracking

CFG = SimpleNamespace(input_container="input")


def _report(n_tracks=3, seconds=40):
    tracks = [{"id": i + 1, "class": "car" if i % 2 == 0 else "truck", "first_t": float(i),
               "last_t": float(i + 5 * (i + 1)), "duration_s": float(5 * (i + 1)),
               "dominant_state": "MOVING" if i % 2 == 0 else "STATIONARY",
               "durations_s": {"moving": 2.0, "stationary": 3.0, "unknown": 0.0},
               "max_speed_bl_s": 1.2345, "trajectory_ref_px": [[0.0, 1.0, 2.0]] * 50}
              for i in range(n_tracks)]
    return {
        "video": {"processed_range_s": [0.0, float(seconds)]},
        "vehicles": {"unique_track_ids": n_tracks, "unique_track_ids_lasting_ge_1s": n_tracks,
                     "peak_simultaneous_tracked": 7, "peak_at_t": 12.5,
                     "median_simultaneous_tracked": 4.0,
                     "by_class": {"car": 2, "truck": 1, "bus": 0},
                     "tracks_by_dominant_state": {"moving": 2, "stationary": 1, "unknown": 0}},
        "timeline_per_second": [{"second": s, "visible": 4.0, "moving": 1.0, "stationary": 3.0,
                                 "unknown": 0.0} for s in range(seconds)],
        "tracks": tracks,
    }


def test_wanted_matches_vehicle_and_track_questions_only():
    for q in ("Which vehicles were tracked?", "how many cars are parked?", "is there traffic?",
              "show me the tracks", "did the truck move?"):
        assert chat_tracking.wanted(q), q
    for q in ("is there a pool?", "how far is the garage?", "", None):
        assert not chat_tracking.wanted(q), q


def test_summary_has_the_counts_peak_timeline_and_longest_tracks():
    text = chat_tracking.summarize(_report())
    assert text.startswith(chat_tracking.HEADING + " (0-40 s processed)")
    assert "Distinct track IDs: 3 (3 lasting at least 1 s)" in text
    assert "Most vehicles tracked at the same time: 7, at 12.5 s" in text
    assert "Tracks by type: car 2, truck 1." in text  # zero counts dropped
    assert "0 s: 4 visible (1 moving, 3 stationary)" in text and "39 s:" in text
    # Longest first; trajectories never copied in.
    assert text.index("track 3 (car)") < text.index("track 2 (truck)") < text.index("track 1 (car)")
    assert "top speed 1.23 body lengths/s" in text and "trajectory" not in text


def test_summary_is_capped_and_samples_the_timeline():
    text = chat_tracking.summarize(_report(n_tracks=200, seconds=600), max_chars=1500)
    assert len(text) <= 1500
    assert text.count(" visible (") <= 13
    assert "Longest 12 tracks of 200:" in text or len(text) > 1300


def test_summary_none_for_a_report_without_vehicles():
    assert chat_tracking.summarize({"tracks": []}) is None


def _storage(report=None, exists=True, size=100):
    blob = mock.MagicMock()
    blob.exists.return_value = exists
    blob.get_blob_properties.return_value = SimpleNamespace(size=size)
    blob.download_blob.return_value.readall.return_value = json.dumps(report or {}).encode()
    svc = mock.MagicMock()
    svc.get_blob_client.return_value = blob
    return svc


def test_tracking_context_reads_the_videos_report():
    svc = _storage(_report())
    with mock.patch("core.azure.blob.service_client", return_value=svc):
        text = chat_tracking.tracking_context("how many cars were tracked?", "5", "2", CFG)
    assert "Distinct track IDs: 3" in text
    svc.get_blob_client.assert_called_once_with(
        container="input", blob="5/images/2/vehicles/vehicles_tracking.json")


def test_tracking_context_none_without_report_question_or_setting():
    with mock.patch("core.azure.blob.service_client", return_value=_storage(exists=False)):
        assert chat_tracking.tracking_context("how many cars?", "5", "2", CFG) is None
    with mock.patch("core.azure.blob.service_client", return_value=_storage(_report(), size=10 ** 9)):
        assert chat_tracking.tracking_context("how many cars?", "5", "2", CFG) is None
    with mock.patch("core.azure.blob.service_client", side_effect=RuntimeError("down")):
        assert chat_tracking.tracking_context("how many cars?", "5", "2", CFG) is None
    with mock.patch("core.azure.blob.service_client") as svc:
        assert chat_tracking.tracking_context("is there a pool?", "5", "2", CFG) is None
        assert chat_tracking.tracking_context("how many cars?", "5", None, CFG) is None
        with override_settings(DVSA_CHAT_TRACKING="false"):
            assert chat_tracking.tracking_context("how many cars?", "5", "2", CFG) is None
    svc.assert_not_called()
