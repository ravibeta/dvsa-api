"""vggt_recall_probe: the read-only scoring helpers (numpy only, no torch or storage)."""

from unittest import mock

import numpy as np
import pytest
from django.core.management import call_command
from django.core.management.base import CommandError

from apps.videos.management.commands import vggt_recall_probe as probe


def _patch_map(peak_value, peak_at=(10, 18), size=3):
    """(21, 37, 2) patch features whose inverted similarity to text [1, 0] peaks in one blob."""
    rng = np.random.default_rng(0)
    s = rng.uniform(-0.5, -0.1, (21, 37))    # varied background scores, as in a real frame
    feats = np.stack([-s, np.sqrt(1 - s ** 2)], axis=-1).astype(np.float32)
    r, c = peak_at
    feats[r:r + size, c:c + size] = [-peak_value, np.sqrt(1 - peak_value ** 2)]  # -(f . t) = peak_value
    return feats


def test_patch_scores_reproduce_the_3d_searchs_2d_ranking_and_heatmap_gate():
    text = np.array([1.0, 0.0], np.float32)
    frames = {f"frame_{i:04d}": _patch_map(0.1 * i) for i in range(1, 6)}
    frames["frame_0006"] = _patch_map(0.9, size=1)  # best score but a single patch: no heatmap
    out = probe.patch_scores(frames, text)
    assert max(out, key=lambda f: out[f]["score"]) == "frame_0006"
    assert out["frame_0006"]["heatmap"] is False and out["frame_0005"]["heatmap"] is True
    assert out["frame_0001"]["heatmap"] is False  # below the top 20% of frames


def test_frame_scores_are_plain_dot_products():
    emb = np.array([[1, 0], [0.6, 0.8], [0, 1]], np.float16)
    s = probe.frame_scores(["a", "b", "c"], emb, np.array([0.0, 1.0]))
    assert [f for f, _ in probe.ranked(s, 2)] == ["c", "b"]


def test_fuse_is_the_mean_z_score_over_common_frames():
    a = {"x": 1.0, "y": 2.0, "z": 3.0}
    b = {"x": 30.0, "y": 20.0, "z": 10.0, "only_b": 99.0}
    fused = probe.fuse(a, b)
    assert set(fused) == {"x", "y", "z"} and abs(fused["y"]) < 1e-9 and abs(fused["x"] - fused["z"]) < 1e-9


def test_frame_time_follows_the_keyframe_interval():
    assert probe.frame_time("frame_0015", 0.8) == 11.2 and probe.frame_time("frame_0001", 0.8) == 0.0
    assert probe.frame_time("frame_0015", None) is None


def test_command_refuses_a_video_without_stored_features_and_never_writes(monkeypatch):
    from apps.videos import vggt_slam

    monkeypatch.setattr(vggt_slam.AzureEnvironmentConfig, "from_settings", classmethod(lambda cls: mock.Mock()))
    monkeypatch.setattr(vggt_slam, "load_manifest", lambda cfg, a, v: {"stages": {"keyframes": {"status": "completed"}}})
    upload = mock.Mock(side_effect=AssertionError("the probe must not write to storage"))
    monkeypatch.setattr(vggt_slam, "_upload_paths", upload)
    with pytest.raises(CommandError, match="clip_features is not completed"):
        call_command("vggt_recall_probe", "--account", "5", "--video", "2", "--query", "parking garage")
    upload.assert_not_called()
