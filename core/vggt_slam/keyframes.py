"""Keyframe sampling for the VGGT pipeline (OpenCV; no ffmpeg).

Reproduces the tested ``ffmpeg -vf fps=1.25`` step: one frame every ``1 / fps`` seconds, written
as ``frame_0001.jpg``, ``frame_0002.jpg``, ... (the names semantic-vggt-slam expects). When the
video is long enough to exceed ``max_frames`` the interval is stretched so the whole video is
still covered by at most ``max_frames`` frames (VGGT one-pass memory grows with frame count).

Kept separate from :mod:`apps.videos.frame_extract` on purpose: that module serves
``/extract-frames/`` and its blob layout, which this pipeline must not touch.
"""

from __future__ import annotations

import os
from typing import Dict


def sampling_interval(duration_s: float, fps: float, max_frames: int) -> float:
    if fps <= 0 or max_frames <= 0:
        raise ValueError("fps and max_frames must be positive")
    interval = 1.0 / fps
    if duration_s > 0 and duration_s / interval > max_frames:
        interval = duration_s / max_frames
    return interval


def extract_keyframes(video_path: str, out_dir: str, *, fps: float = 1.25, max_frames: int = 60,
                      jpeg_quality: int = 95) -> Dict[str, float]:
    """Write keyframes into ``out_dir`` and return a summary. Raises ``ValueError`` on bad input."""
    import cv2  # noqa: PLC0415

    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"cannot open video {video_path}")
    try:
        video_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 30.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = frame_count / video_fps if frame_count > 0 else 0.0
        interval = sampling_interval(duration, fps, max_frames)

        written, index, next_t = 0, 0, 0.0
        while written < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            t = index / video_fps
            index += 1
            if t + 1e-6 < next_t:
                continue
            written += 1
            path = os.path.join(out_dir, f"frame_{written:04d}.jpg")
            if not cv2.imwrite(path, frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]):
                raise ValueError(f"cannot write {path}")
            next_t += interval
    finally:
        cap.release()
    if not written:
        raise ValueError("no frames could be decoded from the video")
    return {"frames": written, "interval_s": round(interval, 4), "duration_s": round(duration, 3),
            "video_fps": round(video_fps, 3)}
