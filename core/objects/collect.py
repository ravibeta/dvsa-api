"""Collects what the object store needs while the vehicle pipeline runs.

The pipeline keeps every sighting's boxes on its tracks, but not the pixels. An
:class:`ObjectCollector` passed to :func:`core.vehicles.pipeline.run_vehicle_pipeline` keeps:

- the clearest crop of each track (largest, most confident box away from the frame edge), for its
  colour and thumbnail;
- a few keyframes with their camera transform to the first frame, to place the first-frame
  (``ref``) coordinates on the orthomosaic later;
- the finished tracks and their per-frame states, handed over by the pipeline at the end.

It only reads what the pipeline already computed, so the MP4 and the JSON report do not change.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class Keyframe:
    t: float  # seconds from the first processed frame
    image: np.ndarray  # BGR, downscaled so the long edge is at most ``max_edge``
    scale: float  # image px per full-frame px
    H_cur_to_ref: np.ndarray  # full-frame px -> first-frame px


@dataclass
class ObjectCollector:
    crop_max_edge: int = 192
    crop_pad: float = 0.15
    edge_margin_px: int = 4
    keyframe_every_s: float = 10.0
    max_keyframes: int = 8
    keyframe_max_edge: int = 1280

    crops: Dict[int, Tuple[float, np.ndarray, Tuple[float, ...]]] = field(default_factory=dict)
    keyframes: List[Keyframe] = field(default_factory=list)
    frame_size: Optional[Tuple[int, int]] = None  # (w, h)
    tracks: list = field(default_factory=list)
    state_log: Dict[int, List[tuple]] = field(default_factory=dict)
    t_first: float = 0.0

    # -- called by the pipeline ------------------------------------------------------------------
    def on_processed(self, t_rel: float, frame: np.ndarray, H_cur_to_ref: np.ndarray, matched,
                     boxes: np.ndarray, scores: np.ndarray) -> None:
        h, w = frame.shape[:2]
        if self.frame_size is None:
            self.frame_size = (w, h)
        self._maybe_keyframe(t_rel, frame, H_cur_to_ref)
        for tr, j in matched:
            self._maybe_crop(tr.uid, frame, boxes[j], float(scores[j]))

    def on_finish(self, tracks, state_log, t_first: float) -> None:
        self.tracks = list(tracks)
        self.state_log = dict(state_log)
        self.t_first = float(t_first)

    # -- helpers ---------------------------------------------------------------------------------
    def _maybe_keyframe(self, t_rel: float, frame: np.ndarray, H: np.ndarray) -> None:
        if len(self.keyframes) >= self.max_keyframes:
            return
        if self.keyframes and t_rel - self.keyframes[-1].t < self.keyframe_every_s:
            return
        import cv2  # noqa: PLC0415

        h, w = frame.shape[:2]
        scale = min(1.0, self.keyframe_max_edge / float(max(w, h)))
        small = frame if scale >= 1.0 else cv2.resize(
            frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        self.keyframes.append(Keyframe(float(t_rel), small.copy(), scale, np.array(H, dtype=np.float64)))

    def _clarity(self, box, score: float, w: int, h: int) -> float:
        x1, y1, x2, y2 = (float(v) for v in box)
        m = self.edge_margin_px
        edge = 1.0 if (x1 > m and y1 > m and x2 < w - m and y2 < h - m) else 0.25
        return max(0.0, x2 - x1) * max(0.0, y2 - y1) * score * edge

    def _maybe_crop(self, uid: int, frame: np.ndarray, box, score: float) -> None:
        h, w = frame.shape[:2]
        clarity = self._clarity(box, score, w, h)
        best = self.crops.get(uid)
        if best is not None and best[0] >= clarity:
            return
        crop = crop_box(frame, box, self.crop_pad, self.crop_max_edge)
        if crop is not None:
            self.crops[uid] = (clarity, crop, tuple(float(v) for v in box))

    def crop_for(self, uid: int) -> Optional[np.ndarray]:
        best = self.crops.get(uid)
        return None if best is None else best[1]


def crop_box(frame: np.ndarray, box, pad: float = 0.15, max_edge: int = 192) -> Optional[np.ndarray]:
    """A padded copy of ``box`` (xyxy) from ``frame``, downscaled to ``max_edge``; None if empty."""
    import cv2  # noqa: PLC0415

    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box)
    px, py = (x2 - x1) * pad, (y2 - y1) * pad
    xa, ya = max(0, int(np.floor(x1 - px))), max(0, int(np.floor(y1 - py)))
    xb, yb = min(w, int(np.ceil(x2 + px))), min(h, int(np.ceil(y2 + py)))
    if xb - xa < 2 or yb - ya < 2:
        return None
    crop = frame[ya:yb, xa:xb]
    s = min(1.0, max_edge / float(max(crop.shape[:2])))
    if s < 1.0:
        crop = cv2.resize(crop, (max(1, round(crop.shape[1] * s)), max(1, round(crop.shape[0] * s))),
                          interpolation=cv2.INTER_AREA)
    return crop.copy()
