"""Chat's planner: one read of a video's catalog decides which sources a chat turn runs.

``docs/object_store_plan.md`` §3.1, step 4. The artifact ledger already lists everything a video
has, so chat reads it once instead of probing each store in turn:

1. the map answer, when the question names the map and the video has one;
2. the track filters (exact counts from the object store), when the video has tracks; a plain
   count is answered from them alone, with no language model;
3. frame search: the Azure team when search is up, else the local index (pgvector), built from
   the 3D keyframes when there is a reconstruction and from the extracted frames when there
   isn't, so a video without 3D can still be searched;
4. the 3D scene, when there is a reconstruction and 3D is enabled;
5. the local language model, to check the evidence and write the answer.

A video the catalog knows nothing about (no rows: recorded before the ledger and not backfilled)
gets :meth:`Plan.unknown`, and chat probes the stores as it did before.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional, Set

logger = logging.getLogger("apps.azure")


@dataclass
class Plan:
    known: bool = False
    kinds: Set[str] = field(default_factory=set)  # kinds present (ready or stale)
    index: Optional[str] = None  # what the local index holds now: "local" / "frames"
    index_stale: bool = False

    @classmethod
    def unknown(cls) -> "Plan":
        return cls()

    def may_have(self, what: str) -> bool:
        """Whether a source can be there: ``map``, ``tracks``, ``reconstruction`` or ``frames``.
        Always True for an unknown video, so chat tries it as before."""
        if not self.known:
            return True
        if what == "map":
            return bool({"orthomosaic", "reconstruction"} & self.kinds)
        if what == "frames":
            return bool({"keyframes", "reconstruction"} & self.kinds)
        return what in self.kinds

    @property
    def best_index(self) -> Optional[str]:
        """What the local index should be built from: 3D keyframes, else extracted frames."""
        if not self.known:
            return None
        if "reconstruction" in self.kinds:
            return "local"
        return "frames" if "keyframes" in self.kinds else None

    def wants_rebuild(self) -> bool:
        """The local index exists but is stale, or a better source has appeared since."""
        return bool(self.known and self.index and self.best_index
                    and (self.index_stale or self.index != self.best_index))


def plan(account_id, video_id) -> Plan:
    """The plan for one video from its catalog rows. Never raises."""
    if not video_id or not str(video_id).isdigit():
        return Plan.unknown()
    try:
        from apps.videos import ledger, object_store  # noqa: PLC0415
        from apps.videos.models import VideoArtifact  # noqa: PLC0415

        rows = [r for r in ledger.artifacts(account_id, int(video_id)) if r.state != VideoArtifact.State.FAILED
                or r.kind == "frame_docs"]  # a failed snapshot still leaves the index's rows usable
        if not rows:
            return Plan.unknown()
        kinds = {r.kind for r in rows}
        if not object_store.enabled():
            kinds.discard("tracks")
        local = [r for r in rows if r.kind == "frame_docs" and r.store == "pgvector"]
        row = max(local, key=lambda r: (r.built_at is not None, r.built_at or r.created_at)) if local else None
        return Plan(known=True, kinds=kinds, index=row.variant if row else None,
                    index_stale=bool(row and row.state == VideoArtifact.State.STALE))
    except Exception as exc:  # noqa: BLE001 - without the catalog chat probes as before
        logger.info("chat planner: catalog unreadable: %s", type(exc).__name__)
        return Plan.unknown()
