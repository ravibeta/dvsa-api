"""Where every pipeline script comes from, and whether its upstream origin has moved on.

``LINEAGE.md`` (next to the scripts) is the human-readable version of this table. Upstream
repositories are downloaded at run time (:mod:`core.vggt_slam.upstream`); a script listed in
``UPSTREAM_SCRIPTS`` runs straight from that download, so it always follows upstream. A script in
``VENDORED`` is a fixed copy: :func:`drift` compares the recorded hash of its origin with the
file in the fresh download, so the job manifest shows when a copy needs re-syncing.
"""

from __future__ import annotations

import hashlib
import os
from typing import Dict, List

SCRIPTS_VERSION = "dvsa-6"

SEMANTIC_COMMIT = "d2367570d99bd2990da5215bb83e8cb1c312aff7"
# The `slam` engine patches these at run time (reconstruct_slam.py), so they are pinned to the
# commits it was tested with instead of following `main`.
VGGT_SLAM_COMMIT = "35327ac28b7d193df9ccc39ba6346052bb6f1207"
SALAD_COMMIT = "33ca9c0ca1e10cbb21efc0d6a5fcb6d45688e42d"

REPOS: Dict[str, Dict[str, str]] = {
    "vggt": {
        "url": "https://github.com/facebookresearch/vggt.git",
        "ref_setting": "DVSA_VGGT_REF",
        "license": "VGGT License (commercial use permitted except military; see LICENSE.txt)",
    },
    "semantic-vggt-slam": {
        "url": "https://github.com/Nitai7846/semantic-vggt-slam.git",
        "ref_setting": "DVSA_SEMANTIC_VGGT_SLAM_REF",
        "license": "Apache-2.0",
    },
    # Downloaded only when DVSA_VGGT_ENGINE=slam.
    "vggt-slam": {
        "url": "https://github.com/MIT-SPARK/VGGT-SLAM.git",
        "ref_setting": "DVSA_VGGT_SLAM_REF",
        "default_ref": VGGT_SLAM_COMMIT,
        "engines": "slam",
        "license": "BSD-2-Clause",
    },
    "salad": {
        "url": "https://github.com/Dominic101/salad.git",
        "ref_setting": "DVSA_SALAD_REF",
        "default_ref": SALAD_COMMIT,
        "engines": "slam",
        "license": "GPL-3.0",
    },
}


def repos_for(engine: str) -> Dict[str, Dict[str, str]]:
    """The repositories a job with this engine downloads."""
    return {n: r for n, r in REPOS.items() if "engines" not in r or engine in r["engines"].split(",")}

# Scripts executed directly from the downloaded upstream checkout.
UPSTREAM_SCRIPTS: Dict[str, Dict[str, str]] = {
    "lift_and_fuse.py": {"repo": "semantic-vggt-slam", "path": "scripts/lift_and_fuse.py"},
}

# Vendored copies in core/vggt_slam/scripts/ -> the upstream files they were derived from.
VENDORED: Dict[str, List[Dict[str, str]]] = {
    "extract_dense_clip.py": [{
        "repo": "semantic-vggt-slam", "path": "scripts/extract_dense_clip.py", "commit": SEMANTIC_COMMIT,
        "sha256": "617f56a625786925b4f1ae92dfe5981cc3eabb6ab2f4a35cff1bd0436e17e431"}],
    "query_and_visualize.py": [{
        "repo": "semantic-vggt-slam", "path": "scripts/query_and_visualize.py", "commit": SEMANTIC_COMMIT,
        "sha256": "1347f176c3f071470f211b72326dce3ed3ed8a5d2001b32bdea319be722eed4b"}],
    "navigation_pipeline.py": [
        {"repo": "semantic-vggt-slam", "path": "scripts/navigation/step_1_floor.py", "commit": SEMANTIC_COMMIT,
         "sha256": "0ca65b8d50acf39cf521ce9497e0f47fba48f413d089f83554df131f3ada553c"},
        {"repo": "semantic-vggt-slam", "path": "scripts/navigation/step_2_create_grid.py", "commit": SEMANTIC_COMMIT,
         "sha256": "ed2042b183eb2f4299376d36148a842870f1e644ff98387452d31f7d763612b2"},
    ],
    # Derived from the owner's tested scripts (no public upstream to track):
    # reconstruct_onepass.py      <- export_vggt_to_semantic_slam.py
    # reconstruct_slam.py         <- MIT-SPARK/VGGT-SLAM main.py driver loop (its package runs from
    #                                the pinned download; changes are applied at run time)
    # occupancy_from_pointclouds.py <- video_to_occupancy.py
    # navigation_pipeline.py      <- export_2d_maps.py (also)
}

SCRIPTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts")


def script_path(name: str) -> str:
    return os.path.join(SCRIPTS_DIR, name)


def file_sha256(path: str) -> str:
    """SHA-256 of a text file with line endings normalised to LF."""
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read().replace(b"\r\n", b"\n")).hexdigest()


def drift(checkouts: Dict[str, str]) -> List[Dict[str, str]]:
    """Vendored origins whose upstream file changed (or vanished) in the given checkouts.

    ``checkouts`` maps a repo name to its local checkout path; repos not present are skipped.
    """
    out = []
    for vendored, origins in VENDORED.items():
        for origin in origins:
            root = checkouts.get(origin["repo"])
            if not root:
                continue
            path = os.path.join(root, *origin["path"].split("/"))
            if not os.path.isfile(path):
                out.append({"script": vendored, "origin": origin["path"], "status": "missing"})
            elif file_sha256(path) != origin["sha256"]:
                out.append({"script": vendored, "origin": origin["path"], "status": "changed"})
    return out
