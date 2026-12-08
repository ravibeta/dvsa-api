"""VGGT 3D reconstruction + semantic-vggt-slam pipeline (``/api/v1/videos/vggt-slam/``).

The heavy work runs as subprocesses of dvsa-api's own interpreter (GPU memory is released after
every stage and a crash cannot take the API down). Pipeline scripts live in ``scripts/``; their
origins are recorded in :mod:`core.vggt_slam.lineage` and ``scripts/LINEAGE.md``. Optional
dependencies: ``pip install -r requirements/vggt.txt``.
"""

from __future__ import annotations

import importlib.util
from typing import Optional

# Imported by the subprocess stages (not by dvsa-api itself).
REQUIRED_MODULES = ("torch", "torchvision", "clip", "open3d", "sklearn", "cv2", "matplotlib",
                    "einops", "safetensors", "huggingface_hub", "PIL", "scipy")


def runtime_missing() -> Optional[str]:
    """Name of the first missing runtime module, or ``None`` when all are installed."""
    for name in REQUIRED_MODULES:
        try:
            if importlib.util.find_spec(name) is None:
                return name
        except (ImportError, ValueError):
            return name
    return None
