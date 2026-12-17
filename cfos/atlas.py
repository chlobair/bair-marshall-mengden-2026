"""Allen Mouse Brain CCFv3 at 25 um (Wang et al. 2020), loaded through the BrainGlobe
Atlas API (Claudi et al. 2020), which downloads it on first use (about 70 MB).

Arrays are (AP, DV, ML), "asr" orientation, shape (528, 320, 456).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

NAME = "allen_mouse_25um"
RESOLUTION_UM = 25.0
ORIENTATION = "asr"
SHAPE = (528, 320, 456)


@lru_cache(maxsize=1)
def _bg():
    from brainglobe_atlasapi import BrainGlobeAtlas
    return BrainGlobeAtlas(NAME, check_latest=False)


def annotation() -> np.ndarray:
    return np.asarray(_bg().annotation)


def template() -> np.ndarray:
    bg = _bg()
    return np.asarray(bg.template if hasattr(bg, "template") else bg.reference)


@lru_cache(maxsize=1)
def structure_tree() -> dict[int, dict]:
    """id -> {acronym, name, parent_id, depth, color}."""
    out = {}
    for s in _bg().structures_list:
        path = s["structure_id_path"]
        out[int(s["id"])] = {"acronym": s["acronym"], "name": s["name"],
                             "parent_id": int(path[-2]) if len(path) > 1 else None,
                             "depth": len(path) - 1,
                             "color": "".join(f"{c:02X}" for c in s["rgb_triplet"])}
    return out
