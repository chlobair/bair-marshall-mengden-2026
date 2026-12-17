"""
geometry.py - orientation, voxel size and atlas geometry, defined once.

Every stage that touches physical space imports from here: anatomical
orientation codes and the reorientation of volumes and point lists between
them, per-brain voxel sizes (from data/brains.csv via paths.py), and
anti-aliased resampling to the atlas grid.

Atlas: Allen Mouse Brain Common Coordinate Framework v3, 25 um (Wang et al. 2020),
loaded by atlas.py.
"""

from __future__ import annotations

import csv
import sys
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import atlas as _A  # noqa: E402
import paths as _P  # noqa: E402

# ---------------------------------------------------------------------------
# Sample orientation
# ---------------------------------------------------------------------------
# BrainGlobe codes: the structure at index 0 of each array axis, so "sar" means
# axis 0 starts dorsal, axis 1 anterior, axis 2 right. DV and AP are read from
# the image (cortex at low axis 0, olfactory bulbs at low axis 1). ML cannot be
# seen in a near-symmetric brain and assumes the volume is not mirrored; if it
# is, left and right swap. A brain may override the default in brains.csv.
SAMPLE_ORIENTATION = "sar"

# Which anatomical axes of SAMPLE_ORIENTATION are measured rather than
# inferred. Written into every run record.
SAMPLE_ORIENTATION_VERIFIED = ("ap", "si")
SAMPLE_ORIENTATION_INFERRED = ("lr",)

# Allen CCFv3, 25 um: shape (528, 320, 456) = (AP, DV, ML).
ATLAS_ORIENTATION = _A.ORIENTATION
ATLAS_RESOLUTION_UM = _A.RESOLUTION_UM
ATLAS_SHAPE = _A.SHAPE


# ---------------------------------------------------------------------------
# Orientation algebra
# ---------------------------------------------------------------------------
# Each letter names the anatomical end sitting at index 0. 'd'/'v' are accepted
# as aliases for 's'/'i'.
_ALIASES = {"d": "s", "v": "i"}
_PAIRS = {"a": "ap", "p": "ap", "s": "si", "i": "si", "l": "lr", "r": "lr"}
_OPPOSITE = {"a": "p", "p": "a", "s": "i", "i": "s", "l": "r", "r": "l"}


def normalise_code(code: str) -> str:
    code = code.lower().strip()
    code = "".join(_ALIASES.get(c, c) for c in code)
    if len(code) != 3:
        raise ValueError(f"orientation code must be 3 letters, got {code!r}")
    if any(c not in _PAIRS for c in code):
        raise ValueError(f"orientation code {code!r} has an unknown letter")
    if {_PAIRS[c] for c in code} != {"ap", "si", "lr"}:
        raise ValueError(
            f"orientation code {code!r} must span ap, si and lr exactly once"
        )
    return code


def reorient_transform(src: str, dst: str):
    """Return (permutation, flips) taking an array from orientation src to dst.

    Apply as:  arr.transpose(perm) then flip each axis where flips[i] is True.
    """
    src, dst = normalise_code(src), normalise_code(dst)
    perm, flips = [], []
    for want in dst:
        for i, have in enumerate(src):
            if have == want:
                perm.append(i)
                flips.append(False)
                break
            if have == _OPPOSITE[want]:
                perm.append(i)
                flips.append(True)
                break
    return tuple(perm), tuple(flips)


def reorient(arr: np.ndarray, src: str, dst: str) -> np.ndarray:
    """Reorder and flip an array from one anatomical orientation to another."""
    perm, flips = reorient_transform(src, dst)
    out = np.transpose(arr, perm)
    axes = tuple(i for i, f in enumerate(flips) if f)
    return np.flip(out, axes) if axes else out


def reorient_points(pts: np.ndarray, shape, src: str, dst: str) -> np.ndarray:
    """Reorient an (N, 3) array of voxel indices alongside reorient().

    shape is the shape of the array the points index INTO, before reorienting.
    """
    perm, flips = reorient_transform(src, dst)
    out = np.asarray(pts, dtype=np.float64)[:, list(perm)]
    new_shape = [shape[p] for p in perm]
    for i, f in enumerate(flips):
        if f:
            out[:, i] = (new_shape[i] - 1) - out[:, i]
    return out


# ---------------------------------------------------------------------------
# Per-brain acquisition parameters
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BrainGeometry:
    brain: str
    voxel_um: tuple  # (axis0/DV, axis1/AP, axis2/ML) of the input volumes
    orientation: str = SAMPLE_ORIENTATION

    @property
    def voxel_volume_um3(self) -> float:
        return float(np.prod(self.voxel_um))

    def um_to_voxels(self, um) -> tuple:
        """Convert a physical size in um to voxels along each axis."""
        vals = (um, um, um) if np.isscalar(um) else tuple(um)
        return tuple(float(v) / float(s) for v, s in zip(vals, self.voxel_um))

    def resample_factor_to(self, target_um) -> tuple:
        """Per-axis factor to reach target_um. Greater than 1 means downsampling."""
        tgt = (target_um,) * 3 if np.isscalar(target_um) else tuple(target_um)
        return tuple(float(t) / float(s) for t, s in zip(tgt, self.voxel_um))

    def as_record(self) -> dict:
        d = asdict(self)
        d["voxel_volume_um3"] = round(self.voxel_volume_um3, 4)
        d["orientation_verified"] = list(SAMPLE_ORIENTATION_VERIFIED)
        d["orientation_inferred"] = list(SAMPLE_ORIENTATION_INFERRED)
        d["orientation_note"] = (
            f"{self.orientation}; ap and si measured from image content, lr "
            "inferred assuming a right-handed image volume (UNVERIFIED - "
            "results are mirrored if that assumption is wrong; harmless when "
            "hemispheres are pooled)"
        )
        return d


# The per-brain table (data/brains.csv).
MANIFEST_PATH = _P.BRAINS


def load_brain(brain: str, manifest: Path | None = None) -> BrainGeometry:
    """Read one brain's geometry from brains.csv.

    Voxel columns are the voxel size of the input volumes along the acquisition
    axes (x, y, z), z being the plane-stepping axis. The array axis order is
    (z, y, x), which with the default orientation is (DV, AP, ML).
    """
    path = Path(manifest) if manifest else MANIFEST_PATH
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row.get("brain") != brain:
                continue
            orient = (row.get("orientation") or "").strip() or SAMPLE_ORIENTATION
            missing = [k for k in ("voxel_x_um", "voxel_y_um", "voxel_z_um") if not row.get(k)]
            if missing:
                raise ValueError(f"{brain}: {path.name} is missing {missing}.")
            return BrainGeometry(
                brain=brain,
                voxel_um=(
                    float(row["voxel_z_um"]),  # axis0 = plane step = DV
                    float(row["voxel_y_um"]),  # axis1 = AP
                    float(row["voxel_x_um"]),  # axis2 = ML
                ),
                orientation=normalise_code(orient),
            )
    raise KeyError(f"{brain} not found in {path}")


# ---------------------------------------------------------------------------
# Resampling
# ---------------------------------------------------------------------------
def resample_to_isotropic(
    vol: np.ndarray,
    src_voxel_um,
    target_um: float = ATLAS_RESOLUTION_UM,
) -> np.ndarray:
    """Resample a volume onto an isotropic grid with anti-aliasing.

    Reaching 25 um means reducing laterally by an order of magnitude or more, and
    the factor depends on the voxel size; without anti-aliasing, brains imaged
    at different voxel sizes would alias differently.
    """
    from skimage.transform import resize

    src = np.asarray(src_voxel_um, dtype=float)
    out_shape = tuple(
        max(1, int(round(n * s / float(target_um)))) for n, s in zip(vol.shape, src)
    )
    return resize(
        vol.astype(np.float32, copy=False),
        out_shape,
        order=1,
        mode="edge",
        anti_aliasing=True,  # sigma chosen per axis from the local factor
        preserve_range=True,
    ).astype(np.float32)
