"""Readers for whole-brain volumes. Every stage reads a brain through open_volume(), so the
file format matters only here.

Supported: a 3D TIFF (plane by plane through a memory map, so volumes larger than memory
work), or a stitched Zeiss CZI (read with aicspylibczi; tiles of a mosaic are assembled).
The array order is (z, y, x) with z the light-sheet stepping axis.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

import paths as P


class TiffVolume:
    def __init__(self, path: Path):
        import tifffile
        self.path = Path(path)
        try:
            self.vol = tifffile.memmap(str(path), mode="r")
        except ValueError:                    # compressed or tiled: read through zarr instead
            import zarr
            self.vol = zarr.open(tifffile.imread(str(path), aszarr=True), mode="r")
        if self.vol.ndim != 3:
            raise ValueError(f"{path}: expected a 3D volume, got shape {self.vol.shape}")
        self.shape = tuple(self.vol.shape)
        self.plane_shape = self.shape[1:]

    def plane(self, i: int) -> np.ndarray:
        return np.asarray(self.vol[i])

    def crop(self, z, y, x, dz, dy, dx) -> np.ndarray:
        return np.asarray(self.vol[z:z + dz, y:y + dy, x:x + dx]).astype(np.float32)

    def close(self):
        self.vol = None


class CziVolume:
    """A stitched CZI. Tiles are stored without overlap, so read_mosaic reassembles the
    fused image exactly; planes are read at full resolution."""

    def __init__(self, path: Path, channel: int = 0):
        from aicspylibczi import CziFile
        self.path = Path(path)
        self.czi = CziFile(str(path))
        self.c = int(channel)
        dims = self.czi.get_dims_shape()[0]
        nz = dims["Z"][1] - dims["Z"][0]
        self.mosaic = self.czi.is_mosaic()
        if self.mosaic:
            self._bb = self.czi.get_mosaic_bounding_box()
            self.shape = (nz, int(self._bb.h), int(self._bb.w))
            # whole planes from read_mosaic can differ from the bounding box by a pixel
            probe = np.squeeze(self.czi.read_mosaic(C=self.c, Z=0, scale_factor=1.0))
            self.plane_shape = tuple(int(s) for s in probe.shape)
        else:
            self.shape = (nz, dims["Y"][1], dims["X"][1])
            self.plane_shape = self.shape[1:]

    def plane(self, i: int) -> np.ndarray:
        if not self.mosaic:
            return np.squeeze(self.czi.read_image(C=self.c, Z=int(i))[0])
        a = np.squeeze(self.czi.read_mosaic(C=self.c, Z=int(i), scale_factor=1.0))
        if a.shape != self.plane_shape:
            raise ValueError(f"{self.path}: plane {i} is {a.shape}, plane 0 was {self.plane_shape}")
        return a

    def crop(self, z, y, x, dz, dy, dx) -> np.ndarray:
        if not self.mosaic:
            return np.stack([self.plane(k)[y:y + dy, x:x + dx] for k in range(z, z + dz)]).astype(np.float32)
        out = []
        for k in range(z, z + dz):
            a = self.czi.read_mosaic(C=self.c, Z=int(k), scale_factor=1.0,
                                     region=(int(self._bb.x + x), int(self._bb.y + y), int(dx), int(dy)))
            out.append(np.squeeze(a))
        return np.stack(out).astype(np.float32)

    def close(self):
        self.czi = None


def open_path(path: Path, channel: int | None = None):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix.lower() == ".czi":
        return CziVolume(path, channel or 0)
    return TiffVolume(path)


def open_volume(brain: str, role: str = "signal"):
    """The reader for one brain's channel ("reference" or "signal"), as listed in brains.csv."""
    return open_path(P.volume(brain, role), P.channel_index(brain, role))
