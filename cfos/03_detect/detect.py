"""
detect.py - whole-brain c-Fos nucleus detection, threshold-agnostic.

Follows ClearMap's cell-detection steps (Renier et al. 2016 Cell; Kirst et al.
2020 Cell): background removal, filtering, local maxima, watershed size;
implemented with scipy/scikit-image so that every parameter is in microns. The
overall pipeline is adapted from Zimmerman et al. 2025 (Nature 642, 700-709;
github.com/cazimmerman/cta).

The detection threshold is NOT applied here. Every candidate above a permissive
floor (FLOOR_K) is written with its `snr` (difference-of-Gaussians response in
units of its block's noise); cells_to_atlas.py keeps rows with snr >= k. A
candidate below the floor cannot be recovered without re-running detection.

The volume is processed in overlapping blocks in parallel. Parameters are in
microns so they hold at any voxel size; the axial extent of a nucleus is read
per brain from cell_metrics.py's output.

Input:  the signal volume (data/brains.csv; volumes.py), qc/detect/cell_metrics.json.
Output: <brain>_cells.npy, float32 (N, 8): z, y, x (native voxel indices),
        snr, dog, raw_peak, area_um2, block_noise; and <brain>_detect_run.json.

On a network mount, copy the volume to local disk and pass --source: block reads
are strided, and much slower than a sequential copy.

Usage:
    python detect.py idisco_brain1 --blocks 4          # smoke test, 4 blocks
    python detect.py idisco_brain1 --processes 16
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "02_register"))
import geometry as G  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths as P  # noqa: E402
import volumes as V  # noqa: E402

FLOOR_K = 3.0          # permissive; the threshold is applied later, on snr
CELL_DIAMETER_UM = 9.0
CELL_AXIAL_UM_DEFAULT = 30.0
BACKGROUND_DISK_UM = 30.0
# Below this the block is uniform (padding outside the stitched volume) and its MAD
# carries no information. See detect_block().
DEGENERATE_MAD = 1e-4
MIN_AREA_UM2 = 20.0
MAX_AREA_UM2 = 400.0

# Block geometry, in microns so it does not depend on the voxel size.
BLOCK_UM = (400.0, 1400.0, 1400.0)
# Overlap must exceed the filter support (3*sigma2) plus the tophat radius, or
# a cell straddling a boundary is filtered differently on each side.
OVERLAP_UM = (80.0, 80.0, 80.0)


def log(m=""):
    print(m, flush=True)


def axial_extent_for(brain, default=CELL_AXIAL_UM_DEFAULT):
    """Axial extent measured for this brain, else for a brain with the same voxel size."""
    p = P.QC / "detect" / "cell_metrics.json"
    if not p.exists():
        return default, "default (cell_metrics.json not found)"
    try:
        d = json.loads(p.read_text(encoding="utf-8"))["results"]
        if brain in d:
            return float(d[brain]["summary"]["z_extent_um"]), "measured for this brain"
        geo = G.load_brain(brain)
        for k, v in d.items():
            if np.allclose(v["voxel_um"], geo.voxel_um, rtol=1e-3):
                return float(v["summary"]["z_extent_um"]), f"measured on {k} (same voxel size)"
    except Exception:
        pass
    return default, "default (no matching measurement)"


# ---------------------------------------------------------------------------
_READER = {}


def _reader_for(brain, source=None):
    """One reader per worker process; memmaps do not survive forking cleanly."""
    key = (brain, source, os.getpid())
    if key not in _READER:
        _READER[key] = (V.open_path(source, P.channel_index(brain, "signal")) if source
                        else V.open_volume(brain, "signal"))
    return _READER[key]


def detect_block(job):
    """Detect in one block. Returns detections whose centre is in the CORE."""
    from scipy import ndimage as ndi
    from skimage.feature import peak_local_max
    from skimage.morphology import disk, white_tophat
    from skimage.segmentation import watershed

    (brain, origin, size, core_lo, core_hi, voxel_um, axial_um, source) = job
    reader = _reader_for(brain, source)
    s = reader.crop(*origin, *size).astype(np.float32)
    if s.size == 0:
        return np.empty((0, 8), dtype=np.float32)
    vz, vy, vx = voxel_um
    # white_tophat below overwrites s in place; the raw peak is still needed
    raw = s.copy()

    # 1. background removal, 2D per plane. White top-hat rather than a Gaussian
    #    high-pass: the two give different detections, most in sparse regions.
    r = max(1, int(round(BACKGROUND_DISK_UM / (2.0 * vy))))
    se = disk(r)
    for k in range(s.shape[0]):
        s[k] = white_tophat(s[k], footprint=se)

    # 2. anisotropic DoG matched to the observed (PSF-broadened) nucleus
    s_lat = CELL_DIAMETER_UM / (2.0 * np.sqrt(3.0))
    s_ax = axial_um / (2.0 * np.sqrt(3.0))
    sig1 = np.array([s_ax / vz, s_lat / vy, s_lat / vx])
    dog = ndi.gaussian_filter(s, sig1) - ndi.gaussian_filter(s, sig1 * 1.6)

    med = float(np.median(dog))
    mad_raw = float(np.median(np.abs(dog - med))) * 1.4826
    # A degenerate block (MAD ~ 0) returns nothing; clamping the MAD instead
    # would give near-infinite snr that passes every threshold.
    if mad_raw < DEGENERATE_MAD:
        return np.empty((0, 8), dtype=np.float32)
    mad = mad_raw
    floor = med + FLOOR_K * mad

    min_dist = max(1, int(round(CELL_DIAMETER_UM / (2.0 * vy))))
    coords = peak_local_max(dog, threshold_abs=floor, min_distance=min_dist,
                            exclude_border=False)
    if len(coords) == 0:
        return np.empty((0, 8), dtype=np.float32)

    # 3. watershed split, then lateral area in each maximum's own plane
    markers = np.zeros(dog.shape, dtype=np.int32)
    markers[coords[:, 0], coords[:, 1], coords[:, 2]] = np.arange(1, len(coords) + 1)
    ws = watershed(-dog, markers, mask=dog > floor)
    px_um2 = vy * vx

    out = []
    for i, c in enumerate(coords, start=1):
        # keep only cells centred in the CORE, so overlapping blocks do not
        # double-count and every cell is claimed by exactly one block
        if not all(core_lo[a] <= c[a] < core_hi[a] for a in range(3)):
            continue
        area = float((ws[c[0]] == i).sum()) * px_um2
        if not (MIN_AREA_UM2 <= area <= MAX_AREA_UM2):
            continue
        d = float(dog[c[0], c[1], c[2]])
        out.append((
            origin[0] + c[0], origin[1] + c[1], origin[2] + c[2],    # native voxel index
            (d - med) / mad,                                         # snr: the threshold axis
            d,
            float(raw[c[0], c[1], c[2]]),                            # raw peak intensity
            area,
            mad,
        ))
    return np.array(out, dtype=np.float32) if out else np.empty((0, 8), dtype=np.float32)


def plan_blocks(brain, shape, voxel_um, axial_um, limit=None, source=None):
    vz, vy, vx = voxel_um
    blk = [max(8, int(round(BLOCK_UM[i] / voxel_um[i]))) for i in range(3)]
    ov = [max(4, int(round(OVERLAP_UM[i] / voxel_um[i]))) for i in range(3)]
    jobs = []
    for z0 in range(0, shape[0], blk[0]):
        for y0 in range(0, shape[1], blk[1]):
            for x0 in range(0, shape[2], blk[2]):
                lo = [z0, y0, x0]
                # expand by the overlap, clipped to the volume
                o = [max(0, lo[i] - ov[i]) for i in range(3)]
                hi = [min(shape[i], lo[i] + blk[i] + ov[i]) for i in range(3)]
                size = [hi[i] - o[i] for i in range(3)]
                if min(size) <= 0:
                    continue
                core_lo = [lo[i] - o[i] for i in range(3)]
                core_hi = [min(lo[i] + blk[i], shape[i]) - o[i] for i in range(3)]
                jobs.append((brain, tuple(o), tuple(size),
                             tuple(core_lo), tuple(core_hi), tuple(voxel_um), axial_um,
                             str(source) if source else None))
    if limit:
        step = max(1, len(jobs) // limit)
        jobs = jobs[::step][:limit]
    return jobs, blk, ov


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("brain")
    ap.add_argument("--processes", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    ap.add_argument("--blocks", type=int, default=None,
                    help="smoke test: process only this many blocks, spread over the brain")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--source", default=None,
                    help="read the signal volume from here instead of its usual location "
                         "(a local copy, when the data lives on a network mount)")
    args = ap.parse_args()


    geo = G.load_brain(args.brain)
    reader = V.open_volume(args.brain, "signal")
    axial_um, axial_src = axial_extent_for(args.brain)

    outdir = Path(args.outdir) if args.outdir else P.detect_dir(args.brain)
    outdir.mkdir(parents=True, exist_ok=True)

    log("=" * 76)
    log(f"detect   {args.brain}")
    log("=" * 76)
    log(f"  volume       {reader.shape}  voxel {tuple(round(v, 4) for v in geo.voxel_um)} um")
    log(f"  cell size    {CELL_DIAMETER_UM} um lateral, {axial_um:.1f} um axial [{axial_src}]")
    log(f"  floor        k={FLOOR_K} - candidates below this are NOT recoverable later")
    log(f"  processes    {args.processes}")

    if args.source:
        staged = V.open_path(args.source, P.channel_index(args.brain, "signal"))
        log(f"  source       {args.source}  {staged.shape}  [local copy]")
        if tuple(staged.shape) != tuple(reader.shape):
            raise ValueError(f"local copy is {staged.shape}, the volume in brains.csv is {reader.shape}")
        staged.close()
    jobs, blk, ov = plan_blocks(args.brain, reader.shape, geo.voxel_um,
                                axial_um, args.blocks, source=args.source)
    log(f"  blocks       {len(jobs)} of {tuple(blk)} vox +{tuple(ov)} overlap")
    if args.blocks:
        log(f"  SMOKE TEST - {args.blocks} blocks only, spread across the volume")
    log()

    t0 = time.time()
    results = []
    if args.processes > 1:
        import multiprocessing as mp
        with mp.Pool(args.processes) as pool:
            for i, r in enumerate(pool.imap_unordered(detect_block, jobs), 1):
                results.append(r)
                if i % max(1, len(jobs) // 20) == 0 or i == len(jobs):
                    el = time.time() - t0
                    log(f"    {i}/{len(jobs)} blocks  {sum(len(x) for x in results):,} cells  "
                        f"{el / 60:.1f} min  eta {(len(jobs) - i) * el / i / 60:.1f} min")
    else:
        for i, j in enumerate(jobs, 1):
            results.append(detect_block(j))
            log(f"    {i}/{len(jobs)}  {sum(len(x) for x in results):,} cells  "
                f"{(time.time() - t0) / 60:.1f} min")

    cells = np.vstack([r for r in results if len(r)]) if any(len(r) for r in results) \
        else np.empty((0, 8), dtype=np.float32)
    elapsed = time.time() - t0

    tag = "_smoke" if args.blocks else ""
    npy = outdir / f"{args.brain}_cells{tag}.npy"
    np.save(npy, cells)

    log()
    log(f"  {len(cells):,} candidates in {elapsed / 60:.1f} min")
    if len(cells):
        log("  snr distribution: "
            + "  ".join(f"p{p}={np.percentile(cells[:, 3], p):.1f}" for p in (50, 75, 90, 99)))
        log()
        log(f"  {'k':>5}{'kept':>12}{'fraction':>11}")
        for k in (3, 4, 5, 6, 7, 8, 9, 10):
            n = int((cells[:, 3] >= k).sum())
            log(f"  {k:>5}{n:>12,}{n / len(cells):>10.1%}")
        log()
        log("  Choosing a threshold later means filtering column 3 (snr) of this table.")
        log("  No re-detection is needed for any k at or above the floor.")

    rec = outdir / f"{args.brain}_detect_run{tag}.json"
    rec.write_text(json.dumps({
        "script": "detect.py",
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": platform.node(), "brain": args.brain,
        "voxel_um": list(geo.voxel_um), "volume_shape": list(reader.shape),
        "columns": ["z", "y", "x", "snr", "dog", "raw_peak", "area_um2", "block_noise"],
        "coordinate_space": "native voxel indices of the signal volume, (z, y, x)",
        "parameters_um": {
            "cell_diameter_um": CELL_DIAMETER_UM, "cell_axial_um": axial_um,
            "cell_axial_source": axial_src,
            "background_disk_um": BACKGROUND_DISK_UM,
            "min_area_um2": MIN_AREA_UM2, "max_area_um2": MAX_AREA_UM2,
            "floor_k": FLOOR_K,
        },
        "blocks": {"n": len(jobs), "size_vox": blk, "overlap_vox": ov,
                   "smoke_test": bool(args.blocks)},
        "n_candidates": int(len(cells)), "elapsed_s": round(elapsed, 1),
        "output": str(npy),
        "geometry": geo.as_record(),
    }, indent=2), encoding="utf-8")
    log(f"  cells   {npy}")
    log(f"  record  {rec}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
