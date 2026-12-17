"""
downsample.py - reduce one channel of a brain to an isotropic grid (25 um, the
atlas resolution, by default).

The xy reduction is a Gaussian-prefiltered resize per plane and the z
reduction an exact area average over contributing planes. Anti-aliasing
matters: the lateral reduction to 25 um is an order of magnitude or more and
depends on the voxel size, so plain interpolation would alias differently in
brains imaged at different voxel sizes. Output planes are written as soon as
they are complete, so peak memory is one source plane plus two output planes.

Input:  the brain's reference (or signal) volume, as listed in data/brains.csv
        (TIFF or stitched CZI; see volumes.py)
Output: processed/<brain>/downsampled/<brain>_<role>_25um.tif + _run.json

Usage:
    python downsample.py idisco_brain1
    python downsample.py idisco_brain1 --role signal
    python downsample.py idisco_brain1 --target-um 10 --suffix qc
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geometry as G  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths as _P  # noqa: E402
import volumes as V  # noqa: E402


def log(msg=""):
    print(msg, flush=True)


def check_plausible_extent(shape, voxel_um, brain):
    """A mouse brain plus its margin is a few mm on every side.

    Catches a wrong voxel size before an hour of reading rather than after.
    """
    mm = [n * v / 1000.0 for n, v in zip(shape, voxel_um)]
    if not all(3.0 <= d <= 25.0 for d in mm):
        raise ValueError(
            f"{brain}: implied physical extent "
            f"({mm[0]:.1f}, {mm[1]:.1f}, {mm[2]:.1f}) mm is not brain-sized.\n"
            "  The voxel size in brains.csv is probably wrong."
        )
    return mm


# ---------------------------------------------------------------------------
# the reduction
# ---------------------------------------------------------------------------
def downsample_streaming(reader, voxel_um, target_um, out_path: Path, log_every=50):
    """Reduce to an isotropic grid, writing output planes as they complete.

    xy: Gaussian-prefiltered resize, per plane.
    z : exact area average - each source plane's physical span is distributed
        across the output bins it overlaps, weighted by overlap.
    """
    from skimage.transform import resize

    vz, vy, vx = (float(v) for v in voxel_um)
    # whole planes, which for a CZI mosaic can be a few pixels larger than its bounding box
    nz, (ny, nx) = reader.shape[0], reader.plane_shape

    out_ny = max(1, int(round(ny * vy / target_um)))
    out_nx = max(1, int(round(nx * vx / target_um)))
    out_nz = max(1, int(round(nz * vz / target_um)))

    log(f"  source   {(nz, ny, nx)}  voxel ({vz:.4f}, {vy:.4f}, {vx:.4f}) um")
    log(f"  target   ({out_nz}, {out_ny}, {out_nx})  voxel {target_um} um isotropic")
    log(f"  factors  z {target_um / vz:.2f}x   y {target_um / vy:.2f}x   x {target_um / vx:.2f}x")
    log()

    acc = {}       # output z index -> float64 accumulator
    wsum = {}      # output z index -> total weight
    plane_stats = []
    t0 = time.time()

    with tifffile.TiffWriter(str(out_path), bigtiff=True) as tw:
        written = 0

        def flush_upto(limit):
            """Write every completed output bin with index < limit."""
            nonlocal written
            for k in sorted(kk for kk in acc if kk < limit):
                img = acc.pop(k) / max(wsum.pop(k), 1e-9)
                v = img[img > 0]
                plane_stats.append({
                    "z": int(k),
                    "p50": float(np.percentile(v, 50)) if v.size else 0.0,
                    "p99": float(np.percentile(v, 99)) if v.size else 0.0,
                    "frac_zero": float((img <= 0).mean()),
                })
                tw.write(
                    np.clip(np.rint(img), 0, 65535).astype(np.uint16),
                    contiguous=True,
                    photometric="minisblack",
                )
                written += 1

        for i in range(nz):
            src = reader.plane(i).astype(np.float32)
            small = resize(
                src, (out_ny, out_nx), order=1, mode="edge",
                anti_aliasing=True, preserve_range=True,
            ).astype(np.float32)

            # physical span of this source plane, in output-bin units
            lo = i * vz / target_um
            hi = (i + 1) * vz / target_um
            k0, k1 = int(np.floor(lo)), int(np.ceil(hi))
            for k in range(k0, min(k1, out_nz)):
                if k < 0:
                    continue
                overlap = min(hi, k + 1.0) - max(lo, float(k))
                if overlap <= 0:
                    continue
                if k not in acc:
                    acc[k] = np.zeros((out_ny, out_nx), dtype=np.float32)
                    wsum[k] = 0.0
                acc[k] += small * overlap
                wsum[k] += overlap

            # every bin below floor(hi) can no longer receive input
            flush_upto(int(np.floor(hi)))

            if i % log_every == 0 or i == nz - 1:
                el = time.time() - t0
                rate = (i + 1) / el if el > 0 else 0
                log(f"    plane {i + 1}/{nz}   out {written}/{out_nz}   "
                    f"{rate:.1f} planes/s   eta {(nz - i - 1) / max(rate, 1e-6) / 60:.1f} min")

        flush_upto(out_nz + 1)

    return {"out_shape": [out_nz, out_ny, out_nx], "planes_written": written,
            "plane_stats": plane_stats, "elapsed_s": round(time.time() - t0, 1)}


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("brain")
    ap.add_argument("--role", default="reference", choices=_P.ROLES)
    ap.add_argument("--target-um", type=float, default=G.ATLAS_RESOLUTION_UM)
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--suffix", default=None,
                    help="tag for the output filename; defaults to the target size")
    args = ap.parse_args()

    geo = G.load_brain(args.brain)
    outdir = Path(args.outdir) if args.outdir else _P.brain_dir(args.brain) / "downsampled"
    outdir.mkdir(parents=True, exist_ok=True)
    tag = args.suffix or f"{args.target_um:g}um"
    out_path = outdir / f"{args.brain}_{args.role}_{tag}.tif"

    log("=" * 72)
    log(f"downsample   {args.brain}   {args.role}")
    log("=" * 72)
    log(f"  orientation  {geo.orientation}")
    log(f"  voxel        {geo.voxel_um} um  (volume {geo.voxel_volume_um3:.2f} um3)")

    src_path = _P.volume(args.brain, args.role)
    reader = V.open_volume(args.brain, args.role)
    voxel = tuple(float(v) for v in geo.voxel_um)
    mm = check_plausible_extent(reader.shape, voxel, args.brain)
    log(f"  reader       {type(reader).__name__}")
    log(f"  source       {src_path}")
    log(f"  output       {out_path}")
    log(f"  extent       {mm[0]:.2f} x {mm[1]:.2f} x {mm[2]:.2f} mm  (DV, AP, ML)")
    log()

    try:
        result = downsample_streaming(reader, voxel, args.target_um, out_path)
    finally:
        reader.close()

    stats = result.pop("plane_stats")
    zero_fracs = [s["frac_zero"] for s in stats]
    p50s = [s["p50"] for s in stats]

    log()
    log(f"  wrote {result['planes_written']} planes in {result['elapsed_s'] / 60:.1f} min")
    log(f"  exact-zero voxels  mean {np.mean(zero_fracs) * 100:.1f}%  max {np.max(zero_fracs) * 100:.1f}%")
    log("    (zeros outside the brain are uncovered corners of the stitched volume and are")
    log("     expected; register.py checks whether any fall INSIDE the brain mask)")
    log(f"  median intensity vs depth  min {np.min(p50s):.0f}  max {np.max(p50s):.0f}")

    record = {
        "script": "downsample.py",
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": platform.node(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "tifffile": tifffile.__version__,
        "brain": args.brain,
        "role": args.role,
        "reader": type(reader).__name__,
        "source": str(src_path),
        "source_shape": list(reader.shape),
        "voxel_um": list(voxel),
        "extent_mm": [round(v, 3) for v in mm],
        "output": str(out_path),
        "target_um": args.target_um,
        "anti_aliasing": "gaussian prefilter in xy (skimage resize), exact area average in z",
        "geometry": geo.as_record(),
        **result,
        "plane_stats": stats,
    }
    rec_path = outdir / f"{args.brain}_{args.role}_{tag}_run.json"
    rec_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    log(f"  run record   {rec_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
