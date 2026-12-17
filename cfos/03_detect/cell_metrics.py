"""
cell_metrics.py - measure the apparent size and contrast of c-Fos nuclei, per brain.

Detection parameters are in microns so they hold at any voxel size. The lateral
size of a nucleus (~9 um) does not depend on the microscope, but its axial
extent is set by the light-sheet point-spread function, so it is measured here
(per brain, from random mid-volume crops of the signal channel) rather than
assumed. detect.py reads the axial extent from the output.

Input:  the signal volume of each brain (data/brains.csv; volumes.py).
Output: qc/detect/cell_metrics.json (merged with any brains already in it).

Usage:
    python cell_metrics.py idisco_brain1
    python cell_metrics.py idisco_brain1 idisco_brain2 idisco_brain3 --crops 6
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "02_register"))
import geometry as G  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths as _P  # noqa: E402
import volumes as V  # noqa: E402


def log(m=""):
    print(m, flush=True)


def open_crop_reader(brain, role="signal"):
    """(reader, geometry) for one brain's channel; reader.crop(z, y, x, dz, dy, dx)."""
    return V.open_volume(brain, role), G.load_brain(brain)


# ---------------------------------------------------------------------------
def measure_crop(s, voxel_um, min_area_um2=25.0, min_peak_over_noise=10.0,
                 k_noise=6.0):
    """Background, noise and per-object geometry for one crop."""
    from scipy import ndimage as ndi

    vz, vy, vx = voxel_um
    bg = float(np.percentile(s, 50))
    mad = max(float(np.median(np.abs(s - bg))) * 1.4826, 1e-6)
    thr = bg + k_noise * mad

    lab, n = ndi.label(s > thr)
    if n == 0:
        return None
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    objs = ndi.find_objects(lab)

    # Objects are filtered in physical units and on contrast, so the criterion
    # does not depend on the voxel size.
    px_um2 = vy * vx
    dxy, dz, peak = [], [], []
    for i in range(1, n + 1):
        sl = objs[i - 1]
        obj = lab[sl] == i
        pk = float(s[sl][obj].max())
        if (pk - bg) < min_peak_over_noise * mad:
            continue
        # lateral area in the object's brightest plane
        zi = int(np.argmax([s[sl][k][obj[k]].max() if obj[k].any() else -np.inf
                            for k in range(obj.shape[0])]))
        if obj[zi].sum() * px_um2 < min_area_um2:
            continue
        # bounding-box extents; for near-spherical objects this tracks diameter
        dz.append((sl[0].stop - sl[0].start) * vz)
        dxy.append(((sl[1].stop - sl[1].start) * vy + (sl[2].stop - sl[2].start) * vx) / 2.0)
        peak.append(pk)
    if len(dxy) < 20:
        return None

    dxy, dz, peak = np.array(dxy), np.array(dz), np.array(peak)
    vol_mm3 = float(np.prod(s.shape) * vz * vy * vx) / 1e9
    return {
        "background": bg, "noise_mad": mad, "threshold_used": thr,
        "n_objects": int(len(dxy)),
        "density_per_mm3": float(len(dxy) / vol_mm3),
        "xy_diameter_um": float(np.median(dxy)),
        "xy_diameter_iqr": [float(np.percentile(dxy, 25)), float(np.percentile(dxy, 75))],
        "z_extent_um": float(np.median(dz)),
        "z_extent_iqr": [float(np.percentile(dz, 25)), float(np.percentile(dz, 75))],
        "z_extent_planes": float(np.median(dz) / vz),
        "anisotropy_z_over_xy": float(np.median(dz) / max(np.median(dxy), 1e-6)),
        "peak_intensity": float(np.median(peak)),
        "peak_over_background": float(np.median(peak) / bg),
        "peak_over_noise": float((np.median(peak) - bg) / mad),
    }


def measure_brain(brain, n_crops=6, crop_um=(280.0, 900.0, 900.0), seed=0):
    reader, geo = open_crop_reader(brain)
    vz, vy, vx = geo.voxel_um
    nz, ny, nx = reader.shape
    dz = max(8, int(round(crop_um[0] / vz)))
    dy = int(round(crop_um[1] / vy))
    dx = int(round(crop_um[2] / vx))

    log(f"  source {getattr(reader, 'path', '?')}")
    log(f"  volume {reader.shape}  voxel ({vz:.4f}, {vy:.4f}, {vx:.4f}) um")
    log(f"  crops  {n_crops} x ({dz}, {dy}, {dx}) vox = "
        f"({dz * vz:.0f}, {dy * vy:.0f}, {dx * vx:.0f}) um")

    rng = np.random.default_rng(seed)
    got, tried = [], 0
    # sample within the middle of the volume, where brain is essentially certain
    while len(got) < n_crops and tried < n_crops * 8:
        tried += 1
        z = int(rng.uniform(0.30, 0.70) * (nz - dz))
        y = int(rng.uniform(0.25, 0.75) * (ny - dy))
        x = int(rng.uniform(0.25, 0.75) * (nx - dx))
        try:
            s = reader.crop(z, y, x, dz, dy, dx)
        except Exception as e:
            log(f"    crop at z{z} y{y} x{x} failed: {type(e).__name__}")
            continue
        m = measure_crop(s, geo.voxel_um)
        if m is None:
            continue
        m["location"] = [z, y, x]
        got.append(m)
        log(f"    z{z:<6} y{y:<6} x{x:<6}  bg {m['background']:>6.0f}  "
            f"xy {m['xy_diameter_um']:>5.1f} um  z {m['z_extent_um']:>5.1f} um  "
            f"peak/bg {m['peak_over_background']:.2f}  n {m['n_objects']:>5}")
    return got, geo


def summarise(per_crop):
    def med(key):
        return float(np.median([c[key] for c in per_crop]))
    return {
        "n_crops": len(per_crop),
        "background": med("background"),
        "noise_mad": med("noise_mad"),
        "xy_diameter_um": med("xy_diameter_um"),
        "z_extent_um": med("z_extent_um"),
        "z_extent_planes": med("z_extent_planes"),
        "anisotropy_z_over_xy": med("anisotropy_z_over_xy"),
        "peak_over_background": med("peak_over_background"),
        "peak_over_noise": med("peak_over_noise"),
        "density_per_mm3": med("density_per_mm3"),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("brains", nargs="+")
    ap.add_argument("--crops", type=int, default=6)
    ap.add_argument("--out", default=str(_P.QC / "detect" / "cell_metrics.json"))
    args = ap.parse_args()

    all_results = {}
    for b in args.brains:
        log()
        log("=" * 76)
        log(f"{b}")
        log("=" * 76)
        try:
            crops, geo = measure_brain(b, args.crops)
        except FileNotFoundError as e:
            log(f"  SKIP - no data: {e}")
            continue
        if not crops:
            log("  SKIP - no crop yielded enough objects")
            continue
        s = summarise(crops)
        all_results[b] = {"voxel_um": list(geo.voxel_um),
                          "summary": s, "per_crop": crops}
        log()
        log(f"  MEDIAN OVER {s['n_crops']} CROPS")
        log(f"    background / noise      {s['background']:.0f} / {s['noise_mad']:.1f}")
        log(f"    lateral diameter        {s['xy_diameter_um']:.1f} um")
        log(f"    axial extent            {s['z_extent_um']:.1f} um "
            f"({s['z_extent_planes']:.1f} planes)")
        log(f"    anisotropy z/xy         {s['anisotropy_z_over_xy']:.2f}")
        log(f"    peak / background       {s['peak_over_background']:.2f}")
        log(f"    peak / noise            {s['peak_over_noise']:.1f}")

    if len(all_results) > 1:
        log()
        log("=" * 76)
        log("ACROSS BRAINS")
        log("=" * 76)
        log(f"{'brain':<16}{'xy um':>8}{'z um':>8}{'z/xy':>7}"
            f"{'bg':>7}{'noise':>7}{'pk/bg':>7}{'xy px':>7}{'z px':>7}")
        for b, r in all_results.items():
            s = r["summary"]
            vz, vy, _ = r["voxel_um"]
            log(f"{b:<16}{s['xy_diameter_um']:>8.1f}{s['z_extent_um']:>8.1f}"
                f"{s['anisotropy_z_over_xy']:>7.2f}{s['background']:>7.0f}"
                f"{s['noise_mad']:>7.1f}{s['peak_over_background']:>7.2f}"
                f"{s['xy_diameter_um'] / vy:>7.1f}{s['z_extent_um'] / vz:>7.1f}")
        log()
        log("  The last two columns are the same physical object measured in voxels.")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Merge rather than replace, so brains measured in earlier runs are kept
    # (detection falls back to a default axial extent for a missing brain).
    # The previous file is backed up first.
    merged = {}
    if out.exists():
        try:
            merged = json.loads(out.read_text(encoding="utf-8")).get("results", {})
            backup = out.with_name(out.stem + f"_backup_{datetime.now():%Y%m%d_%H%M%S}.json")
            backup.write_text(out.read_text(encoding="utf-8"), encoding="utf-8")
        except Exception as e:
            raise SystemExit(f"cannot read existing {out} ({e}); refusing to overwrite it")
    merged.update(all_results)
    out.write_text(json.dumps({
        "script": "cell_metrics.py",
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "results": merged,
    }, indent=2), encoding="utf-8")
    log()
    log(f"  written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
