"""
cells_to_atlas.py - detections -> atlas space -> region counts + voxel density.

Applies the detection threshold (snr >= k) to the candidates stored by
detect.py, maps the cells through the brain's registration (elastix plus the
committed landmark correction) into the Allen CCFv3 25 um atlas, and writes
per brain, in atlas space:

  1. a per-region table: counts, region volume and density per mm3, for the
     whole region and per half of the atlas (low / high ML index). The
     denominator is the region volume that was actually imaged.
  2. a smoothed voxel density volume (cells per mm3).
  3. the imaged-extent mask (atlas voxels inside the field of view).

The overall pipeline is adapted from Zimmerman et al. 2025 (Nature 642,
700-709; github.com/cazimmerman/cta).

"low_ml"/"high_ml" are atlas halves by ML index; which is anatomical left or
right is inferred, not measured (see geometry.SAMPLE_ORIENTATION).

Input:  processed/<brain>/cells/<brain>_cells.npy, the registration folder,
        the 25 um downsampled reference volume, the Allen CCFv3.
Output: <brain>_regions_k<k>.csv, <brain>_density_k<k>.npy,
        <brain>_imaged_mask_25um.npy and <brain>_cells_to_atlas_run.json in
        --outdir (default processed/<brain>/cells/).

Usage:
    python cells_to_atlas.py idisco_brain1
    python cells_to_atlas.py idisco_brain1 --k 6 7 8      # sensitivity sweep
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import tifffile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))
sys.path.insert(0, str(HERE.parents[0] / "02_register"))
import atlas as A  # noqa: E402
import geometry as G  # noqa: E402
import paths as P  # noqa: E402

DEFAULT_K = 7.0
# Candidates whose block noise sits at a 1e-6 floor come from uniform blocks
# (padding outside the stitched volume) with no noise estimate: their snr is
# meaningless and passes every threshold, so they are dropped. detect.py skips
# such blocks; cell files from a version with that floor contain them.
DEGENERATE_NOISE = 1.5e-6
SMOOTH_UM = 100.0     # density kernel; ~4 atlas voxels


def log(m=""):
    print(m, flush=True)


def region_ancestry():
    """Allen structure tree as {structure id: node}, and its source."""
    return A.structure_tree(), A.NAME


def imaged_extent_mask(brain_shape, field, reg_um, atlas_um, atlas_shape,
                       slab=8, ss=2):
    """Which atlas voxels were inside this brain's field of view.

    Every voxel of the registration grid (the acquired box, not a tissue mask)
    is pushed through the same deformation field as the cells. The grid is
    supersampled ss-fold per axis before scattering, because the forward map
    expands volume (~1.5x) and one sample per source voxel would leave a third
    of target voxels unhit; a one-voxel closing and hole fill repair the rest.
    Returns (mask, voxels before closing, voxels after).
    """
    from scipy import ndimage as ndi

    mask = np.zeros(atlas_shape, dtype=bool)
    nz, ny, nx = brain_shape
    ys, xs = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    for z0 in range(0, nz, slab):
        z1 = min(z0 + slab, nz)
        # one plane of overlap: a slab is interpolated only within itself, so
        # without it every slab boundary leaves an unsampled sheet behind.
        ze = min(z1 + 1, nz)
        d = ze - z0
        zz = np.broadcast_to(np.arange(z0, ze)[:, None, None], (d, ny, nx))
        idx = np.stack([zz,
                        np.broadcast_to(ys, (d, ny, nx)),
                        np.broadcast_to(xs, (d, ny, nx))], axis=-1).astype(np.float32)
        # physical position in atlas space; ITK (x,y,z) -> numpy axis order
        A = idx * reg_um + field[z0:ze, :, :, ::-1]
        if ss > 1 and d > 1:
            A = ndi.zoom(A, (ss, ss, ss, 1), order=1)
        av = np.rint(A / atlas_um).astype(np.int32).reshape(-1, 3)
        ok = np.ones(len(av), dtype=bool)
        for i in range(3):
            ok &= (av[:, i] >= 0) & (av[:, i] < atlas_shape[i])
        av = av[ok]
        mask[av[:, 0], av[:, 1], av[:, 2]] = True

    raw = int(mask.sum())
    st = ndi.generate_binary_structure(3, 1)
    mask = ndi.binary_closing(mask, structure=st, iterations=1)
    mask = ndi.binary_fill_holes(mask)
    return mask, raw, int(mask.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("brain")
    ap.add_argument("--k", type=float, nargs="+", default=[DEFAULT_K],
                    help="detection threshold(s) in units of local noise")
    ap.add_argument("--cells", default=None)
    ap.add_argument("--smooth-um", type=float, default=SMOOTH_UM)
    ap.add_argument("--outdir", default=None,
                    help="where to write outputs (default processed/<brain>/cells)")
    args = ap.parse_args()

    from scipy import ndimage as ndi
    import transform_points as C

    geo = G.load_brain(args.brain)
    row = P.brain_row(args.brain)
    reg = P.register_dir(args.brain)
    det = P.detect_dir(args.brain)
    out = Path(args.outdir) if args.outdir else det
    P.ensure(out)

    cells_path = Path(args.cells) if args.cells else det / f"{args.brain}_cells.npy"
    if not cells_path.exists():
        alt = det / f"{args.brain}_cells_smoke.npy"
        if alt.exists():
            cells_path = alt
            log(f"  NOTE: using the SMOKE-TEST detections ({alt.name}). These cover only")
            log("  a few blocks, so counts and densities are NOT whole-brain numbers.")
        else:
            raise SystemExit(f"no detections at {cells_path}; run detect.py first")

    cells = np.load(cells_path)

    n_before = len(cells)
    cells = cells[cells[:, 7] > DEGENERATE_NOISE]
    n_degen = n_before - len(cells)
    log("=" * 76)
    log(f"cells to atlas   {args.brain}  (group {row.get('group') or '?'})")
    log("=" * 76)
    log(f"  detections   {len(cells):,} candidates from {cells_path.name}")
    if n_degen:
        log(f"  DROPPED      {n_degen:,} ({n_degen / max(n_before, 1):.1%}) from blocks with a")
        log("               degenerate noise estimate - their snr is meaningless and")
        log("               passes every threshold.")

    ann = A.annotation()
    brain = tifffile.imread(str(P.downsampled(args.brain, "reference", 25.0))).astype(np.float32)
    brain = G.reorient(brain, geo.orientation, G.ATLAS_ORIENTATION)

    po, files = C.load_transform(reg)
    import itk
    ref = itk.image_from_array(np.ascontiguousarray(brain))
    ref.SetSpacing([25.0] * 3)
    ref.SetOrigin([0.0, 0.0, 0.0])
    field, corr_info = C.field_for(po, ref, args.brain, reg, log)
    log(f"  transform    {len(files)} stages, field {field.shape}")

    by_id, tree_path = region_ancestry()
    vox_um = np.asarray(geo.voxel_um, float)
    results = {}

    # what was imaged, in atlas space - the denominator every density uses
    imaged, raw_vox, filled_vox = imaged_extent_mask(
        brain.shape, field, 25.0, 25.0, ann.shape)
    repair = (filled_vox - raw_vox) / max(filled_vox, 1)
    log(f"  imaged extent {filled_vox * 25.0 ** 3 / 1e9:,.1f} mm3 of atlas space "
        f"({filled_vox / imaged.size:.1%} of the volume; morphology changed "
        f"it by {repair:+.1%})")
    if repair > 0.05:
        log("  WARNING: closing added more than 5% of the imaged volume. At ss=2 the")
        log("  scatter should be dense enough that it adds almost nothing, so this")
        log("  denominator is partly shape assumption - check it before trusting it.")

    mid = ann.shape[2] / 2.0
    ml_low = np.arange(ann.shape[2]) < mid
    nlab = int(ann.max()) + 1
    # region volumes: in the atlas outright, and intersected with what was imaged
    vol_atlas = np.bincount(ann.ravel(), minlength=nlab)
    vol_imaged = np.bincount(ann[imaged].ravel(), minlength=nlab)
    vol_imaged_low = np.bincount(
        ann[imaged & ml_low[None, None, :]].ravel(), minlength=nlab)
    vol_imaged_high = vol_imaged - vol_imaged_low
    VOX_MM3 = 25.0 ** 3 / 1e9
    frac_imaged_brain = float(vol_imaged[1:].sum()) / max(float(vol_atlas[1:].sum()), 1.0)
    log(f"  of all labelled atlas tissue, {frac_imaged_brain:.1%} was inside "
        f"the field of view")

    for k in args.k:
        sel = cells[cells[:, 3] >= k]
        # native voxel index -> 25 um registration grid -> atlas axis order
        pts = sel[:, :3] * (vox_um / 25.0)
        pts = G.reorient_points(pts, tuple(int(s * v / 25.0) for s, v in
                                           zip(np.ceil(cells[:, :3].max(axis=0)) + 1, vox_um)),
                                geo.orientation, G.ATLAS_ORIENTATION)
        # cells mapped outside the atlas are dropped, not clipped to its edge
        atlas_vox, inb = C.to_atlas(pts, field, 25.0, 25.0, ann.shape)
        kept = atlas_vox[inb]
        ijk = np.clip(np.rint(kept).astype(int), 0,
                      np.array(ann.shape) - 1)
        labels = ann[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
        in_region = labels > 0

        # hemisphere from the atlas midline (ML is axis 2)
        hemi = np.where(ijk[:, 2] < mid, "low_ml", "high_ml")

        log()
        log(f"  k={k:g}")
        log(f"    passing threshold     {len(sel):,}  ({len(sel) / max(len(cells), 1):.1%} of candidates)")
        log(f"    outside the atlas     {int((~inb).sum()):,}  ({(~inb).mean():.2%})  [dropped]")
        log(f"    inside a region       {int(in_region.sum()):,}  ({in_region.mean():.1%} of kept)")
        log(f"    distinct regions      {len(np.unique(labels[in_region]))}"
            f"  (regions containing at least one cell)")

        # One row for every region this brain imaged, including those with no
        # cells: zero cells is a count, a region never imaged is missing (no row).
        lab_r = labels[in_region]
        hemi_r = hemi[in_region]
        cnt = np.bincount(lab_r, minlength=nlab)
        cnt_lo = np.bincount(lab_r[hemi_r == "low_ml"], minlength=nlab)
        cnt_hi = np.bincount(lab_r[hemi_r == "high_ml"], minlength=nlab)
        ids = np.flatnonzero(vol_imaged > 0)
        ids = ids[ids > 0]                       # 0 is "outside any region"
        rows = []
        for rid in ids.tolist():
            n = int(cnt[rid])
            v_atlas = float(vol_atlas[rid]) * VOX_MM3
            v_img = float(vol_imaged[rid]) * VOX_MM3
            v_lo = float(vol_imaged_low[rid]) * VOX_MM3
            v_hi = float(vol_imaged_high[rid]) * VOX_MM3
            n_lo = int(cnt_lo[rid])
            n_hi = int(cnt_hi[rid])
            info = by_id.get(int(rid), {})
            rows.append({
                "brain": args.brain, "group": row.get("group", ""), "k": k,
                "region_id": int(rid), "acronym": info.get("acronym", ""),
                "name": info.get("name", ""),
                "n_cells": int(n),
                "region_volume_mm3": round(v_img, 4),
                "region_volume_atlas_mm3": round(v_atlas, 4),
                "frac_region_imaged": round(v_img / v_atlas, 4) if v_atlas > 0 else 0.0,
                "density_per_mm3": round(n / v_img, 2) if v_img > 0 else 0.0,
                "density_per_mm3_atlas_volume": round(n / v_atlas, 2) if v_atlas > 0 else 0.0,
                "n_low_ml": n_lo, "n_high_ml": n_hi,
                "region_volume_low_ml_mm3": round(v_lo, 4),
                "region_volume_high_ml_mm3": round(v_hi, 4),
                "density_low_ml_per_mm3": round(n_lo / v_lo, 2) if v_lo > 0 else 0.0,
                "density_high_ml_per_mm3": round(n_hi / v_hi, 2) if v_hi > 0 else 0.0,
            })
        rows.sort(key=lambda r: -r["n_cells"])
        csv_path = out / f"{args.brain}_regions_k{k:g}.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

        # voxel density volume in atlas space, smoothed
        dens = np.zeros(ann.shape, dtype=np.float32)
        np.add.at(dens, (ijk[in_region, 0], ijk[in_region, 1], ijk[in_region, 2]), 1.0)
        sig = args.smooth_um / 25.0
        dens = ndi.gaussian_filter(dens, sig)
        # gaussian_filter's kernel sums to 1, so the total count is preserved;
        # dividing by the voxel volume, (25 um)^3, gives cells per mm3
        dens *= 1e9 / (25.0 ** 3)
        npy = out / f"{args.brain}_density_k{k:g}.npy"
        np.save(npy, dens.astype(np.float32))

        log(f"    region table          {csv_path.name}")
        log(f"    density volume        {npy.name}  ({dens.shape}, smoothed {args.smooth_um:g} um)")
        log("    top regions: " + ", ".join(
            f"{r['acronym'] or r['region_id']} {r['n_cells']:,}" for r in rows[:6]))

        under = sum(1 for r in rows if r["frac_region_imaged"] < 0.90)
        with_cells = sum(1 for r in rows if r["n_cells"] > 0)
        log(f"    rows written          {len(rows)} regions imaged, of which"
            f" {with_cells} have cells")
        log(f"    regions <90% imaged   {under} of {len(rows)}   [density uses the"
            f" imaged volume, so these are not biased low]")

        results[str(k)] = {
            "n_candidates": int(len(cells)), "n_passing": int(len(sel)),
            "n_outside_atlas": int((~inb).sum()),
            "frac_outside_atlas": float((~inb).mean()),
            "n_in_region": int(in_region.sum()),
            "n_regions": int(len(np.unique(labels[in_region]))),
            "region_table": csv_path.name, "density_volume": npy.name,
        }

    rec = out / f"{args.brain}_cells_to_atlas_run.json"
    rec.write_text(json.dumps({
        "script": "cells_to_atlas.py",
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "brain": args.brain, "group": row.get("group", ""),
        "cells_file": str(cells_path), "smoke_test": "smoke" in cells_path.name,
        "transform_stages": [f.name for f in files],
        "correction": corr_info,
        "thresholds": args.k, "smooth_um": args.smooth_um,
        "structure_tree": tree_path,
        "hemisphere_note": "low_ml/high_ml, NOT left/right - handedness unverified",
        "out_of_bounds_policy": "dropped, never clipped",
        "denominator": "region volume intersected with the imaged field of view",
        "imaged_extent": {
            "atlas_voxels_raw": raw_vox,
            "atlas_voxels_filled": filled_vox,
            "frac_added_by_closing": round(repair, 5),
            "imaged_mm3": round(filled_vox * VOX_MM3, 2),
            "frac_of_labelled_atlas_imaged": round(frac_imaged_brain, 5),
        },
        "by_threshold": results,
        "geometry": geo.as_record(),
    }, indent=2), encoding="utf-8")
    # saved after the run record: readers treat a mask older than the record as stale
    mask_path = out / f"{args.brain}_imaged_mask_25um.npy"
    np.save(mask_path, imaged)
    log()
    log(f"  imaged mask  {mask_path}")
    log(f"  record  {rec}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
