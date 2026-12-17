"""
transform_points.py - map coordinates from brain space into the Allen atlas.

The registration from register.py is applied through transformix's deformation
field on the brain's 25 um grid, T(x) = x + D(x), plus the brain's committed
landmark correction if there is one (correction.py). Axis reordering uses
geometry.reorient_points(), the same convention as the image. Points that land
outside the atlas are DROPPED and counted, never clipped to its boundary.

Library use: load_transform() -> field_for() -> to_atlas().

As a script it checks one brain: every brain-mask voxel is pushed through the
transform and the resulting region-volume profile is correlated with the
atlas's own (--validate), or a CSV of cells is mapped (--cells).
Output: processed/<brain>/registration/<brain>_transform_points_run.json

Usage:
    # validate with no cells, using brain-mask voxels as synthetic points
    python transform_points.py idisco_brain1 --validate

    # real cells: a CSV with columns z,y,x in detection-grid voxels
    python transform_points.py idisco_brain1 --cells cells.csv --cells-um 1.3384
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geometry as G  # noqa: E402
import atlas as A  # noqa: E402
import paths as P  # noqa: E402


def log(m=""):
    print(m, flush=True)


def rule(t):
    log(); log("=" * 72); log(t); log("=" * 72)


def load_transform(reg_dir: Path):
    """Load the elastix transform written by register.py. Returns (po, files)."""
    import itk

    reg_dir = Path(reg_dir)
    files = sorted(reg_dir.glob("TransformParameters.*.txt"),
                   key=lambda p: int(p.name.split(".")[1]))
    if not files:
        raise FileNotFoundError(f"No TransformParameters.*.txt in {reg_dir}. Run register.py first.")
    # Load ONLY the last file. Each file names its predecessor in
    # InitialTransformParameterFileName, so the last one already pulls in the
    # whole chain; adding every file would apply the chain twice.
    po = itk.ParameterObject.New()
    po.AddParameterFile(str(files[-1]))
    return po, files


def deformation_field(po, ref_img):
    """D(x) such that T(x) = x + D(x), on the fixed (brain) grid, ITK xyz order."""
    import tempfile
    import itk

    # transformix also writes the field to disk; keep that out of the working folder
    with tempfile.TemporaryDirectory() as tmp:
        tf = itk.TransformixFilter[itk.Image[itk.F, 3]].New()
        tf.SetMovingImage(ref_img)
        tf.SetTransformParameterObject(po)
        tf.SetOutputDirectory(tmp)
        tf.ComputeDeformationFieldOn()
        tf.UpdateLargestPossibleRegion()
        return itk.array_from_image(tf.GetOutputDeformationField())


def field_for(po, ref_img, brain=None, reg_dir=None, log_fn=print):
    """The deformation field every stage should use: the registration's, plus
    the brain's COMMITTED landmark correction, if any.

    Returns (field, info). info records whether a correction was applied and
    belongs in the caller's run record. Uncommitted landmarks are ignored.
    """
    field = deformation_field(po, ref_img)
    info = {"manual_correction": False}
    if brain is None or reg_dir is None:
        return field, info

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import correction as _K

    rec = _K.load_landmarks(Path(reg_dir), brain)
    if not rec:
        return field, info
    if not rec.get("committed"):
        log_fn(f"  manual landmarks present but NOT COMMITTED "
               f"({len(rec.get('landmarks', []))} pairs) - ignoring them")
        return field, info

    p_vox, q_vox = _K.pairs_from(rec)
    if len(p_vox) == 0:
        return field, info
    # the stored per-brain sigma and ridge, so a committed correction reproduces
    sigma = _K._as_sigma(rec.get("sigma_um", _K.DEFAULT_SIGMA_UM))
    ridge = float(rec.get("ridge", _K.DEFAULT_RIDGE))
    delta = _K.build_delta(field.shape[:3], p_vox, q_vox, field,
                           reg_um=25.0, sigma_um=sigma, ridge=ridge,
                           targets=_K.targets_from(rec))
    # Score folding inside the brain; the surrounding air would dilute it.
    _mp = P.brain_mask(brain)
    _mask = None
    if _mp.exists():
        try:
            _m = tifffile.imread(str(_mp)) > 0
            _mask = _m if _m.shape == field.shape[:3] else None
        except Exception:
            _mask = None
    corrected, jac = _K.apply(field, delta, 25.0, allow_folding=True, mask=_mask)
    # Refuse a correction that makes the map fold more than the registration
    # alone, beyond the larger of a 5% relative and an absolute margin
    # (FOLD_TOL_FRAC, about elastix's run-to-run variation).
    _allow = max(jac["baseline"]["folded_frac"] * 1.05,
                 jac["baseline"]["folded_frac"] + _K.FOLD_TOL_FRAC)
    if jac["folded_frac"] > _allow:
        raise ValueError(
            f"the committed correction for {brain} makes the transform fold "
            f"MORE: {100 * jac['baseline']['folded_frac']:.3f}% -> "
            f"{100 * jac['folded_frac']:.3f}% of in-brain voxels "
            f"(sigma {list(sigma)} um, ridge {ridge:g}). Refusing to compute "
            f"through it. Re-open landmark_editor.py, press Preview to re-fit with the "
            f"current defaults (sigma {list(_K._as_sigma(_K.DEFAULT_SIGMA_UM))}, ridge "
            f"{_K.DEFAULT_RIDGE:g}), and commit again.")
    summary = _K.summary(rec, field)
    info = {"manual_correction": True,
            "n_landmarks": len(p_vox),
            "sigma_um": [float(v) for v in sigma], "ridge": ridge,
            "committed_at": rec.get("modified"),
            "blind": rec.get("blind"),
            "displacement_um": summary,
            "det_jacobian": {k: v for k, v in jac.items() if k != "baseline"},
            "det_jacobian_before": jac.get("baseline")}
    log_fn(f"  MANUAL CORRECTION APPLIED: {len(p_vox)} landmarks, "
           f"median {summary.get('median_um')} um, "
           f"sigma AP {sigma[0]:.0f}/in-plane {sigma[1]:.0f}, "
           f"folded {100 * jac['folded_frac']:.3f}% "
           f"(was {100 * jac['baseline']['folded_frac']:.3f}%)")
    return corrected, info


def to_atlas(points_vox, field, reg_um, atlas_um, atlas_shape):
    """Brain-grid voxel indices -> atlas voxel indices, plus an in-bounds flag.

    points_vox are indices into the REGISTRATION grid, already reoriented to
    the atlas's axis order.
    """
    from scipy.ndimage import map_coordinates

    idx = np.asarray(points_vox, dtype=np.float64)
    coords = idx.T
    disp_itk = np.stack(
        [map_coordinates(field[..., k], coords, order=1, mode="nearest") for k in range(3)],
        axis=1)
    disp = disp_itk[:, ::-1]                      # ITK (x,y,z) -> numpy (a0,a1,a2)
    atlas_um_coords = idx * reg_um + disp         # physical, atlas space
    atlas_vox = atlas_um_coords / atlas_um

    inb = np.ones(len(atlas_vox), dtype=bool)
    for i in range(3):
        inb &= (atlas_vox[:, i] >= 0) & (atlas_vox[:, i] <= atlas_shape[i] - 1)
    return atlas_vox, inb


def load_ontology():
    """Allen structure id -> (acronym, name)."""
    return {i: (v["acronym"], v["name"]) for i, v in A.structure_tree().items()}, A.NAME


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("brain")
    ap.add_argument("--cells", default=None, help="CSV with z,y,x in detection-grid voxels")
    ap.add_argument("--cells-um", type=float, default=None,
                    help="isotropic voxel size of the detection grid, um. Required with --cells.")
    ap.add_argument("--validate", action="store_true",
                    help="no cells: use brain-mask voxels and compare the resulting "
                         "region-volume profile against the atlas's own")
    ap.add_argument("--target-um", type=float, default=G.ATLAS_RESOLUTION_UM)
    args = ap.parse_args()

    import itk

    reg_dir = P.register_dir(args.brain)
    ds = P.downsampled(args.brain, "reference", args.target_um)

    rule(f"transform points   {args.brain}")
    geo = G.load_brain(args.brain)

    brain = tifffile.imread(str(ds)).astype(np.float32)
    brain = G.reorient(brain, geo.orientation, G.ATLAS_ORIENTATION)
    mask = tifffile.imread(str(P.brain_mask(args.brain))).astype(bool)
    ann = A.annotation()
    log(f"  registration grid {brain.shape} @ {args.target_um} um")
    log(f"  atlas annotation  {ann.shape} @ {G.ATLAS_RESOLUTION_UM} um")

    po, files = load_transform(reg_dir)
    log(f"  transform stages  {[f.name for f in files]}")

    ref = itk.image_from_array(np.ascontiguousarray(brain))
    ref.SetSpacing([float(args.target_um)] * 3)
    ref.SetOrigin([0.0, 0.0, 0.0])
    field, corr_info = field_for(po, ref, args.brain, reg_dir, log)
    log(f"  deformation field {field.shape}")

    # ---- get points into REGISTRATION-grid voxels, in atlas axis order -----
    if args.cells:
        if args.cells_um is None:
            raise SystemExit("--cells-um is required with --cells")
        import csv as _csv
        rows = list(_csv.DictReader(open(args.cells, newline="", encoding="utf-8")))
        det = np.array([[float(r["z"]), float(r["y"]), float(r["x"])] for r in rows])
        log(f"  loaded {len(det):,} cells from {args.cells}")
        # detection grid -> registration grid, then reorient
        det_shape = tuple(int(np.ceil(det[:, i].max())) + 1 for i in range(3))
        pts = det * (args.cells_um / args.target_um)
        pts = G.reorient_points(pts, tuple(int(s * args.cells_um / args.target_um)
                                           for s in det_shape),
                                geo.orientation, G.ATLAS_ORIENTATION)
        source = f"{args.cells} ({args.cells_um} um grid)"
    else:
        if not args.validate:
            raise SystemExit("give --cells or --validate")
        pts = np.argwhere(mask).astype(np.float64)
        log(f"  VALIDATION: using {len(pts):,} brain-mask voxels as synthetic points")
        source = "brain mask voxels (validation)"

    atlas_vox, inb = to_atlas(pts, field, args.target_um, G.ATLAS_RESOLUTION_UM, ann.shape)

    rule("results")
    lost = int((~inb).sum())
    log(f"  points transformed      {len(pts):,}")
    log(f"  landed outside the atlas {lost:,}  ({100 * lost / max(len(pts), 1):.3f}%)")
    log("    (dropped, not clipped to the atlas boundary)")

    kept = atlas_vox[inb]
    ijk = np.rint(kept).astype(int)
    for i in range(3):
        ijk[:, i] = np.clip(ijk[:, i], 0, ann.shape[i] - 1)
    labels = ann[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
    labelled = labels > 0
    log(f"  inside a labelled region {int(labelled.sum()):,} "
        f"({100 * labelled.mean():.1f}% of those kept)")
    log(f"  distinct regions hit     {len(np.unique(labels[labelled]))}")

    onto, onto_path = load_ontology()
    ids, counts = np.unique(labels[labelled], return_counts=True)
    order = np.argsort(counts)[::-1]
    log()
    log("  top regions by point count:")
    for k in order[:12]:
        rid = int(ids[k])
        acr, name = onto.get(rid, ("", ""))
        log(f"    {rid:<8} {acr:<10} {counts[k]:>9,}  {name[:44]}")

    result = {
        "script": "transform_points.py",
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": platform.node(),
        "brain": args.brain,
        "source": source,
        "registration_dir": str(reg_dir),
        "transform_files": [f.name for f in files],
        "correction": corr_info,
        "sample_orientation": geo.orientation,
        "atlas_orientation": G.ATLAS_ORIENTATION,
        "registration_grid_um": args.target_um,
        "atlas_um": G.ATLAS_RESOLUTION_UM,
        "n_points": int(len(pts)),
        "n_outside_atlas": lost,
        "frac_outside_atlas": float(lost / max(len(pts), 1)),
        "n_in_labelled_region": int(labelled.sum()),
        "n_regions": int(len(np.unique(labels[labelled]))),
        "ontology": onto_path,
        "out_of_bounds_policy": "dropped, never clipped",
    }

    # ---- validation: does the region profile look like a brain? -----------
    if args.validate:
        rule("validation")
        atlas_ids, atlas_counts = np.unique(ann[ann > 0], return_counts=True)
        amap = dict(zip(atlas_ids.tolist(), atlas_counts.tolist()))
        common = [r for r in ids.tolist() if r in amap]
        ours = np.array([counts[list(ids).index(r)] for r in common], float)
        theirs = np.array([amap[r] for r in common], float)
        ours /= ours.sum(); theirs /= theirs.sum()
        r = float(np.corrcoef(ours, theirs)[0, 1])
        spear = float(np.corrcoef(np.argsort(np.argsort(ours)),
                                  np.argsort(np.argsort(theirs)))[0, 1])
        log(f"  regions shared with the atlas   {len(common)}")
        log(f"  region-volume correlation       r = {r:.4f}   (rank r = {spear:.4f})")
        log("    Every brain voxel is pushed through the transform and binned by")
        log("    region. If the registration is sound, the resulting region-volume")
        log("    profile must resemble the atlas's own - a brain is a brain.")
        # 0.85 rather than 0.90: a brain whose brainstem was cut short during
        # dissection cannot match the atlas profile at the posterior end.
        ok = r > 0.85 and result["frac_outside_atlas"] < 0.05
        log()
        log(f"  {'PASS' if ok else 'FAIL'}  "
            f"(want r > 0.85 and < 5% of points outside the atlas)")
        result["validation"] = {"region_volume_r": r, "region_volume_rank_r": spear,
                                "n_common_regions": len(common), "passed": bool(ok)}

    out = reg_dir / f"{args.brain}_transform_points_run.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    log()
    log(f"  run record  {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
