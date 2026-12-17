"""
ground_truth_crops.py - cut native-resolution crops for hand counting, positioned by region.

The detection threshold cannot be chosen from the data alone, so it is chosen
against hand counts (score_ground_truth.py). A single threshold has to work in
dense and in sparse tissue, which fail differently (merged neighbours vs.
debris), so crops are taken from a dense, a structured and a sparse region
(default Isocortex, HPF, TH). The atlas annotation is warped into brain space
through the registration, and each crop is centred deep inside its region.
Crops are cut from the same signal volume detection runs on, and their position
is recorded.

Input:  the signal volume, the 25 um downsampled reference volume, the elastix
        registration, the Allen CCFv3.
Output: qc/detect/ground_truth/<brain>/<brain>_<region>_z.._y.._x...tif (ImageJ
        calibrated) and <brain>_ground_truth_manifest.json; the warped
        annotation is written to the brain's registration folder.

Counting (Fiji):
    Open a crop; Image > Adjust > Brightness/Contrast.
    Multi-point tool with "Show all" and "Label points" ticked.
    Click each c-Fos+ nucleus once, on its brightest plane; count only nuclei
      whose brightest plane is inside the stack.
    Analyze > Set Measurements... -> Centroid and Stack position;
    Analyze > Measure (one row per point, with its slice);
    Results window: File > Save As -> <crop basename>_counted.csv
    (not "Save As > XY Coordinates", which carries no z).

Usage:
    python ground_truth_crops.py idisco_brain1
    python ground_truth_crops.py idisco_brain1 --regions Isocortex HPF TH --size-um 300 270 270
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "02_register"))
import geometry as G  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import atlas as A  # noqa: E402
import paths as P  # noqa: E402
import volumes as V  # noqa: E402

# dense / structured / sparse - they fail in different directions
DEFAULT_REGIONS = ["Isocortex", "HPF", "TH"]


def log(m=""):
    print(m, flush=True)


def descendants_of(acronyms):
    """Every structure id under each acronym, via parent_id ancestry."""
    by_id = A.structure_tree()
    want = {}
    for acr in acronyms:
        roots = [i for i, v in by_id.items() if v.get("acronym") == acr]
        if not roots:
            log(f"  WARNING: acronym {acr!r} not in the structure tree, skipping")
            continue
        root = roots[0]
        ids = set()
        for i, v in by_id.items():
            j, hops = i, 0
            while j is not None and hops < 40:
                if j == root:
                    ids.add(i)
                    break
                p = by_id.get(j, {}).get("parent_id")
                j = int(p) if p is not None else None
                hops += 1
        want[acr] = ids
    return want


def warp_annotation(reg_dir, brain_shape, target_um):
    """Resample the atlas annotation into brain space, nearest neighbour.

    The atlas was the moving image, so transformix maps it onto the brain grid
    directly. Interpolation order is forced to 0 because these are labels, and
    labels are warped as small consecutive indices because Allen ids exceed
    what float32 holds exactly.
    """
    import itk
    import transform_points as C

    po, files = C.load_transform(Path(reg_dir))
    po.SetParameter("FinalBSplineInterpolationOrder", "0")
    po.SetParameter("ResultImagePixelType", "float")

    ids, index = np.unique(A.annotation(), return_inverse=True)
    index = index.reshape(A.SHAPE)
    mov = itk.image_from_array(np.ascontiguousarray(index.astype(np.float32)))
    mov.SetSpacing([float(G.ATLAS_RESOLUTION_UM)] * 3)
    mov.SetOrigin([0.0, 0.0, 0.0])

    out = itk.transformix_filter(mov, transform_parameter_object=po, log_to_console=False)
    k = np.clip(np.rint(itk.array_from_image(out)).astype(np.int64), 0, len(ids) - 1)
    return ids[k].astype(np.int64), [f.name for f in files]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("brain")
    ap.add_argument("--regions", nargs="+", default=DEFAULT_REGIONS)
    ap.add_argument("--size-um", type=float, nargs=3, default=[300.0, 270.0, 270.0],
                    help="axial, lateral, lateral extent of each crop")
    ap.add_argument("--target-um", type=float, default=G.ATLAS_RESOLUTION_UM)
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()

    from scipy import ndimage as ndi

    geo = G.load_brain(args.brain)
    reg_dir = P.register_dir(args.brain)
    outdir = Path(args.outdir) if args.outdir else P.ground_truth_dir(args.brain)
    outdir.mkdir(parents=True, exist_ok=True)

    log("=" * 76)
    log(f"ground-truth crops   {args.brain}")
    log("=" * 76)

    ds = P.downsampled(args.brain, "reference", args.target_um)
    brain25 = tifffile.imread(str(ds))
    brain25_asr = G.reorient(brain25, geo.orientation, G.ATLAS_ORIENTATION)

    log("  warping the atlas annotation into brain space...")
    warped, stages = warp_annotation(reg_dir, brain25_asr.shape, args.target_um)
    log(f"    {warped.shape}, {len(np.unique(warped)) - 1} distinct labels")
    tifffile.imwrite(str(reg_dir / f"{args.brain}_warped_annotation.tif"),
                     warped.astype(np.uint32))

    # back to the native axis order so it indexes the same way as the raw data
    warped_sar = G.reorient(warped, G.ATLAS_ORIENTATION, geo.orientation)

    groups = descendants_of(args.regions)
    reader = V.open_volume(args.brain, "signal")
    vz, vy, vx = geo.voxel_um
    dz = max(8, int(round(args.size_um[0] / vz)))
    dy = int(round(args.size_um[1] / vy))
    dx = int(round(args.size_um[2] / vx))
    scale = np.array([args.target_um / vz, args.target_um / vy, args.target_um / vx])

    log(f"  crop size    ({dz}, {dy}, {dx}) vox = "
        f"({dz * vz:.0f}, {dy * vy:.0f}, {dx * vx:.0f}) um")
    log()

    manifest = []
    for acr, ids in groups.items():
        m = np.isin(warped_sar, list(ids))
        if not m.any():
            log(f"  {acr:<12} not present in this brain, skipping")
            continue
        # erode so the crop sits well inside the region rather than on a border
        need = np.ceil(np.array([dz, dy, dx]) / scale / 2).astype(int)
        er = ndi.binary_erosion(m, np.ones(tuple(np.maximum(need, 1))))
        src = er if er.any() else m
        cand = np.argwhere(src)
        # centre-most candidate, so the crop is as deep inside the region as possible
        c = cand[np.argmin(np.linalg.norm(cand - cand.mean(axis=0), axis=1))]
        native = np.round(c * scale).astype(int)
        z, y, x = [int(max(0, native[i] - [dz, dy, dx][i] // 2)) for i in range(3)]
        z = min(z, reader.shape[0] - dz)
        y = min(y, reader.shape[1] - dy)
        x = min(x, reader.shape[2] - dx)

        crop = reader.crop(z, y, x, dz, dy, dx).astype(np.uint16)
        name = f"{args.brain}_{acr}_z{z}_y{y}_x{x}"
        path = outdir / f"{name}.tif"
        tifffile.imwrite(str(path), crop, imagej=True,
                         resolution=(1.0 / vx, 1.0 / vy),
                         metadata={"spacing": vz, "unit": "um", "axes": "ZYX"})
        vol_mm3 = float(crop.size * vz * vy * vx) / 1e9
        log(f"  {acr:<12} native z{z} y{y} x{x}   {crop.shape}   "
            f"{vol_mm3 * 1e6:.0f}e-6 mm3   median {np.median(crop):.0f}")
        manifest.append({
            "region": acr, "n_atlas_ids": len(ids), "file": path.name,
            "native_origin_zyx": [z, y, x], "shape_zyx": list(crop.shape),
            "voxel_um": list(geo.voxel_um), "volume_mm3": vol_mm3,
        })

    rec = outdir / f"{args.brain}_ground_truth_manifest.json"
    rec.write_text(json.dumps({
        "script": "ground_truth_crops.py",
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "brain": args.brain,
        "transform_stages": stages,
        "warped_annotation": str(reg_dir / f"{args.brain}_warped_annotation.tif"),
        "crops": manifest,
    }, indent=2), encoding="utf-8")

    log()
    log(f"  {len(manifest)} crops -> {outdir}")
    log(f"  manifest    {rec}")
    log()
    log("  Count them in Fiji with the multi-point tool, then save the Results")
    log("  window as <crop>_counted.csv next to each crop (see the module docstring).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
