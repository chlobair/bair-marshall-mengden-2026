"""
score_ground_truth.py - precision and recall of detection against hand counts, per threshold.

For each hand-counted crop (made by ground_truth_crops.py), detection is run on
the crop at each threshold k and matched one-to-one to the hand clicks, giving
precision, recall and F1 per region and k, used to choose the detection
threshold. Detection here (detect() below) uses the same steps as detect.py -
ClearMap's background removal, difference of Gaussians, local maxima and
watershed size filter (Renier et al. 2016 Cell; Kirst et al. 2020 Cell) - run
on the whole crop with the threshold applied directly and the parameters in
DEFAULTS.

Input:  qc/detect/ground_truth/<brain>/: the crops, their manifest, and a
        Fiji Results export per crop (<crop>_counted.csv or .txt) with X, Y
        and Slice columns (Analyze > Set Measurements > Centroid and Stack
        position; Analyze > Measure; Results > File > Save As).
Output: qc/detect/<brain>_ground_truth_scores.json

Usage:
    python score_ground_truth.py idisco_brain1
    python score_ground_truth.py idisco_brain1 --tolerance-lateral-um 5
"""

from __future__ import annotations

import argparse
import csv as _csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths as P  # noqa: E402

SUFFIXES = ["_counted.csv", "_reviewed.csv", "_counted.txt", "_reviewed.txt"]

# Detection parameters for scoring, all physical.
DEFAULTS = dict(
    cell_diameter_um=9.0,
    cell_axial_um=25.0,          # PSF-broadened axial extent, not the nucleus
    background_disk_um=30.0,
    threshold_k=5.0,             # multiples of the noise (MAD) of the filtered crop
    min_area_um2=20.0,           # lateral area, in the maximum's own plane
    max_area_um2=400.0,
)


def log(m=""):
    print(m, flush=True)


def sigmas_for(diameter_um, axial_um, voxel_um):
    """DoG sigmas in voxels: matched LoG scale d / (2*sqrt(3)) per axis, sigma2 = 1.6 * sigma1."""
    vz, vy, vx = voxel_um
    s_lat = diameter_um / (2.0 * np.sqrt(3.0))
    s_ax = axial_um / (2.0 * np.sqrt(3.0))
    sigma1 = np.array([s_ax / vz, s_lat / vy, s_lat / vx])
    return sigma1, sigma1 * 1.6


def detect(crop, voxel_um, params):
    """Background removal -> DoG -> local maxima -> size filter."""
    from scipy import ndimage as ndi
    from skimage.feature import peak_local_max
    from skimage.morphology import disk, white_tophat

    vz, vy, vx = voxel_um
    s = crop.astype(np.float32)

    # 1. background removal, 2D per plane
    r = max(1, int(round(params["background_disk_um"] / (2.0 * vy))))
    se = disk(r)
    bgless = np.empty_like(s)
    for k in range(s.shape[0]):
        bgless[k] = white_tophat(s[k], footprint=se)

    # 2. difference of Gaussians, anisotropic to match the observed object
    sig1, sig2 = sigmas_for(params["cell_diameter_um"], params["cell_axial_um"], voxel_um)
    dog = ndi.gaussian_filter(bgless, sig1) - ndi.gaussian_filter(bgless, sig2)

    # 3. threshold relative to the noise of the filtered image
    med = float(np.median(dog))
    mad = max(float(np.median(np.abs(dog - med))) * 1.4826, 1e-6)
    thr = med + params["threshold_k"] * mad

    # 4. local maxima, separated by at least one cell diameter
    min_dist = max(1, int(round(params["cell_diameter_um"] / (2.0 * vy))))
    coords = peak_local_max(dog, threshold_abs=thr, min_distance=min_dist,
                            exclude_border=False)
    if len(coords) == 0:
        return np.empty((0, 3)), dict(n=0, threshold=thr, noise=mad, sigma1=sig1.tolist())

    # 5. watershed-split the thresholded mask from the maxima, so touching cells
    #    are not merged before the size filter; area is measured laterally, in
    #    the plane of each maximum.
    from skimage.segmentation import watershed

    markers = np.zeros(dog.shape, dtype=np.int32)
    markers[coords[:, 0], coords[:, 1], coords[:, 2]] = np.arange(1, len(coords) + 1)
    ws = watershed(-dog, markers, mask=dog > thr)

    px_um2 = vy * vx
    keep, areas, peaks = [], [], []
    for i, c in enumerate(coords, start=1):
        plane = ws[c[0]]
        a = float((plane == i).sum()) * px_um2
        if params["min_area_um2"] <= a <= params["max_area_um2"]:
            keep.append(c)
            areas.append(a)
            peaks.append(float(s[c[0], c[1], c[2]]))

    keep = np.array(keep) if keep else np.empty((0, 3))
    return keep, dict(n=len(keep), n_before_size_filter=len(coords),
                      threshold=float(thr), noise=float(mad),
                      sigma1_vox=sig1.tolist(), sigma2_vox=sig2.tolist(),
                      background_disk_vox=int(r), min_distance_vox=int(min_dist),
                      median_area_um2=float(np.median(areas)) if areas else 0.0,
                      median_peak=float(np.median(peaks)) if peaks else 0.0)


def read_points(path, voxel_um=None, shape=None, dedup_um=4.0):
    """Read a Fiji Results export (X, Y and a slice column) as (z, y, x) voxel indices.

    A file without a slice column is rejected rather than assumed to be plane 1.
    """
    # Fiji writes tab-separated for .txt and comma-separated for .csv
    raw = open(path, newline="", encoding="utf-8-sig").read()
    lines = raw.splitlines()
    header = lines[0] if lines else ""
    delim = chr(9) if header.count(chr(9)) >= header.count(",") else ","
    rows = list(_csv.DictReader(lines, delimiter=delim))
    if not rows:
        raise SystemExit(f"{path}: no rows")
    cols = {c.lower().strip(): c for c in rows[0].keys()}
    xk = cols.get("x") or cols.get("xm")
    yk = cols.get("y") or cols.get("ym")
    zk = cols.get("slice") or cols.get("z") or cols.get("frame") or cols.get("ch")
    if not (xk and yk):
        raise SystemExit(f"{path}: no X/Y columns, found {list(rows[0].keys())}")
    if not zk:
        raise SystemExit(
            f"{path}: no slice column, found {list(rows[0].keys())}.\n"
            "  Re-export with Analyze > Set Measurements... > Stack position ticked,\n"
            "  then Analyze > Measure and save the Results window.")
    pts = np.array([[float(r[zk]) - 1.0, float(r[yk]), float(r[xk])] for r in rows])

    # The crops carry calibration, so Fiji reports X/Y in microns unless set to
    # pixels; coordinates beyond the pixel frame cannot be pixel indices.
    if shape is not None and voxel_um is not None and len(pts):
        vy, vx = float(voxel_um[1]), float(voxel_um[2])
        if pts[:, 1].max() > shape[1] - 1 or pts[:, 2].max() > shape[2] - 1:
            log(f"    coordinates exceed the {shape[2]}x{shape[1]} px frame -> "
                f"calibrated microns, converting to voxels")
            pts[:, 1] /= vy
            pts[:, 2] /= vx

    # Drop double-clicks: two clicks closer than dedup_um cannot be two cells.
    if voxel_um is not None and len(pts) > 1:
        from scipy.spatial import cKDTree
        sc = np.asarray(voxel_um, float)
        keep, seen = [], cKDTree(pts * sc)
        taken = set()
        for i in range(len(pts)):
            if i in taken:
                continue
            keep.append(i)
            for j in seen.query_ball_point(pts[i] * sc, dedup_um):
                if j != i:
                    taken.add(j)
        if len(keep) < len(pts):
            log(f"    deduplicated {len(pts) - len(keep)} click(s) within {dedup_um} um")
        pts = pts[keep]
    return pts


def match(truth, found, voxel_um, tol_lat_um, tol_ax_um):
    """One-to-one nearest-neighbour matching within an anisotropic tolerance.

    Loose axially: the PSF-broadened nucleus spans 25-36 um in z, so its
    brightest plane is ambiguous by a plane or two, for a counter and the filter alike.
    """
    from scipy.spatial import cKDTree

    if len(truth) == 0 or len(found) == 0:
        return 0, len(found), len(truth)
    vox = np.asarray(voxel_um, float)
    # scale each axis by its own tolerance, then a unit-radius query is the
    # anisotropic ellipsoid we want
    sc = vox / np.array([tol_ax_um, tol_lat_um, tol_lat_um])
    tree = cKDTree(truth * sc)
    pairs = tree.query_ball_point(found * sc, r=1.0)
    order = []
    for i, cands in enumerate(pairs):
        for j in cands:
            d = np.linalg.norm((found[i] - truth[j]) * sc)
            order.append((d, i, j))
    order.sort()
    used_t, used_f, tp = set(), set(), 0
    for d, i, j in order:
        if i in used_f or j in used_t:
            continue
        used_f.add(i)
        used_t.add(j)
        tp += 1
    return tp, len(found) - tp, len(truth) - tp


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("brain")
    ap.add_argument("--tolerance-lateral-um", type=float, default=5.0,
                    help="about half a nucleus laterally, where sampling is good")
    ap.add_argument("--tolerance-axial-um", type=float, default=15.0,
                    help="about half the PSF-broadened axial extent; one z-plane of "
                         "disagreement is expected and must not count as a miss")
    ap.add_argument("--threshold-k", type=float, nargs="+",
                    default=[3, 4, 5, 6, 7, 8, 9, 10])
    ap.add_argument("--gt-dir", default=None)
    ap.add_argument("--out", default=None,
                    help="output JSON (default qc/detect/<brain>_ground_truth_scores.json)")
    args = ap.parse_args()

    gt = Path(args.gt_dir) if args.gt_dir else P.ground_truth_dir(args.brain)
    man = json.loads((gt / f"{args.brain}_ground_truth_manifest.json")
                     .read_text(encoding="utf-8"))

    log("=" * 84)
    log(f"score against hand counts   {args.brain}   "
        f"tolerance {args.tolerance_lateral_um} um lateral / "
        f"{args.tolerance_axial_um} um axial")
    log("=" * 84)

    all_rows, scored = [], []
    for c in man["crops"]:
        stem = Path(c["file"]).stem
        # look for the count beside the crop and in the two directories above it
        hits = [p for sfx in SUFFIXES
                for d in (gt, gt.parent, gt.parent.parent)
                for p in [d / f"{stem}{sfx}"] if p.exists()]
        if not hits:
            log(f"  {c['region']:<12} no hand count yet "
                f"(expected {stem}_counted.csv)")
            continue
        crop = tifffile.imread(str(gt / c['file'])).astype(np.float32)
        truth = read_points(hits[0], voxel_um=tuple(c['voxel_um']), shape=crop.shape)
        vox = tuple(c["voxel_um"])
        vol = c["volume_mm3"]
        log()
        log(f"  {c['region']}   {len(truth)} hand-counted   "
            f"({len(truth) / vol:,.0f}/mm3)   <- {hits[0].name}")
        log(f"    {'k':>4}{'found':>8}{'TP':>7}{'FP':>7}{'FN':>7}"
            f"{'precision':>11}{'recall':>9}{'F1':>8}{'per mm3':>11}")
        best = None
        for k in args.threshold_k:
            p = dict(DEFAULTS)
            p["threshold_k"] = k
            pts, _ = detect(crop, vox, p)
            tp, fp, fn = match(truth, pts, vox, args.tolerance_lateral_um,
                               args.tolerance_axial_um)
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            f1 = 2 * prec * rec / max(prec + rec, 1e-9)
            log(f"    {k:>4.0f}{len(pts):>8}{tp:>7}{fp:>7}{fn:>7}"
                f"{prec:>10.1%}{rec:>9.1%}{f1:>8.3f}{len(pts) / vol:>11,.0f}")
            all_rows.append(dict(region=c["region"], k=float(k), found=int(len(pts)),
                                 tp=tp, fp=fp, fn=fn, precision=prec, recall=rec, f1=f1))
            if best is None or f1 > best[1]:
                best = (k, f1)
        scored.append(c["region"])
        log(f"    best F1 at k={best[0]:.0f} ({best[1]:.3f}) for this region")

    if len(scored) > 1:
        log()
        log("=" * 84)
        log("ACROSS REGIONS - one k has to serve all of them")
        log("=" * 84)
        log(f"  {'k':>4}" + "".join(f"{r[:10]:>22}" for r in scored) + f"{'mean F1':>10}")
        for k in args.threshold_k:
            cells, f1s = "", []
            for r in scored:
                row = next(x for x in all_rows if x["region"] == r and x["k"] == k)
                cells += f"{row['precision']:>10.0%}/{row['recall']:<11.0%}"
                f1s.append(row["f1"])
            log(f"  {k:>4.0f}" + cells + f"{np.mean(f1s):>10.3f}")
        log("  (precision/recall per region)")
        best_k = max(args.threshold_k,
                     key=lambda k: np.mean([x["f1"] for x in all_rows if x["k"] == k]))
        log()
        log(f"  BEST MEAN F1 AT k={best_k:.0f}")
        log("  Check the per-region rows as well: a k that is adequate in every region")
        log("  is preferable to one with the best mean but poor in one region.")
    elif scored:
        log()
        log(f"  Only {scored[0]} is counted; a k chosen on one region may not hold in others.")

    out = Path(args.out) if args.out else \
        P.QC / "detect" / f"{args.brain}_ground_truth_scores.json"
    out.write_text(json.dumps({
        "script": "score_ground_truth.py",
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "brain": args.brain, "tolerance_lateral_um": args.tolerance_lateral_um,
        "tolerance_axial_um": args.tolerance_axial_um,
        "parameters_um": dict(DEFAULTS), "regions_scored": scored,
        "rows": all_rows,
    }, indent=2), encoding="utf-8")
    log()
    log(f"  written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
