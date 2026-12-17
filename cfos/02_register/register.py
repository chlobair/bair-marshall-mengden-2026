"""
register.py - register one downsampled brain to the Allen CCFv3 with elastix.

The Allen average template (moving) is registered to the brain (fixed), so the
transform maps brain coordinates to atlas coordinates - the direction detected
cells travel. Stages: translation -> rigid -> similarity -> affine -> B-spline,
Mattes mutual information, adaptive stochastic gradient descent, centre-of-
gravity initialisation, and a bending-energy penalty on the B-spline stage.
Every run records the composed transform's scale, shear and nonlinear residual.

elastix (Klein et al. 2010; Shamonin et al. 2014) is run through itk-elastix;
atlas: Allen CCFv3 (Wang et al. 2020). The pipeline is adapted from Zimmerman
et al. 2025 (Nature 642, 700-709; github.com/cazimmerman/cta), which builds on
ClearMap (Renier et al. 2016).

Input:  processed/<brain>/downsampled/<brain>_reference_25um.tif   (downsample.py)
Output: processed/<brain>/registration/
          TransformParameters.<i>.<stage>.txt, elastix.log,
          <brain>_warped_template.tif, <brain>_brain_mask.tif,
          <brain>_registration_qc.png, <brain>_register_run.json

Usage:
    python register.py idisco_brain1
    python register.py idisco_brain1 --outdir ...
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
import atlas as _A  # noqa: E402
import paths as _P  # noqa: E402

# Plausible volume of a CLEARED mouse brain mask (~300 mm3 against ~500 mm3
# for the Allen template, from clearing shrinkage). Outside this the mask is wrong.
BRAIN_VOLUME_MM3 = (150.0, 700.0)


def log(msg=""):
    print(msg, flush=True)


def rule(t):
    log()
    log("=" * 72)
    log(t)
    log("=" * 72)


# ---------------------------------------------------------------------------
# intensity conditioning
# ---------------------------------------------------------------------------
def clip_to_interior(vol, voxel_um, frac=0.15, hi_pct=99.5):
    """Clamp the top of the range to what tissue INSIDE the brain reaches.

    Keeps bright mounting medium from dominating Otsu and the mutual
    information histogram. Only the top is clipped: the brain/background
    boundary is the strongest alignment cue. Voxels well above interior tissue
    are returned as `bright_prior` for brain_mask(), since after clipping they
    can no longer be found by intensity.
    """
    v = vol.astype(np.float32)
    finite = v[v > 0]
    bg = float(np.median(finite[finite <= np.percentile(finite, 50)]))
    mad = max(float(np.median(np.abs(finite[finite <= np.percentile(finite, 50)] - bg))) * 1.4826, 0.5)

    # centre the sampling box on the brain rather than on the array
    rough = v > bg + 5.0 * mad
    if rough.any():
        c = np.array(ndi_center_of_mass(rough))
    else:
        c = np.array(v.shape) / 2.0
    sl = tuple(slice(max(0, int(c[i] - frac * v.shape[i])),
                     min(v.shape[i], int(c[i] + frac * v.shape[i]))) for i in range(3))
    interior = v[sl]
    interior = interior[interior > bg + 5.0 * mad]
    if interior.size < 1000:
        return v, {"clipped": False}
    hi = float(np.percentile(interior, hi_pct))
    frac_clipped = float((v > hi).mean())
    bright_prior = v > 1.5 * hi
    return np.minimum(v, hi), {
        "bright_prior": bright_prior,
        "clipped": True, "clip_high": hi, "frac_clipped": frac_clipped,
        "interior_box": [[int(x.start), int(x.stop)] for x in sl],
        "background": bg,
    }


def ndi_center_of_mass(m):
    from scipy import ndimage as ndi
    return ndi.center_of_mass(m)


# ---------------------------------------------------------------------------
# brain mask
# ---------------------------------------------------------------------------
def brain_mask(vol: np.ndarray, voxel_um: float, bright_prior=None):
    """Approximate brain mask: tissue vs background, mounting medium and debris.

    Used for the brain volume, the zero-coverage check, the QC contour and the
    region the composed transform is fitted over - not by the registration
    metric. Thresholds are robust statistics of this volume, never absolute.
    """
    from scipy import ndimage as ndi
    from skimage.morphology import binary_closing, ball, remove_small_objects

    v = vol.astype(np.float32)
    finite = v[v > 0]

    # background level and spread from the LOW HALF only, so bright medium
    # cannot inflate the spread
    lo_half = finite[finite <= np.percentile(finite, 50)]
    bg = float(np.median(lo_half))
    mad = max(float(np.median(np.abs(lo_half - bg))) * 1.4826, 0.5)

    # Otsu on the intensity-clipped volume, floored at background + 3 MAD: in
    # a fusion box that is mostly background, Otsu can fall below background.
    from skimage.filters import threshold_otsu
    thr = max(float(threshold_otsu(finite)), bg + 3.0 * mad)
    rough = v > thr

    # Bright material (mounting medium) touches the brain, so remove it before
    # the connected-component step. It is found on the raw volume by the
    # caller (bright_prior); after clipping it sits at tissue level.
    t_med = float(np.median(v[rough])) if rough.any() else 0.0
    bright_cut = 3.0 * t_med
    bright = (v > bright_cut) if bright_prior is None else bright_prior.copy()
    frac_bright = float(bright.mean())
    if bright.any():
        bright = ndi.binary_dilation(bright, ball(max(1, int(round(150.0 / voxel_um)))))

    mask = rough & ~bright

    # largest connected component, then tidy
    lab, n = ndi.label(mask)
    if n == 0:
        raise ValueError("brain mask is empty; the volume may be blank")
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    mask = lab == int(sizes.argmax())

    mask = binary_closing(mask, ball(max(1, int(round(200.0 / voxel_um)))))
    mask = ndi.binary_fill_holes(mask)
    mask = remove_small_objects(mask, min_size=64)

    vol_mm3 = float(mask.sum()) * (voxel_um ** 3) / 1e9
    info = {
        "background": bg,
        "background_mad": mad,
        "tissue_median": t_med,
        "bright_cut": bright_cut,
        "frac_above_bright_cut": frac_bright,
        "mask_volume_mm3": round(vol_mm3, 1),
        "mask_fraction_of_volume": round(float(mask.mean()), 4),
    }
    return mask, info


# ---------------------------------------------------------------------------
# registration
# ---------------------------------------------------------------------------
def to_itk(arr, spacing, dtype=None):
    import itk

    a = np.ascontiguousarray(arr if dtype is None else arr.astype(dtype))
    img = itk.image_from_array(a)
    img.SetSpacing([float(spacing)] * 3)
    img.SetOrigin([0.0, 0.0, 0.0])
    return img


def _common(m, samples="4096"):
    """Settings shared by every linear stage."""
    m["ImageSampler"] = ["RandomCoordinate"]
    m["NumberOfSpatialSamples"] = [samples]
    m["NewSamplesEveryIteration"] = ["true"]
    m["Metric"] = ["AdvancedMattesMutualInformation"]
    m["NumberOfHistogramBins"] = ["64"]
    m["WriteResultImage"] = ["false"]
    return m


def parameter_object(bspline_grid_um=400.0, bending_weight=1.0,
                     bspline_samples=8192, bspline_resolutions=3,
                     linear_iterations=None, affine_iterations=1024,
                     bspline_iterations=1024, linear_resolutions=4):
    """Stage the registration: translation -> rigid -> similarity -> affine -> bspline.

    A single affine stage from a centre-of-gravity start settles in a local
    optimum that compresses one axis; each stage here hands the next a good start.
    """
    import itk

    po = itk.ParameterObject.New()

    tra = _common(po.GetDefaultParameterMap("translation"))
    _lin = str(linear_resolutions)
    _linit = str(linear_iterations if linear_iterations else 512)
    tra["NumberOfResolutions"] = [_lin]
    tra["MaximumNumberOfIterations"] = [_linit]
    # Only the first stage initialises; the rest inherit from the previous one.
    tra["AutomaticTransformInitialization"] = ["true"]
    tra["AutomaticTransformInitializationMethod"] = ["CenterOfGravity"]
    po.AddParameterMap(tra)

    rig = _common(po.GetDefaultParameterMap("rigid"))
    rig["NumberOfResolutions"] = [_lin]
    rig["MaximumNumberOfIterations"] = [_linit]
    rig["AutomaticScalesEstimation"] = ["true"]
    po.AddParameterMap(rig)

    # Similarity (rigid + one isotropic scale) finds the overall shrinkage
    # scale before the affine, which otherwise trades it for shear. itk-elastix
    # has no default "similarity" map, so build it from rigid.
    sim = _common(po.GetDefaultParameterMap("rigid"))
    sim["Transform"] = ["SimilarityTransform"]
    sim["NumberOfResolutions"] = [_lin]
    sim["MaximumNumberOfIterations"] = [_linit]
    sim["AutomaticScalesEstimation"] = ["true"]
    po.AddParameterMap(sim)

    aff = _common(po.GetDefaultParameterMap("affine"), samples="8192")
    aff["NumberOfResolutions"] = [_lin]
    aff["MaximumNumberOfIterations"] = [str(affine_iterations)]
    aff["AutomaticScalesEstimation"] = ["true"]
    po.AddParameterMap(aff)

    bsp = po.GetDefaultParameterMap("bspline")
    # Two metrics (MI + bending energy) need the multi-metric registration type.
    bsp["Registration"] = ["MultiMetricMultiResolutionRegistration"]
    bsp["NumberOfResolutions"] = [str(bspline_resolutions)]
    # GridSpacingSchedule must have exactly NumberOfResolutions entries, or
    # elastix fails with "Invalid GridSpacingSchedule" (after the linear stages).
    bsp["GridSpacingSchedule"] = [f"{2.0 ** k:.1f}"
                                  for k in range(bspline_resolutions - 1, -1, -1)]
    bsp["MaximumNumberOfIterations"] = [str(bspline_iterations)]
    bsp["Metric"] = ["AdvancedMattesMutualInformation", "TransformBendingEnergyPenalty"]
    bsp["Metric0Weight"] = ["1.0"]
    bsp["Metric1Weight"] = [str(bending_weight)]
    bsp["ImageSampler"] = ["RandomCoordinate"]
    bsp["NumberOfSpatialSamples"] = [str(bspline_samples)]
    bsp["NewSamplesEveryIteration"] = ["true"]
    bsp["NumberOfHistogramBins"] = ["64"]
    bsp["FinalGridSpacingInPhysicalUnits"] = [str(bspline_grid_um)] * 3
    # The final map must write a result image, or elastix_registration_method
    # returns None and there is no warped template.
    bsp["WriteResultImage"] = ["true"]
    bsp["ResultImagePixelType"] = ["float"]
    po.AddParameterMap(bsp)
    return po


def read_affine(tp, index=0):
    p = np.array([float(v) for v in tp.GetParameter(index, "TransformParameters")])
    c = np.array([float(v) for v in tp.GetParameter(index, "CenterOfRotationPoint")])
    return p[:9].reshape(3, 3), p[9:12], c


def register(brain, atlas, spacing, bspline_grid_um, log_dir=None,
             bending_weight=1.0, bspline_samples=8192,
             bspline_resolutions=3, linear_iterations=None,
             affine_iterations=1024, bspline_iterations=1024,
             linear_resolutions=4):
    """Register atlas (moving) into brain (fixed).

    elastix finds T with moving(T(x)) ~ fixed(x), so T maps brain coordinates
    to atlas coordinates; the returned image is the atlas in brain space.
    """
    import itk

    # The fixed image is deliberately NOT masked: masking removes the
    # brain/background boundary, the strongest cue given that
    # autofluorescence and the template have nearly inverted internal contrast,
    # and it collapsed the DV scale. The mounting medium has no counterpart in
    # the atlas and does not need masking for registration.
    f = to_itk(brain, spacing, np.float32)
    m = to_itk(atlas, spacing, np.float32)

    def cog(a):
        tot = float(a.sum())
        if tot <= 0:
            return np.zeros(3)
        idx = [np.arange(n) for n in a.shape]
        return np.array([float((a.sum(axis=tuple(j for j in range(3) if j != i)) * idx[i]).sum() / tot)
                         for i in range(3)]) * spacing

    cf, cm = cog(brain), cog(atlas)
    log(f"    centre of gravity  brain {np.round(cf, 0)} um")
    log(f"                       atlas {np.round(cm, 0)} um")
    log(f"                       offset {np.round(cf - cm, 0)} um")

    t0 = time.time()
    result, tp = itk.elastix_registration_method(
        f, m,
        parameter_object=parameter_object(
            bspline_grid_um, bending_weight, bspline_samples,
            bspline_resolutions, linear_iterations, affine_iterations,
            bspline_iterations, linear_resolutions),
        log_to_console=False,
        log_to_file=log_dir is not None,
        output_directory="" if log_dir is None else str(log_dir),
    )
    return result, tp, time.time() - t0


def affine_map_index(tp):
    """Index of the affine stage in the result."""
    for i in range(tp.GetNumberOfParameterMaps()):
        if "AffineTransform" in tp.GetParameter(i, "Transform"):
            return i
    raise ValueError("no AffineTransform stage found in the result")


def diagnose_affine(tp):
    A, t, c = read_affine(tp, affine_map_index(tp))
    det = float(np.linalg.det(A))
    sv = np.linalg.svd(A, compute_uv=False)
    shear = float(np.max(np.abs(A - np.diag(np.diag(A)))))

    log("    matrix (ITK x,y,z = ML,DV,AP):")
    for row in A:
        log("      " + "  ".join(f"{x:+8.4f}" for x in row))
    log(f"    per-axis scale   ML {A[0, 0]:.4f}  DV {A[1, 1]:.4f}  AP {A[2, 2]:.4f}")
    log(f"    determinant      {det:+.5f}")
    log(f"    singular values  {np.round(sv, 4)}")
    log(f"    max off-diagonal {shear:.4f}")
    log(f"    translation um   {np.round(t, 1)}")

    problems = []
    if det <= 0:
        problems.append(
            "NEGATIVE DETERMINANT - elastix had to flip the brain, which means "
            "the orientation code is wrong. Check SAMPLE_ORIENTATION in geometry.py."
        )
    # Expected scale is NOT 1: cleared tissue is ~12% smaller per axis than the
    # Allen template, so per-axis scales of about 1.10-1.25 are expected.
    if float(sv.max()) > 1.40 or float(sv.min()) < 1.00:
        problems.append(
            f"SCALES OUTSIDE THE EXPECTED SHRINKAGE RANGE ({sv.min():.2f}-{sv.max():.2f}; "
            "expect roughly 1.10-1.25 for cleared tissue against the Allen template). "
            "Suspect the voxel size, or the mask letting non-brain into the metric."
        )
    if float(sv.max()) / float(sv.min()) > 1.25:
        problems.append(
            f"ANISOTROPIC SCALING (max/min = {sv.max() / sv.min():.2f}) - shrinkage should be "
            "roughly uniform, so a large spread between axes points at a wrong voxel "
            "size on one axis, usually z."
        )
    if shear > 0.15:
        problems.append(f"LARGE SHEAR ({shear:.2f}) - suspect a bad initialisation.")

    return {
        "determinant": det,
        "singular_values": [float(x) for x in sv],
        "max_off_diagonal": shear,
        "translation_um": [float(x) for x in t],
        "problems": problems,
    }


# ---------------------------------------------------------------------------
def diagnose_total_transform(tp, fixed_img, mask, spacing):
    """Measure the COMPOSED transform, not one stage of it.

    Staged parameters are relative to the previous stage, so the affine map
    alone is only a residual. Instead, sample the deformation field over the
    brain and least-squares fit a global affine; the fit residual is the
    nonlinear (B-spline) part.
    """
    from scipy.ndimage import map_coordinates

    from transform_points import deformation_field
    field = deformation_field(tp, fixed_img)

    idx = np.argwhere(mask)
    if len(idx) > 60000:
        idx = idx[np.random.default_rng(0).choice(len(idx), 60000, replace=False)]
    coords = idx.T.astype(float)
    disp_itk = np.stack([map_coordinates(field[..., k], coords, order=1, mode="nearest")
                         for k in range(3)], axis=1)
    src = idx * spacing                      # brain space, um
    dst = src + disp_itk[:, ::-1]            # ITK (x,y,z) -> numpy (a0,a1,a2)

    # least squares for [A | t] mapping src -> dst
    X = np.hstack([src, np.ones((len(src), 1))])
    sol, *_ = np.linalg.lstsq(X, dst, rcond=None)
    A = sol[:3].T
    t = sol[3]
    resid = np.linalg.norm(dst - X @ sol, axis=1)

    det = float(np.linalg.det(A))
    sv = np.linalg.svd(A, compute_uv=False)
    shear = float(np.max(np.abs(A - np.diag(np.diag(A)))))

    log("    composed transform (brain -> atlas), fitted over the brain:")
    log(f"      per-axis scale  AP {A[0, 0]:.4f}  DV {A[1, 1]:.4f}  ML {A[2, 2]:.4f}")
    log(f"      determinant     {det:+.5f}")
    log(f"      singular values {np.round(sv, 4)}")
    log(f"      max off-diag    {shear:.4f}")
    log(f"      nonlinear part  median {np.median(resid):.0f} um, p95 {np.percentile(resid, 95):.0f} um")

    # Problems are structural (the result is invalid) and fail the run.
    # Observations compare against loose bounds for a cleared mouse brain;
    # they are reported but do not fail the run.
    p95 = float(np.percentile(resid, 95))
    problems, observations = [], []
    if det <= 0:
        problems.append("NEGATIVE DETERMINANT - a flip was needed, so the orientation "
                        "is wrong. Check SAMPLE_ORIENTATION in geometry.py.")
    if not np.isfinite(det) or not np.isfinite(shear):
        problems.append("NON-FINITE TRANSFORM - the fit did not converge.")

    if not (1.05 <= det <= 2.2):
        observations.append(
            f"volume ratio {det:.2f} outside 1.05-2.2. "
            "Cleared tissue is smaller than the template so this belongs well "
            "above 1; suspect the voxel size.")
    if shear > 0.60:
        observations.append(
            f"shear {shear:.2f} above 0.60.")
    if p95 > 800:
        observations.append(
            f"nonlinear p95 {p95:.0f} um above 800 - the B-spline may be "
            "compensating for a poor linear fit rather than refining a good one.")

    return {"determinant": det, "singular_values": [float(x) for x in sv],
            "per_axis_scale": [float(A[i, i]) for i in range(3)],
            "max_off_diagonal": shear, "translation_um": [float(x) for x in t],
            "nonlinear_residual_um": {"median": float(np.median(resid)),
                                      "p95": p95},
            "problems": problems,
            "observations": observations}


def qc_figure(brain, mask, warped, out_path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = ["AP", "DV", "ML"]
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    for i in range(3):
        k = brain.shape[i] // 2
        b = np.take(brain, k, axis=i).astype(float)
        w = np.take(warped, k, axis=i).astype(float)
        mk = np.take(mask, k, axis=i)

        ax = axes[0, i]
        lo, hi = np.percentile(b[b > 0], [2, 99]) if (b > 0).any() else (0, 1)
        ax.imshow(np.clip(b, lo, hi), cmap="gray")
        ax.contour(mk.astype(float), levels=[0.5], colors="yellow", linewidths=0.8)
        ax.set_title(f"brain + mask, mid-{names[i]}", fontsize=10)
        ax.axis("off")

        ax = axes[1, i]
        rgb = np.zeros(b.shape + (3,))
        bn = np.clip((b - lo) / max(hi - lo, 1e-6), 0, 1)
        wl, wh = np.percentile(w[w > 0], [2, 99]) if (w > 0).any() else (0, 1)
        wn = np.clip((w - wl) / max(wh - wl, 1e-6), 0, 1)
        rgb[..., 0] = bn
        rgb[..., 2] = bn
        rgb[..., 1] = wn
        ax.imshow(rgb)
        ax.set_title(f"magenta = brain, green = warped atlas, mid-{names[i]}", fontsize=10)
        ax.axis("off")

    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.savefig(out_path, dpi=95, bbox_inches="tight")
    plt.close()


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("brain")
    ap.add_argument("--target-um", type=float, default=G.ATLAS_RESOLUTION_UM)
    ap.add_argument("--bspline-grid-um", type=float, default=400.0)
    ap.add_argument("--bending-weight", type=float, default=1.0,
                    help="weight on TransformBendingEnergyPenalty relative to "
                         "Mattes MI (Metric0Weight is 1.0)")
    ap.add_argument("--bspline-samples", type=int, default=8192,
                    help="metric samples per iteration in the bspline stage")
    ap.add_argument("--bspline-resolutions", type=int, default=3,
                    help="B-spline pyramid depth")
    ap.add_argument("--linear-resolutions", type=int, default=4,
                    help="pyramid depth for translation/rigid/similarity/affine")
    ap.add_argument("--linear-iterations", type=int, default=None,
                    help="iterations for translation/rigid/similarity "
                         "(default 512)")
    ap.add_argument("--affine-iterations", type=int, default=1024)
    ap.add_argument("--bspline-iterations", type=int, default=1024)
    ap.add_argument("--input", default=None)
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()

    import itk

    src = Path(args.input) if args.input else _P.downsampled(
        args.brain, "reference", args.target_um)
    outdir = Path(args.outdir) if args.outdir else _P.register_dir(args.brain)
    outdir.mkdir(parents=True, exist_ok=True)

    if not src.exists():
        raise FileNotFoundError(f"No downsampled volume at {src}\nRun downsample.py first.")

    geo = G.load_brain(args.brain)

    rule(f"register   {args.brain}")
    log(f"  input        {src}")
    log(f"  atlas        {_A.NAME}")
    log(f"  orientation  sample {geo.orientation} -> atlas {G.ATLAS_ORIENTATION}"
        + ("   [PER-BRAIN OVERRIDE]" if geo.orientation != G.SAMPLE_ORIENTATION else ""))

    brain = tifffile.imread(str(src)).astype(np.float32)
    log(f"  loaded       {brain.shape}")

    perm, flips = G.reorient_transform(geo.orientation, G.ATLAS_ORIENTATION)
    brain = G.reorient(brain, geo.orientation, G.ATLAS_ORIENTATION)
    log(f"  reoriented   permutation {perm}, flips {flips} -> {brain.shape}")

    brain, clipinfo = clip_to_interior(brain, args.target_um)
    bright_prior = clipinfo.pop("bright_prior", None)
    if clipinfo.get("clipped"):
        log(f"  intensity    clipped above {clipinfo['clip_high']:.0f} "
            f"({clipinfo['frac_clipped'] * 100:.3f}% of voxels), background "
            f"{clipinfo['background']:.0f}")

    atlas = np.ascontiguousarray(_A.template().astype(np.float32))
    log(f"  atlas shape  {atlas.shape}")

    rule("brain mask")
    mask, minfo = brain_mask(brain, args.target_um, bright_prior=bright_prior)
    for k, v in minfo.items():
        log(f"    {k:26s} {v}")
    lo, hi = BRAIN_VOLUME_MM3
    if not (lo <= minfo["mask_volume_mm3"] <= hi):
        raise ValueError(
            f"{args.brain}: brain mask is {minfo['mask_volume_mm3']} mm3, outside the "
            f"plausible range {lo}-{hi} mm3 for a mouse brain. The mask is wrong; "
            "registering against it would not be meaningful. Inspect the QC image."
        )
    log("    -> plausible for a cleared mouse brain")
    log("    NOTE: this mask is approximate and is used for the zero-coverage check,")
    log("    the QC contour and the region the transform is fitted over. The")
    log("    authoritative shrinkage estimate is the composed determinant below")
    log("    (atlas 506 mm3 / det), which does not depend on the mask at all.")

    # Zeros inside the brain mean the fusion left a coverage gap over tissue.
    # Measured on the plain threshold: the closed, hole-filled mask bridges
    # empty space and would report gaps that are not there.
    from skimage.filters import threshold_otsu as _otsu
    _raw = brain > _otsu(brain[brain > 0])
    zeros_in_mask = int(((brain <= 0) & _raw).sum())
    log(f"    zero-coverage voxels inside the mask: {zeros_in_mask}"
        + ("  (none - the uncovered corners are all outside the brain)" if zeros_in_mask == 0
           else "  <-- REAL COVERAGE GAP OVER TISSUE"))

    rule("registration")
    result, tp, elapsed = register(brain, atlas, args.target_um,
                                   args.bspline_grid_um, log_dir=outdir,
                                   bending_weight=args.bending_weight,
                                   bspline_samples=args.bspline_samples,
                                   bspline_resolutions=args.bspline_resolutions,
                                   linear_iterations=args.linear_iterations,
                                   affine_iterations=args.affine_iterations,
                                   bspline_iterations=args.bspline_iterations,
                                   linear_resolutions=args.linear_resolutions)
    log(f"  elastix finished in {elapsed / 60:.1f} min")
    log()
    log("  affine stage only (residual after the earlier stages):")
    diagnose_affine(tp)
    log()
    diag = diagnose_total_transform(tp, to_itk(brain, args.target_um, np.float32),
                                    mask, args.target_um)

    warped = itk.array_from_image(result).astype(np.float32)

    tifffile.imwrite(str(outdir / f"{args.brain}_warped_template.tif"),
                     np.clip(warped, 0, 65535).astype(np.uint16))
    tifffile.imwrite(str(outdir / f"{args.brain}_brain_mask.tif"),
                     mask.astype(np.uint8))
    # Clear stale transform files so a glob never mixes two runs.
    for old in outdir.glob("TransformParameters.*.txt"):
        old.unlink()
    names = []
    for i in range(tp.GetNumberOfParameterMaps()):
        kind = tp.GetParameter(i, "Transform")[0].replace("Transform", "").lower()
        names.append(str(outdir / f"TransformParameters.{i}.{kind}.txt"))
    tp.WriteParameterFiles(tp.GetParameterMaps(), names)

    fig = outdir / f"{args.brain}_registration_qc.png"
    qc_figure(brain, mask, warped, fig,
              f"{args.brain} - registration QC   "
              f"det {diag['determinant']:+.3f}, scales "
              f"{min(diag['singular_values']):.2f}-{max(diag['singular_values']):.2f}")

    record = {
        "script": "register.py",
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": platform.node(),
        "itk_version": itk.__version__,
        "brain": args.brain,
        "input": str(src),
        "atlas": _A.NAME,
        "sample_orientation": geo.orientation,
        "atlas_orientation": G.ATLAS_ORIENTATION,
        "reorient_permutation": list(perm),
        "reorient_flips": list(flips),
        "target_um": args.target_um,
        "bspline_grid_um": args.bspline_grid_um,
        "bending_weight": args.bending_weight,
        "bspline_samples": args.bspline_samples,
        "bspline_resolutions": args.bspline_resolutions,
        "mask": minfo,
        "intensity_clip": clipinfo,
        "zero_coverage_voxels_in_mask": zeros_in_mask,
        "transform_diagnostics": diag,
        "elapsed_s": round(elapsed, 1),
        "geometry": geo.as_record(),
        "outputs": {"qc_figure": str(fig), "warped_template": str(
            outdir / f"{args.brain}_warped_template.tif")},
    }
    (outdir / f"{args.brain}_register_run.json").write_text(
        json.dumps(record, indent=2), encoding="utf-8")

    rule("SUMMARY")
    for p in diag.get("problems") or []:
        log(f"  PROBLEM: {p}")
    for o in diag.get("observations") or []:
        log(f"  note: {o}")
    if not diag.get("problems"):
        log(f"  structurally sound: determinant {diag['determinant']:+.3f}, "
            f"shear {diag['max_off_diagonal']:.3f}, "
            f"nonlinear p95 {diag['nonlinear_residual_um']['p95']:.0f} um")
    log(f"  QC figure    {fig}")
    log(f"  run record   {outdir / f'{args.brain}_register_run.json'}")
    # Only a structural problem is a failure; quality observations are not.
    return 1 if diag["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
