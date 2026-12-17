"""
correction.py - landmark correction of a registration, as a displacement field
added to the one elastix produced.

register.py gives T: brain -> atlas as a displacement field on the brain grid,

    T(x) = x + D(x)                    x in brain microns, T(x) in atlas microns

and every consumer reads that field (transform_points.field_for), so a
correction is one more displacement added to the same array, D'(x) = D(x) +
delta(x), with no re-registration or inversion.

A landmark is a point pair: p where an atlas boundary currently sits on the
brain, q where it belongs. The corrected map must satisfy T'(q) = a, with
a = T(p) resolved once on the transform the marks were made on and stored, so
delta is fitted to the residuals r = a - T(q) at the points q. This is the
point-pair model of BigWarp (Bogovic et al. 2016). delta is a Gaussian
radial-basis (kernel ridge) interpolant with an anisotropic length scale
(AP, DV, ML), so it decays to zero away from the landmarks and leaves the rest
of the registration untouched.

The registration itself already folds slightly inside the brain, so apply()
compares folding against that baseline and refuses only a correction that
makes it worse.

Landmarks are stored per brain as JSON (processed/<brain>/registration/
<brain>_manual_landmarks.json) with an append-only history and backups of
previous versions; only a record marked "committed" is used downstream.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SCHEMA = 1

# (AP, DV, ML). AP is longer because landmarks are placed densely within
# coronal planes and sparsely across them. A ridge of 0.05 or more smooths
# rather than interpolates; smaller values oscillate between landmarks and
# fold the map. The stored per-brain values are what downstream uses.
DEFAULT_SIGMA_UM = (1600.0, 700.0, 700.0)
DEFAULT_RIDGE = 0.05


# ---------------------------------------------------------------------------
# storage
# ---------------------------------------------------------------------------
def landmarks_path(reg_dir: Path, brain: str) -> Path:
    return Path(reg_dir) / f"{brain}_manual_landmarks.json"


def load_landmarks(reg_dir: Path, brain: str) -> dict | None:
    p = landmarks_path(reg_dir, brain)
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    if d.get("schema") != SCHEMA:
        raise ValueError(f"{p} has schema {d.get('schema')}, expected {SCHEMA}")
    return d


def new_record(brain: str, reg_dir, atlas_dir, blind: bool) -> dict:
    return {
        "schema": SCHEMA,
        "brain": brain,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "reg_dir": str(reg_dir),
        "atlas_dir": str(atlas_dir) if atlas_dir else None,
        "blind": bool(blind),
        "sigma_um": DEFAULT_SIGMA_UM,
        "ridge": DEFAULT_RIDGE,
        "committed": False,
        "landmarks": [],
        "history": [],
    }


LANDMARK_BACKUPS_KEPT = 50     # per brain; ~80 KB each


def save_landmarks(reg_dir: Path, brain: str, rec: dict, note: str = "") -> Path:
    """Write the record, keeping a backup of the previous file in
    landmark_history/ and merging the history already on disk, so repeated
    saves from one editor session do not drop entries."""
    p = landmarks_path(reg_dir, brain)
    prior = []
    prior_n = None
    if p.exists():
        try:
            old = json.loads(p.read_text(encoding="utf-8"))
            prior = old.get("history", [])
            prior_n = len(old.get("landmarks", []))
        except Exception:
            prior = []
        bdir = p.parent / "landmark_history"
        bdir.mkdir(exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        (bdir / f"{p.stem}_{stamp}.json").write_bytes(p.read_bytes())
        for stale in sorted(bdir.glob(f"{p.stem}_*.json"))[:-LANDMARK_BACKUPS_KEPT]:
            stale.unlink()
    new_n = len(rec.get("landmarks", []))
    if prior_n is not None and new_n < prior_n:
        print(f"\n  WARNING: this save has FEWER landmarks than the file it "
              f"replaces ({prior_n} -> {new_n}). If that was not deliberate, "
              f"the previous version is in {p.parent / 'landmark_history'}\n")
    seen = {(h.get("when"), h.get("note")) for h in prior}
    merged = list(prior)
    for h in rec.get("history", []):
        if (h.get("when"), h.get("note")) not in seen:
            merged.append(h)
            seen.add((h.get("when"), h.get("note")))

    rec = dict(rec)
    rec["history"] = merged + [{
        "when": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_landmarks": len(rec.get("landmarks", [])),
        "blind": rec.get("blind"),
        "sigma_um": rec.get("sigma_um"),
        "ridge": rec.get("ridge"),
        "note": note,
    }]
    rec["modified"] = rec["history"][-1]["when"]
    p.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return p


def pairs_from(rec: dict, include_disabled: bool = False
               ) -> tuple[np.ndarray, np.ndarray]:
    """(atlas_here, should_be) as brain-grid voxel coordinates, (N, 3) each.

    Landmarks flagged as outliers ("disabled") are excluded unless
    include_disabled, which the editor uses to show every point.
    """
    lm = list(rec.get("landmarks", []))
    if not include_disabled:
        lm = [l for l in lm if not l.get("disabled")]
    if not lm:
        return np.zeros((0, 3)), np.zeros((0, 3))
    p = np.array([l["atlas_here_vox"] for l in lm], dtype=np.float64)
    q = np.array([l["should_be_vox"] for l in lm], dtype=np.float64)
    return p, q


# ---------------------------------------------------------------------------
# the correction field
# ---------------------------------------------------------------------------
def sample_field(field: np.ndarray, pts_vox: np.ndarray) -> np.ndarray:
    """D sampled at brain voxel coordinates, returned in numpy axis order (um).

    field is numpy-ordered spatially, but its vector components are in ITK
    (x, y, z) order, hence the reversal.
    """
    from scipy.ndimage import map_coordinates
    coords = np.asarray(pts_vox, dtype=np.float64).T
    d_itk = np.stack([map_coordinates(field[..., k], coords, order=1, mode="nearest")
                      for k in range(3)], axis=1)
    return d_itk[:, ::-1]


def targets_from(rec) -> np.ndarray | None:
    """The fixed ATLAS coordinate (um) each enabled landmark points at, if
    recorded. A stored target makes the landmark independent of the base
    transform being corrected."""
    lm = [l for l in rec.get("landmarks", []) if not l.get("disabled")]
    if not lm or any("target_atlas_um" not in l for l in lm):
        return None
    return np.array([l["target_atlas_um"] for l in lm], dtype=np.float64)


def resolve_targets(field, p_vox, reg_um: float = 25.0) -> np.ndarray:
    """a = T_ref(p): resolve the atlas coordinate under each 'atlas_here' point.

    Run ONCE, against the transform the marks were made on.
    """
    p = np.asarray(p_vox, dtype=np.float64)
    return p * reg_um + sample_field(field, p)


def residuals(field: np.ndarray, p_vox, q_vox, reg_um: float = 25.0,
              targets=None) -> np.ndarray:
    """What the correction must add at each q: (target) - T(q), atlas microns.

    Without `targets`, the target falls back to T(p), which is correct only
    when `field` is the transform the landmarks were marked on.
    """
    q = np.asarray(q_vox, dtype=np.float64)
    tq = q * reg_um + sample_field(field, q)
    if targets is None:
        p = np.asarray(p_vox, dtype=np.float64)
        targets = p * reg_um + sample_field(field, p)
    return np.asarray(targets, dtype=np.float64) - tq


def _as_sigma(sigma_um):
    """Scalar or per-axis (AP, DV, ML) length scale, in microns."""
    a = np.asarray(sigma_um, dtype=np.float64)
    if a.ndim == 0:
        a = np.repeat(a, 3)
    if a.shape != (3,):
        raise ValueError(f"sigma must be a scalar or 3 values, got {sigma_um!r}")
    return a


def _sq_dist(a, b, sigma):
    d = (a[:, None, :] - b[None, :, :]) / sigma[None, None, :]
    return (d ** 2).sum(-1)


def _weights(centres_um, r, sigma_um, ridge):
    sig = _as_sigma(sigma_um)
    K = np.exp(-_sq_dist(centres_um, centres_um, sig) / 2.0)
    K[np.diag_indices_from(K)] += ridge
    return np.linalg.solve(K, r)


DEFAULT_REJECT_K = 3.5
REJECT_FLOOR_UM = 150.0


def loo_residuals(field, p_vox, q_vox, reg_um=25.0, sigma_um=DEFAULT_SIGMA_UM,
                  ridge=DEFAULT_RIDGE, targets=None):
    """How far each landmark sits from what its NEIGHBOURS predict.

    Closed-form leave-one-out for kernel ridge: the ordinary residual divided
    by (1 - h_ii), h the diagonal of the hat matrix.
    """
    p = np.asarray(p_vox, dtype=np.float64)
    q = np.asarray(q_vox, dtype=np.float64)
    r = residuals(field, p, q, reg_um, targets)
    centres = q * reg_um
    sig = _as_sigma(sigma_um)
    Kmat = np.exp(-_sq_dist(centres, centres, sig) / 2.0)
    A = Kmat.copy()
    A[np.diag_indices_from(A)] += ridge
    H = Kmat @ np.linalg.inv(A)
    h = np.clip(np.diag(H), 0.0, 1.0 - 1e-6)
    return (r - H @ r) / (1.0 - h)[:, None]


def outliers(field, p_vox, q_vox, reg_um=25.0, sigma_um=DEFAULT_SIGMA_UM,
             ridge=DEFAULT_RIDGE, k=DEFAULT_REJECT_K,
             floor_um=REJECT_FLOOR_UM, targets=None):
    """Landmarks that disagree with their neighbourhood. Returns (mask, um, thr).

    A landmark is rejected only for being geometrically inconsistent with the
    points around it (leave-one-out residual above median + k*MAD, with an
    absolute floor), never for its size or direction.
    """
    loo = loo_residuals(field, p_vox, q_vox, reg_um, sigma_um, ridge, targets)
    mag = np.linalg.norm(loo, axis=1)
    med = float(np.median(mag))
    mad = float(np.median(np.abs(mag - med))) * 1.4826
    thr = max(med + k * mad, floor_um)
    return mag > thr, mag, thr


def build_delta(shape, p_vox, q_vox, field, reg_um=25.0,
                sigma_um=DEFAULT_SIGMA_UM, ridge=DEFAULT_RIDGE, coarse=4,
                targets=None):
    """The correction field, same shape as `field`, ITK component order.

    Evaluated on a `coarse`x decimated grid and upsampled; delta varies on the
    scale of sigma, so this loses nothing and is 64x cheaper.
    """
    from scipy.ndimage import zoom

    p = np.asarray(p_vox, dtype=np.float64)
    q = np.asarray(q_vox, dtype=np.float64)
    if len(p) == 0:
        return np.zeros(tuple(shape) + (3,), dtype=np.float32)

    r = residuals(field, p, q, reg_um, targets)  # (N, 3) numpy order, um
    centres = q * reg_um                         # fit AT the corrected location
    sig = _as_sigma(sigma_um)
    w = _weights(centres, r, sig, ridge)

    cshape = [max(2, int(np.ceil(s / coarse))) for s in shape]
    axes = [np.linspace(0, s - 1, c) * reg_um for s, c in zip(shape, cshape)]
    g = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)

    out = np.zeros((g.shape[0], 3))
    step = 200_000
    for i in range(0, g.shape[0], step):
        chunk = g[i:i + step]
        out[i:i + step] = np.exp(-_sq_dist(chunk, centres, sig) / 2.0) @ w
    out = out.reshape(tuple(cshape) + (3,))

    factors = [s / c for s, c in zip(shape, cshape)] + [1.0]
    delta = zoom(out, factors, order=1)
    # zoom can land a voxel short or long; trim/pad to match exactly.
    sl = tuple(slice(0, s) for s in shape)
    delta = delta[sl + (slice(None),)]
    if delta.shape[:3] != tuple(shape):
        pad = [(0, s - d) for s, d in zip(shape, delta.shape[:3])] + [(0, 0)]
        delta = np.pad(delta, pad, mode="edge")
    return delta[..., ::-1].astype(np.float32)   # back to ITK component order


def jacobian_stats(field, reg_um=25.0, coarse=2, mask=None):
    """det J of x -> x + D(x). <= 0 anywhere means the map has folded there.

    Pass the brain mask: folding in the surrounding air is harmless.
    """
    f = field[::coarse, ::coarse, ::coarse, :]
    sp = reg_um * coarse
    d = f[..., ::-1]                              # ITK -> numpy components
    J = np.empty(d.shape[:3] + (3, 3), dtype=np.float32)
    for i in range(3):
        g = np.gradient(d[..., i], sp, sp, sp)
        for j in range(3):
            J[..., i, j] = g[j]
    J[..., 0, 0] += 1.0
    J[..., 1, 1] += 1.0
    J[..., 2, 2] += 1.0
    det = np.linalg.det(J)
    if mask is not None:
        det = det[mask[::coarse, ::coarse, ::coarse]]
    return {"min": float(det.min()), "p01": float(np.percentile(det, 1)),
            "median": float(np.median(det)), "p99": float(np.percentile(det, 99)),
            "max": float(det.max()), "folded_voxels": int((det <= 0).sum()),
            "folded_frac": round(float((det <= 0).mean()), 5)}


# Extra folding tolerated as noise: about elastix's run-to-run variation
# (~0.1% of in-brain voxels), plus a margin on the depth of the worst fold.
FOLD_TOL_FRAC = 0.001
FOLD_TOL_DETJ = 0.05


def apply(field, delta, reg_um=25.0, allow_folding=False, mask=None):
    """D + delta, refusing a correction that makes folding WORSE than the
    uncorrected field (not any folding: the registration already folds a
    little). Returns (field, det J stats with the baseline under "baseline")."""
    base = jacobian_stats(field, reg_um, mask=mask)
    out = field + delta
    st = jacobian_stats(out, reg_um, mask=mask)
    st["baseline"] = base
    more_folded = st["folded_frac"] > base["folded_frac"] + FOLD_TOL_FRAC
    deeper_fold = st["min"] < min(base["min"], 0.0) - FOLD_TOL_DETJ
    if (more_folded or deeper_fold) and not allow_folding:
        why = []
        if more_folded:
            why.append(f"folded fraction rose past the {100 * FOLD_TOL_FRAC:.2f} "
                       f"percentage-point tolerance")
        if deeper_fold:
            why.append(f"the worst fold got deeper by more than {FOLD_TOL_DETJ:g} "
                       f"in det J (fraction "
                       f"{'also over' if more_folded else 'within'} tolerance)")
        raise ValueError(
            f"this correction makes the transform fold MORE: "
            f"{base['folded_voxels']} -> {st['folded_voxels']} folded voxels "
            f"({100 * base['folded_frac']:.3f}% -> {100 * st['folded_frac']:.3f}%"
            f" of in-brain), min det J {base['min']:.3f} -> {st['min']:.3f}. "
            f"Refused because {' and '.join(why)}. "
            + ("A depth-only refusal is usually a local conflict - often torn or "
               "folded tissue, which a smooth field cannot follow - rather than "
               "widespread folding. "
               if deeper_fold and not more_folded else "")
            + "Landmarks are inconsistent - two are probably pulling opposite ways "
              "within one sigma. Widen sigma_um, raise ridge, or remove the "
              "conflicting pair.")
    return out, st


def summary(rec, field, reg_um=25.0):
    """How far the landmarks say the registration is off, in microns."""
    p, q = pairs_from(rec)
    if len(p) == 0:
        return {"n": 0}
    r = residuals(field, p, q, reg_um, targets_from(rec))
    mag = np.linalg.norm(r, axis=1)
    return {"n": int(len(p)),
            "median_um": round(float(np.median(mag)), 1),
            "p95_um": round(float(np.percentile(mag, 95)), 1),
            "max_um": round(float(mag.max()), 1),
            "per_axis_median_um": [round(float(v), 1)
                                   for v in np.median(np.abs(r), axis=0)]}
