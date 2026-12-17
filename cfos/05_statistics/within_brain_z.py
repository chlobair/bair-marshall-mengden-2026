"""Within-brain normalisation and the region statistics.

Each brain's log10 density in every region is z-scored against that brain's own mean and s.d. over the reference
regions (regions.csv), so effects are relative to the rest of the same brain. For display, z is converted back to
a normalised density 10^(M + S z): M is the mean log10 density over all brains and S the median within-brain s.d., so a
difference dz is a (10^(S dz) - 1) x 100 % change.

Per region: ordinary least squares, z ~ group (cell means, study.json reference_group as reference) + the
covariates listed in study.json (categorical); two-sided t tests of the study.json contrasts on the residual
degrees of freedom. FDR: two-stage Benjamini-Krieger-Yekutieli at the study.json level (10%, the threshold used by
Zimmerman et al. 2025) across all analysed regions and, separately, within the region family; Benjamini-Hochberg
q values are reported beside it.

Inputs   analysis/regions.csv, region_density.csv (region_density.py)
Outputs  analysis/brain_constants.csv    each brain's mean and s.d. of log10 density over the reference regions
         analysis/within_brain_z.csv     region x brain: density, z, normalised density
         analysis/region_stats.csv       region x contrast: dz, s.e., t, P, d.f., % change and 95% CI, q, FDR

Usage:  python within_brain_z.py
"""
from __future__ import annotations

import numpy as np
from scipy import stats as st

import common as C
from common import P


def fit(z, groups, covariates, contrasts=C.CONTRASTS):
    """OLS of z on group + covariates. covariates: one list of levels per brain and covariate.
    -> {contrast: (estimate, se, t, p, df)}"""
    z = np.asarray(z, float)
    coded = [g for g in C.GROUPS if g != C.REFERENCE_GROUP]
    cols = [np.ones(len(z))] + [np.array([g == k for g in groups], float) for k in coded]
    for levels in covariates:
        cols += [np.array([v == k for v in levels], float) for k in sorted(set(levels))[1:]]
    X = np.column_stack(cols)
    beta, *_ = np.linalg.lstsq(X, z, rcond=None)
    df = len(z) - X.shape[1]
    res = z - X @ beta
    cov = (res @ res / df) * np.linalg.inv(X.T @ X)
    out = {}
    for name, w in contrasts.items():
        c = np.zeros(X.shape[1])
        c[1:1 + len(coded)] = C.contrast_vector(w)
        est, se = float(c @ beta), float(np.sqrt(c @ cov @ c))
        t = est / se
        out[name] = (est, se, t, float(2 * st.t.sf(abs(t), df)), df)
    return out


def covariate_levels(brains, meta):
    return [[meta[b][c] for b in brains] for c in C.COVARIATES]


def normalise(regions, density):
    ref = {r["region"] for r in regions if r["reference"] == "True"}
    brains = sorted({d["brain"] for d in density})
    logd = {(d["region"], d["brain"]): np.log10(float(d["density_per_mm3"]))
            for d in density if float(d["density_per_mm3"]) > 0}
    const = {}
    for b in brains:
        v = np.array([logd[(a, b)] for a in sorted(ref)])
        const[b] = (float(v.mean()), float(v.std(ddof=1)))
    M = float(np.mean([m for m, _ in const.values()]))
    S = float(np.median([s for _, s in const.values()]))
    z = {k: (v - const[k[1]][0]) / const[k[1]][1] for k, v in logd.items()}
    return z, const, M, S, len(ref)


def main():
    regions = C.read_csv(P.ANALYSIS / "regions.csv")
    density = C.read_csv(P.ANALYSIS / "region_density.csv")
    meta = {d["brain"]: d for d in density}
    z, const, M, S, n_ref = normalise(regions, density)
    keys = ["group", *C.COVARIATES, "side"]

    C.write_csv(P.ANALYSIS / "brain_constants.csv", [
        {"brain": b, **{k: meta[b][k] for k in keys}, "n_reference_regions": n_ref,
         "mean_log10_density": m, "sd_log10_density": s} for b, (m, s) in const.items()])
    C.write_csv(P.ANALYSIS / "within_brain_z.csv", [
        {**{k: d[k] for k in ("region", "brain", *keys, "cells", "volume_mm3", "density_per_mm3")},
         "z": z[(d["region"], d["brain"])], "normalised_density_per_mm3": 10 ** (M + S * z[(d["region"], d["brain"])])}
        for d in density if (d["region"], d["brain"]) in z])

    stats = []
    for r in regions:
        a = r["region"]
        bs = sorted(b for (x, b) in z if x == a)
        res = fit([z[(a, b)] for b in bs], [meta[b]["group"] for b in bs], covariate_levels(bs, meta))
        for c, (est, se, t, p, df) in res.items():
            half = st.t.ppf(0.975, df) * se
            stats.append({"region": a, "name": r["name"], "band": r["band"], "analysed": r["analysed"], "contrast": c,
                          **{f"n_{g}": sum(meta[b]["group"] == g for b in bs) for g in C.GROUPS},
                          "delta_z": est, "delta_z_se": se, "t": t, "p": p, "df": df,
                          "pct_change": (10 ** (S * est) - 1) * 100,
                          "pct_ci_low": (10 ** (S * (est - half)) - 1) * 100,
                          "pct_ci_high": (10 ** (S * (est + half)) - 1) * 100})

    families = {"brainwide": lambda s: s["analysed"] == "True"}
    if C.FAMILY_KEY:
        families["family"] = lambda s: s["analysed"] == "True" and s["band"] == C.FAMILY_KEY
    for fam, member in families.items():
        for c in C.CONTRASTS:
            sub = [s for s in stats if s["contrast"] == c and member(s)]
            p = [s["p"] for s in sub]
            for s, q, ok in zip(sub, C.bh(p), C.bky(p)):
                s[f"q_bh_{fam}"], s[f"fdr_{fam}"] = q, bool(ok)
    C.write_csv(P.ANALYSIS / "region_stats.csv", stats,
                header=list(stats[0].keys()) + [f"{x}_{f}" for f in families for x in ("q_bh", "fdr")])

    print(f"{n_ref} reference regions; M = {M:.4f}, S = {S:.4f} (1 z = x{10 ** S:.2f} normalised density)")
    for c in C.CONTRASTS:
        bw = [s for s in stats if s["contrast"] == c and s["analysed"] == "True"]
        fam = [s["region"] for s in bw if s.get("fdr_family")]
        print(f"  {c:20s} smallest brain-wide q {min(s['q_bh_brainwide'] for s in bw):.3f}; "
              f"passing FDR brain-wide {sum(s['fdr_brainwide'] for s in bw)}"
              + (f", within {C.FAMILY_KEY} {len(fam)}: {' '.join(fam) or '-'}" if C.FAMILY_KEY else ""))


if __name__ == "__main__":
    main()
