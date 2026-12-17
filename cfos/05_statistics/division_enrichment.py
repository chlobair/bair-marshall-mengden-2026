"""Are the regions most affected by a contrast concentrated in particular divisions?

List: the regions with the smallest P for the contrast (study.json enrichment: top 50), split by direction.
Divisions are the bands of study.json (Allen divisions, with the region family as its own division); divisions
with fewer than min_regions regions are not tested.

Parametric tests, per division and direction: one-sided Fisher's exact test of division x in-the-list, and a
one-sided Mann-Whitney test of the division's t values against all other regions; Benjamini-Hochberg across
divisions. A division is marked when both q < the FDR level. Proportions carry exact (Clopper-Pearson) 95%
intervals. Both tests treat regions as independent.

Permutation test (study.json enrichment.permutation): group labels are exchanged only within each set of groups
listed under "exchange" and among brains with the same covariates listed under "within"; every relabelling is
enumerated (the observed one first), every region is refitted and the list and tests recomputed. p_perm is the
share of relabellings at least as extreme as the observed one; p_fwer compares with the most extreme division of
each relabelling (single-step Westfall-Young min-P / max-z).

Inputs   analysis/region_stats.csv, regions.csv, within_brain_z.csv (within_brain_z.py)
Outputs  analysis/top<N>_<contrast>.csv, division_enrichment.csv, <contrast>_permutation_enrichment.csv

Usage:  python division_enrichment.py
"""
from __future__ import annotations

import itertools

import numpy as np
from scipy import stats as st

import common as C
from common import P
from within_brain_z import covariate_levels, fit

E = C.STUDY["enrichment"]
TOP = E.get("top", 50)
MIN_REGIONS = E.get("min_regions", 5)
LISTS = tuple(E["contrasts"])
PERM = E.get("permutation")


def top_list(stats, contrast):
    rows = [s for s in stats if s["contrast"] == contrast]
    order = np.argsort([float(s["p"]) for s in rows], kind="stable")[:TOP]
    return rows, [rows[i] for i in order]


def tested_divisions(bands):
    return [d for d in C.BANDS if (np.asarray(bands) == d).sum() >= MIN_REGIONS]


def parametric(stats, contrast):
    rows, top = top_list(stats, contrast)
    band = np.array([s["band"] for s in rows])
    t = np.array([float(s["t"]) for s in rows])
    names = [s["region"] for s in rows]
    sides = {"up": {s["region"] for s in top if float(s["t"]) > 0}, "down": {s["region"] for s in top if float(s["t"]) < 0}}
    divs = tested_divisions(band)
    out = [{"contrast": contrast, "division": C.BAND_NAME[d], "n_regions": int((band == d).sum())} for d in divs]
    for side, sel in sides.items():
        in_list = np.array([a in sel for a in names])
        pf, pr = [], []
        for o, d in zip(out, divs):
            m = band == d
            k, n = int((m & in_list).sum()), int(m.sum())
            ci = st.binomtest(k, n).proportion_ci(method="exact")
            pf.append(st.fisher_exact([[k, len(sel) - k], [n - k, len(rows) - len(sel) - n + k]], alternative="greater")[1])
            pr.append(st.mannwhitneyu(t[m], t[~m], alternative="greater" if side == "up" else "less").pvalue)
            o.update({f"n_{side}": k, f"pct_{side}": 100 * k / n, f"ci_low_{side}": 100 * ci.low,
                      f"ci_high_{side}": 100 * ci.high, f"fold_{side}": k / (len(sel) * n / len(rows))})
        for o, a, b, qa, qb in zip(out, pf, pr, C.bh(pf), C.bh(pr)):
            o.update({f"fisher_p_{side}": a, f"fisher_q_{side}": qa, f"rank_p_{side}": b, f"rank_q_{side}": qb,
                      f"marked_{side}": bool(qa < C.Q and qb < C.Q)})
        for o in out:
            o[f"list_{side}"] = len(sel)
    return out, top


def distinct_orders(labels):
    """every distinct ordering of a multiset of labels"""
    if not labels:
        yield ()
        return
    for first in sorted(set(labels)):
        rest = list(labels)
        rest.remove(first)
        for tail in distinct_orders(rest):
            yield (first,) + tail


def relabellings(meta, exchange, within):
    """every labelling that exchanges groups within each exchange set and stratum; the observed one first."""
    brains = sorted(meta)
    set_of = {g: k for k, gs in enumerate(exchange) for g in gs}
    strata = {}
    for b in brains:
        if meta[b]["group"] in set_of:
            key = (set_of[meta[b]["group"]], *(meta[b][c] for c in within))
            strata.setdefault(key, []).append(b)
    options = [[(bs, lab) for lab in distinct_orders([meta[b]["group"] for b in bs])]
               for _key, bs in sorted(strata.items())]
    perms = []
    for combo in itertools.product(*options):
        lab = {b: meta[b]["group"] for b in brains}
        for bs, labels in combo:
            lab.update(zip(bs, labels))
        perms.append(tuple(lab[b] for b in brains))
    real = tuple(meta[b]["group"] for b in brains)
    perms.remove(real)
    return brains, [real] + perms


def list_tests(Pv, Tv, band, divs):
    """relabelling x region P and t -> per side: count in the list, its hypergeometric p, and the rank z."""
    sides = ("any", "up", "down")
    out = {s: {k: np.zeros((len(Pv), len(divs))) for k in ("K", "FP", "RZ")} for s in sides}
    NN = np.array([(band == d).sum() for d in divs])
    for i in range(len(Pv)):
        pv, tv = Pv[i], Tv[i]
        n_all = len(pv)
        sel = np.argsort(pv, kind="stable")[:TOP]
        parts = {"any": sel, "up": sel[tv[sel] > 0], "down": sel[tv[sel] < 0]}
        ranks = {"any": (st.rankdata(-pv), 1), "up": (st.rankdata(tv), 1), "down": (st.rankdata(tv), -1)}
        for j, d in enumerate(divs):
            m = band == d
            n = int(m.sum())
            for s in sides:
                k = int(m[parts[s]].sum())
                rk, sign = ranks[s]
                U = rk[m].sum() - n * (n + 1) / 2
                out[s]["K"][i, j] = k
                out[s]["FP"][i, j] = st.hypergeom.sf(k - 1, n_all, n, len(parts[s]))
                out[s]["RZ"][i, j] = sign * (U - n * (n_all - n) / 2) / np.sqrt(n * (n_all - n) * (n_all + 1) / 12)
    return out, NN


def permutation(regions, zrows, spec):
    contrast = spec["contrast"]
    analysed = [r["region"] for r in regions if r["analysed"] == "True"]
    band = np.array([r["band"] for r in regions if r["analysed"] == "True"])
    z, meta = {}, {}
    for r in zrows:
        z.setdefault(r["region"], {})[r["brain"]] = float(r["z"])
        meta[r["brain"]] = {"group": r["group"], **{c: r[c] for c in C.COVARIATES}}
    brains, perms = relabellings(meta, spec["exchange"], spec.get("within", []))
    Pv, Tv = np.zeros((len(perms), len(analysed))), np.zeros((len(perms), len(analysed)))
    for i, labels in enumerate(perms):
        grp = dict(zip(brains, labels))
        for j, a in enumerate(analysed):
            bs = sorted(z[a])
            _e, _se, Tv[i, j], Pv[i, j], _df = fit([z[a][b] for b in bs], [grp[b] for b in bs],
                                                    covariate_levels(bs, meta),
                                                    {contrast: C.CONTRASTS[contrast]})[contrast]
    divs = tested_divisions(band)
    tests, NN = list_tests(Pv, Tv, band, divs)
    rows = []
    for side, T in tests.items():
        K, FP, RZ = T["K"], T["FP"], T["RZ"]
        p_cnt, p_rnk = (K >= K[0]).mean(0), (RZ >= RZ[0] - 1e-12).mean(0)
        fw_cnt = (FP.min(1)[:, None] <= FP[0] + 1e-15).mean(0)
        fw_rnk = (RZ.max(1)[:, None] >= RZ[0] - 1e-12).mean(0)
        pct = 100 * K / NN
        n_list = {"any": TOP, "up": int((Tv[0][np.argsort(Pv[0], kind="stable")[:TOP]] > 0).sum())}
        n_list["down"] = TOP - n_list["up"]
        for j, d in enumerate(divs):
            expected = n_list[side] * NN[j] / len(band)
            rows.append({"side": side, "division": C.BAND_NAME[d], "n_regions": int(NN[j]), "n_in_list": int(K[0, j]),
                         "pct_in_list": pct[0, j], "null_pct_2.5": np.percentile(pct[:, j], 2.5),
                         "null_pct_97.5": np.percentile(pct[:, j], 97.5), "expected": expected,
                         "fold": K[0, j] / expected, "fisher_p_parametric": FP[0, j],
                         "count_p_perm": p_cnt[j], "count_q_perm": C.bh(p_cnt)[j], "count_p_fwer": fw_cnt[j],
                         "rank_z": RZ[0, j], "rank_p_perm": p_rnk[j], "rank_q_perm": C.bh(p_rnk)[j], "rank_p_fwer": fw_rnk[j],
                         "passes_fdr_both": bool(C.bh(p_cnt)[j] < C.Q and C.bh(p_rnk)[j] < C.Q),
                         "passes_fwer05_both": bool(fw_cnt[j] < 0.05 and fw_rnk[j] < 0.05)})
    return rows, len(perms)


def main():
    regions = C.read_csv(P.ANALYSIS / "regions.csv")
    stats = [s for s in C.read_csv(P.ANALYSIS / "region_stats.csv") if s["analysed"] == "True"]
    enrichment = []
    for c in LISTS:
        res, top = parametric(stats, c)
        enrichment += res
        C.write_csv(P.ANALYSIS / f"top{TOP}_{c}.csv", [
            {"rank": k, "region": C.label(s["region"]), "name": s["name"], "division": C.BAND_NAME[s["band"]],
             "direction": "up" if float(s["t"]) > 0 else "down", "pct_change": s["pct_change"],
             "t": s["t"], "p": s["p"], "q_bh_brainwide": s["q_bh_brainwide"]} for k, s in enumerate(top, 1)])
        marked = [f"{r['division']} {side}" for r in res for side in ("up", "down") if r[f"marked_{side}"]]
        print(f"{c:6s} top {TOP}: {res[0]['list_up']} up, {res[0]['list_down']} down; marked: {', '.join(marked) or '-'}")
    C.write_csv(P.ANALYSIS / "division_enrichment.csv", enrichment)

    if not PERM:
        return
    perm, n = permutation(regions, C.read_csv(P.ANALYSIS / "within_brain_z.csv"), PERM)
    C.write_csv(P.ANALYSIS / f"{PERM['contrast']}_permutation_enrichment.csv", perm)
    for r in perm:
        if r["passes_fdr_both"]:
            print(f"{PERM['contrast']} permutation ({n} relabellings), {r['side']}: {r['division']} "
                  f"{r['n_in_list']}/{r['n_regions']}, "
                  f"count p {r['count_p_perm']:.4f} (FWER {r['count_p_fwer']:.4f}), rank p {r['rank_p_perm']:.4f} "
                  f"(FWER {r['rank_p_fwer']:.4f})")


if __name__ == "__main__":
    main()
