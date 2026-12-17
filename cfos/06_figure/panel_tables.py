"""Tables behind the bar, heat-map and region-family panels (drawn in Prism), set in study.json figures.

top list      the regions with the smallest P for the top_list contrast, in Allen divisions, largest increase
              first; normalised density per brain, and one bar per side of the contrast (groups with negative
              weight, then positive) with the geometric mean and +-1 s.e. of log10 density (bars pool groups and
              are not adjusted for covariates; stars test the model effect, uncorrected)
heatmap       model % change for every analysed region, for the heatmap contrasts
region family family regions, largest top_list effect first. Left: log10 normalised density z-scored across all
              brains, averaged per group (display only). Right: model % change, 95% CI, t, P, q and the FDR star
              within the family, for the family_table contrasts

Inputs   analysis/regions.csv, region_stats.csv, within_brain_z.csv
Outputs  analysis/panels/top_list_*.csv, heatmap*.csv, family_*.csv

Usage:  python panel_tables.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "05_statistics"))
import common as C  # noqa: E402
from common import P  # noqa: E402

F = C.STUDY["figures"]
OUT = P.ANALYSIS / "panels"
TOP_LIST = F["top_list"]
HEATMAP = tuple(F["heatmap"])
FAMILY_TABLE = tuple(F["family_table"])
GROUP_ORDER = tuple(F.get("group_order", C.GROUPS))
TOP = C.STUDY["enrichment"].get("top", 50)


def stars(p):
    return "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def sides(contrast):
    """groups with negative weight, then positive, in study order"""
    w = C.CONTRASTS[contrast]
    return ([g for g in C.GROUPS if w.get(g, 0) < 0], [g for g in C.GROUPS if w.get(g, 0) > 0])


def top_list(regions, stats, zrows, brains):
    by = {s["region"]: s for s in stats if s["contrast"] == TOP_LIST}
    top = sorted(by.values(), key=lambda s: float(s["p"]))[:TOP]
    div = {r["region"]: r["division"] for r in regions}
    top.sort(key=lambda s: (C.DIVISIONS.index(div[s["region"]]), -float(s["pct_change"])))
    nd = {(r["region"], r["brain"]): float(r["normalised_density_per_mm3"]) for r in zrows}
    low, high = sides(TOP_LIST)
    order = [b for g in low + high for b in brains if brains[b] == g]
    per_brain, summary = [], []
    for s in top:
        a = s["region"]
        per_brain.append({"region": C.label(a), "division": div[a], **{b: nd.get((a, b), "") for b in order}})
        row = {"region": C.label(a), "name": s["name"]}
        for bar, groups in (("negative", low), ("positive", high)):
            v = np.log10([nd[(a, b)] for b in order if brains[b] in groups and (a, b) in nd])
            m, se = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
            row.update({f"{bar}_n": len(v), f"{bar}_geomean": 10 ** m, f"{bar}_minus_se": 10 ** (m - se),
                        f"{bar}_plus_se": 10 ** (m + se)})
        row.update({"pct_change": s["pct_change"], "t": s["t"], "df": s["df"], "p": s["p"],
                    "stars": stars(float(s["p"])), "q_bh_brainwide": s["q_bh_brainwide"]})
        summary.append(row)
    C.write_csv(OUT / "top_list_density_per_brain.csv", per_brain)
    C.write_csv(OUT / "top_list_bars.csv", summary)


def heatmap(regions, stats):
    by = {(s["region"], s["contrast"]): s for s in stats}
    rows, prism, band = [], [], None
    for r in regions:
        a = r["region"]
        s = {c: by[(a, c)] for c in HEATMAP}
        n = sum(int(by[(a, TOP_LIST)][f"n_{g}"]) for g in C.GROUPS)
        rows.append({"region": C.label(a), "name": r["name"], "band": C.BAND_NAME[r["band"]], "brains": n,
                     **{f"pct_{c}": s[c]["pct_change"] for c in HEATMAP}, **{f"t_{c}": s[c]["t"] for c in HEATMAP},
                     **{f"q_{c}": s[c]["q_bh_brainwide"] for c in HEATMAP}})
        if band is not None and r["band"] != band:
            prism.append({"region": ""})
        prism.append({"region": C.label(a), **{c: f"{float(s[c]['pct_change']):.2f}" for c in HEATMAP}})
        band = r["band"]
    C.write_csv(OUT / "heatmap.csv", rows)
    C.write_csv(OUT / "heatmap_prism.csv", prism, header=["region", *HEATMAP])


def family(regions, stats, zrows, brains):
    fam = [r["region"] for r in regions if r["band"] == C.FAMILY_KEY]
    by = {(s["region"], s["contrast"]): s for s in stats}
    fam.sort(key=lambda a: -float(by[(a, TOP_LIST)]["delta_z"]))
    nd = {(r["region"], r["brain"]): float(r["normalised_density_per_mm3"]) for r in zrows}
    left, per_brain = [], []
    for a in fam:
        L = {b: np.log10(nd[(x, b)]) for (x, b) in nd if x == a}
        v = np.array(list(L.values()))
        z = {b: (x - v.mean()) / v.std(ddof=1) for b, x in L.items()}
        per_brain.append({"region": a, **{b: z.get(b, "") for g in GROUP_ORDER for b in brains if brains[b] == g}})
        left.append({"region": a, **{f"mean_{g}": np.mean([z[b] for b in z if brains[b] == g]) for g in GROUP_ORDER},
                     **{f"n_{g}": sum(brains[b] == g for b in z) for g in GROUP_ORDER}})
    right = []
    for a in fam:
        row = {"region": a, "name": by[(a, TOP_LIST)]["name"]}
        for c in FAMILY_TABLE:
            s = by[(a, c)]
            row.update({f"{c}_pct": s["pct_change"], f"{c}_ci_low": s["pct_ci_low"], f"{c}_ci_high": s["pct_ci_high"],
                        f"{c}_t": s["t"], f"{c}_p": s["p"], f"{c}_q_bh_family": s["q_bh_family"],
                        f"{c}_star": "*" if s["fdr_family"] == "True" else ""})
        right.append(row)
    C.write_csv(OUT / "family_group_means.csv", left)
    C.write_csv(OUT / "family_per_brain.csv", per_brain)
    C.write_csv(OUT / "family_contrasts.csv", right)


def main():
    regions = [r for r in C.read_csv(P.ANALYSIS / "regions.csv") if r["analysed"] == "True"]
    stats = [s for s in C.read_csv(P.ANALYSIS / "region_stats.csv") if s["analysed"] == "True"]
    zrows = C.read_csv(P.ANALYSIS / "within_brain_z.csv")
    brains = {r["brain"]: r["group"] for r in zrows}
    brains = {b: brains[b] for b in sorted(brains, key=C.natural)}
    top_list(regions, stats, zrows, brains)
    heatmap(regions, stats)
    if C.FAMILY_KEY:
        family(regions, stats, zrows, brains)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
