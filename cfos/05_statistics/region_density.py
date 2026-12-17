"""Per-brain c-Fos+ density in every analysed region, on the hemisphere each brain contributes.

Regions: grey-matter structures of the Allen CCFv3 at the finest level, cortical layers merged into their area
(as in Zimmerman et al. 2025), the divisions and regions listed in study.json region_filters left out, and the
merged regions of study.json analysed as one (here CEAc + CEAl = CEAlc). A region is kept if one hemisphere of
it is large enough (min_radius_um, equivalent sphere), it holds enough cells per brain on average
(min_mean_cells), and every group has >= 2 brains that imaged enough of it (min_fraction_imaged). A merged
region is summed cells over summed imaged volume.

Inputs   data/brains.csv, data/study.json; the region table of each brain (cells_to_atlas.py, or data/region_tables)
Outputs  analysis/regions.csv            one row per region: division, band, Allen order, members, radius
         analysis/region_density.csv     region x brain: cells, imaged volume, density (cells/mm3)

Usage:  python region_density.py
"""
from __future__ import annotations

import json
import math
import re

import numpy as np

import common as C
from common import P


def load_brains():
    meta, tables = {}, {}
    for r in P.brains(included_only=True):
        b = r["brain"]
        if r["group"] not in C.GROUPS:
            raise ValueError(f"{b}: group {r['group']!r} is not in study.json groups")
        run = P.detect_dir(b) / f"{b}_cells_to_atlas_run.json"
        if run.exists():
            rec = json.loads(run.read_text(encoding="utf-8"))
            assert rec.get("correction", {}).get("manual_correction"), f"{b}: landmark correction not applied"
        meta[b] = C.brain_meta(r)
        tables[b] = {t["acronym"]: t for t in C.read_csv(P.region_table(b, C.K)) if t["acronym"]}
    return meta, tables


def values(tab, members, side):
    """(cells, imaged volume mm3, fraction imaged) of the summed members on one side, or None."""
    s = {"left": "low_ml", "right": "high_ml"}[side]
    got = [tab[a] for a in members if a in tab]
    if len(got) != len(members):
        return None
    n = sum(float(t[f"n_{s}"]) for t in got)
    v = sum(float(t[f"region_volume_{s}_mm3"]) for t in got)
    atlas = sum(float(t["region_volume_atlas_mm3"]) for t in got)
    if v <= 0 or atlas <= 0:
        return None
    return n, v, min(1.0, 2.0 * v / atlas)


def candidate_regions(tables, tree):
    """acronym -> members, division, Allen order, name."""
    divisions = {tree.by_acr[d]: d for d in C.DIVISIONS}
    grey = tree.by_acr["grey"]
    layer = re.compile(C.CORTICAL_LAYER, re.I)
    sets = {}
    for a in set().union(*tables.values()):
        i = tree.by_acr.get(a)
        if i is None:
            continue
        anc = tree.ancestors(i)
        div = next((divisions[x] for x in anc if x in divisions), None)
        if grey not in anc or div is None:
            continue                                    # fibre tracts, ventricles
        if div in C.EDGE_DIVISIONS or any(tree.nodes[x]["acronym"] in C.EDGE_REGIONS for x in anc):
            continue
        row = i
        if layer.search(tree.nodes[i]["name"]) and tree.nodes[i].get("parent_id") is not None:
            row = int(tree.nodes[i]["parent_id"])
        s = sets.setdefault(tree.nodes[row]["acronym"], {"members": [], "division": div, "order": tree.order.get(row, 1e9),
                                                         "name": tree.nodes[row]["name"]})
        s["members"].append(a)
    for name, parts in C.MERGED.items():
        first = sets[parts[0]]
        sets[name] = {"members": [m for p in parts for m in sets[p]["members"]], "division": first["division"],
                      "order": first["order"] + 0.5, "name": C.MERGED_NAME[name]}
    return sets


def main():
    tree = C.Tree()
    meta, tables = load_brains()
    brains = sorted(meta)
    regions, density = [], []
    for name, s in sorted(candidate_regions(tables, tree).items()):
        atlas = next((sum(float(tables[b][a]["region_volume_atlas_mm3"]) for a in s["members"])
                      for b in brains if all(a in tables[b] for a in s["members"])), None)
        if not atlas:
            continue
        radius = (3 * (atlas / 2) * 1e9 / (4 * math.pi)) ** (1 / 3)
        got = {b: values(tables[b], s["members"], meta[b]["side"]) for b in brains}
        got = {b: v for b, v in got.items() if v is not None and v[2] >= C.MIN_IMAGED}
        n_per_group = [sum(meta[b]["group"] == g for b in got) for g in C.GROUPS]
        if radius < C.MIN_RADIUS_UM or not got or np.mean([v[0] for v in got.values()]) < C.MIN_MEAN_CELLS \
                or min(n_per_group) < 2:
            continue
        analysed = name not in C.DISPLAY_ONLY
        regions.append({"region": name, "name": s["name"], "division": s["division"],
                        "band": tree.band(name, s["division"]), "family_subgroup": tree.family_subgroup(name),
                        "order": s["order"], "members": " ".join(sorted(s["members"])), "radius_um": round(radius),
                        "analysed": analysed, "reference": False})
        for b, (n, v, f) in got.items():
            density.append({"region": name, "brain": b, **meta[b], "cells": int(n), "volume_mm3": v,
                            "fraction_imaged": round(f, 4), "density_per_mm3": n / v})

    # Reference regions for the within-brain normalisation: imaged in every brain, not a planned region of interest.
    have = {}
    for d in density:
        if d["density_per_mm3"] > 0:
            have.setdefault(d["region"], set()).add(d["brain"])
    for r in regions:
        r["reference"] = r["analysed"] and r["region"] not in C.PLANNED and have.get(r["region"]) == set(brains)

    band_rank = {b: k for k, b in enumerate(C.BANDS)}
    regions.sort(key=lambda r: (band_rank[r["band"]], r["family_subgroup"] or 0, r["order"]))
    C.write_csv(P.ANALYSIS / "regions.csv", regions)
    C.write_csv(P.ANALYSIS / "region_density.csv", density)
    print(f"{len(brains)} brains; {sum(r['analysed'] for r in regions)} regions analysed "
          f"({sum(r['band'] == C.FAMILY_KEY and r['analysed'] for r in regions)} in {C.FAMILY_KEY}), "
          f"{sum(r['reference'] for r in regions)} reference regions; wrote {P.ANALYSIS}")


if __name__ == "__main__":
    main()
