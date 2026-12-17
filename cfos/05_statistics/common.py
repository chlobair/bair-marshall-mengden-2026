"""Definitions shared by the statistics and figure scripts, read from data/study.json:
groups, contrasts, region rules, the region family and FDR."""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import atlas  # noqa: E402
import paths as P  # noqa: E402

STUDY = P.study()

GROUPS = list(STUDY["groups"])
REFERENCE_GROUP = STUDY["reference_group"]
COVARIATES = list(STUDY.get("covariates", []))
CONTRASTS = {k: v["weights"] for k, v in STUDY["contrasts"].items()}
CONTRAST_LABEL = {k: v.get("label", k) for k, v in STUDY["contrasts"].items()}
Q = float(STUDY.get("fdr", 0.10))
K = STUDY.get("detection_k", 7)

_F = STUDY["region_filters"]
MIN_IMAGED = _F["min_fraction_imaged"]        # a brain imaging less of a region (on its side) is missing for it
MIN_RADIUS_UM = _F["min_radius_um"]           # equivalent-sphere radius of one hemisphere's region
MIN_MEAN_CELLS = _F["min_mean_cells"]         # mean c-Fos+ cells per brain on the side used
EDGE_DIVISIONS = set(_F.get("exclude_divisions", []))
EDGE_REGIONS = set(_F.get("exclude_regions", []))     # and their descendants

# Allen major divisions
DIVISIONS = ["Isocortex", "OLF", "HPF", "CTXsp", "STR", "PAL", "TH", "HY", "MB", "P", "MY", "CB"]
DIVISION_NAME = {"Isocortex": "Isocortex", "OLF": "Olfactory", "HPF": "Hippocampal formation",
                 "CTXsp": "Cortical subplate", "STR": "Striatum", "PAL": "Pallidum", "TH": "Thalamus",
                 "HY": "Hypothalamus", "MB": "Midbrain", "P": "Pons", "MY": "Medulla", "CB": "Cerebellum"}
CORTICAL_LAYER = r"(, |/)layer "              # Allen names of numbered cortical layers, merged into their area

# A family of regions taken from several Allen divisions (here the amygdala, which the Allen atlas splits
# across CTXsp, OLF and STR) is treated as its own band and its own FDR family.
FAMILY = STUDY.get("family")
FAMILY_KEY = FAMILY["key"] if FAMILY else None
FAMILY_SUBTREES = [tuple(s) for s in FAMILY["subtrees"]] if FAMILY else []
BANDS = list(STUDY.get("bands", [d for d in DIVISIONS if d not in EDGE_DIVISIONS]))
BAND_NAME = {**DIVISION_NAME, **({FAMILY_KEY: FAMILY["name"]} if FAMILY else {})}

# Merged regions are analysed as one; their parts are fitted separately for display only.
MERGED = {k: tuple(v["parts"]) for k, v in STUDY.get("merged_regions", {}).items()}
MERGED_NAME = {k: v.get("name", k) for k, v in STUDY.get("merged_regions", {}).items()}
DISPLAY_ONLY = tuple(p for parts in MERGED.values() for p in parts)
# Regions of interest named before the analysis; they are not used to normalise the brains.
PLANNED = set(STUDY.get("planned_regions", [])) | set(DISPLAY_ONLY)

# Allen "LH" is the lateral habenula; tables and figures call it LHb so it is not read as lateral hypothalamus.
DISPLAY = {"LH": "LHb"}


def label(region):
    return DISPLAY.get(region, region)


def natural(name):
    """sort key that puts brain2 before brain10"""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


def contrast_vector(weights, groups=GROUPS, reference=REFERENCE_GROUP):
    """Weights on the group coefficients (reference group left out) for a contrast given on group means."""
    if abs(sum(weights.values())) > 1e-9:
        raise ValueError(f"contrast weights must sum to zero: {weights}")
    unknown = set(weights) - set(groups)
    if unknown:
        raise ValueError(f"contrast names groups not in study.json: {sorted(unknown)}")
    return tuple(float(weights.get(g, 0.0)) for g in groups if g != reference)


def read_csv(p):
    with open(p, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write_csv(p, rows, header=None):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    header = header or list(rows[0].keys())
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=header, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def brain_meta(row):
    """group and covariates of one brains.csv row."""
    return {"group": row["group"], **{c: row.get(c, "") for c in COVARIATES}, "side": row["hemisphere"]}


class Tree:
    """Allen structure tree: nodes by id, ids by acronym, depth-first order (children by id)."""

    def __init__(self):
        self.nodes = atlas.structure_tree()
        self.by_acr = {v["acronym"]: i for i, v in self.nodes.items()}
        kids = {}
        for i, v in self.nodes.items():
            if v.get("parent_id") is not None:
                kids.setdefault(int(v["parent_id"]), []).append(i)
        self.kids = kids
        self.order, stack = {}, [997]
        while stack:
            i = stack.pop()
            self.order[i] = len(self.order)
            stack.extend(sorted(kids.get(i, []), reverse=True))

    def ancestors(self, i):
        out = []
        while i is not None and i in self.nodes:
            out.append(i)
            p = self.nodes[i].get("parent_id")
            i = int(p) if p is not None else None
        return out

    def descendants(self, acronym):
        root = self.by_acr[acronym]
        out, todo = [root], [root]
        while todo:
            ch = self.kids.get(todo.pop(), [])
            out += ch
            todo += ch
        return out

    def family_subgroup(self, region):
        """index of the family subtree a region belongs to, or None."""
        acr = MERGED[region][0] if region in MERGED else region
        anc = {self.nodes[i]["acronym"] for i in self.ancestors(self.by_acr.get(acr))}
        return next((k for k, parents in enumerate(FAMILY_SUBTREES) if anc & set(parents)), None)

    def band(self, region, division):
        return FAMILY_KEY if self.family_subgroup(region) is not None else division


def bh(p):
    """Benjamini-Hochberg q values; NaN stays NaN."""
    p = np.asarray(p, float)
    q = np.full(len(p), np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    o = ok[np.argsort(p[ok])]
    m = len(o)
    if m:
        q[o] = np.minimum(1, np.minimum.accumulate((p[o] * m / np.arange(1, m + 1))[::-1])[::-1])
    return q


def bky(p, q=Q):
    """Two-stage Benjamini-Krieger-Yekutieli step-up (Benjamini, Krieger & Yekutieli 2006). Returns the reject mask."""
    p = np.asarray(p, float)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return np.zeros(len(p), bool)
    idx = np.flatnonzero(ok)[np.argsort(p[ok], kind="stable")]

    def step_up(level):
        passed = [i for i, j in enumerate(idx, 1) if p[j] <= level * i / m]
        out = np.zeros(len(p), bool)
        out[idx[:max(passed, default=0)]] = True
        return out

    q1 = q / (1 + q)
    r1 = step_up(q1)
    n1 = int(r1.sum())
    if n1 in (0, m):
        return r1
    return step_up(q1 * m / (m - n1))
