"""Model % change in normalised c-Fos+ density painted on CCFv3 sections.

One row per contrast in study.json figures.maps. Every analysed region is painted with its model estimate
(within_brain_z.py); the parts of a merged region are drawn with their own estimates rather than the merged one.
Grey = not analysed (size or count filter, fibre tracts, ventricles). Colours saturate at atlas_map_limit.

Inputs   analysis/region_stats.csv; the CCFv3 annotation
Outputs  analysis/panels/atlas_maps.npz, atlas_map_values.csv, atlas_maps.pdf/.png/.svg

Usage:  python atlas_maps.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import style

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "05_statistics"))
import common as C  # noqa: E402
from common import P  # noqa: E402

F = C.STUDY["figures"]
LEVELS = list(F["atlas_map_levels_mm"])
CONTRASTS = {c: C.CONTRAST_LABEL[c] for c in F["maps"]}
LIM = float(F["atlas_map_limit"])      # % change


def main():
    plt = style.setup_mpl()
    atlas = style.Atlas()
    stats = C.read_csv(P.ANALYSIS / "region_stats.csv")
    pct = {(s["region"], s["contrast"]): float(s["pct_change"]) for s in stats}
    regions = sorted({s["region"] for s in stats if s["region"] not in C.MERGED})
    lut = np.full(int(atlas.ann.max()) + 1, -1, np.int32)
    for k, a in sorted(enumerate(regions), key=lambda x: atlas.depth(x[1])):        # deeper regions win
        ids = [i for i in atlas.desc(a) if i < len(lut)]
        lut[ids] = k
    idx = [style.ap_index(mm) for mm in LEVELS]
    images, painted = [], {}
    for c in CONTRASTS:
        v = np.array([pct[(a, c)] for a in regions])
        row = []
        for i in idx:
            ridx = lut[atlas.ann_h[i]]
            row.append(np.where(ridx >= 0, v[np.clip(ridx, 0, None)], np.nan))
        images.append(row)
        painted[f"pct_{c}"] = np.stack(row)
    grey = [atlas.grey_h[i] & (lut[atlas.ann_h[i]] >= 0) for i in idx]

    out = P.ANALYSIS / "panels"
    np.savez_compressed(out / "atlas_maps.npz", bregma_mm=np.array(LEVELS), ccf_ap_index=np.array(idx), limit=LIM,
                        annotation=np.stack([atlas.ann_h[i] for i in idx]), **painted)
    C.write_csv(out / "atlas_map_values.csv", [
        {"region": C.label(a), **{f"pct_{c}": pct[(a, c)] for c in CONTRASTS},
         **{f"shown_{c}": float(np.clip(pct[(a, c)], -LIM, LIM)) for c in CONTRASTS}} for a in regions])
    fig = style.section_figure(plt, images, [atlas.ann_h[i] for i in idx], grey, len(CONTRASTS), len(LEVELS), LEVELS,
                               style.diverging(), LIM, "% change in normalised c-Fos+ density",
                               [-LIM, -LIM / 2, 0, LIM / 2, LIM], fmt="{:+g}")
    fig.text(0.01, 0.995, "Rows: " + "; ".join(CONTRASTS.values()), fontsize=6.5, color=style.INK, va="top")
    style.save(fig, out / "atlas_maps")
    plt.close(fig)
    print(f"wrote {out / 'atlas_maps'}.*  ({len(regions)} regions painted)")


if __name__ == "__main__":
    main()
