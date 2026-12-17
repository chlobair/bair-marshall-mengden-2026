"""Voxel maps of the difference in group-mean normalised c-Fos+ density.

One row per contrast in study.json figures.maps: the weighted sum of group-mean maps with the contrast's weights
(for a two-group contrast, the difference of the two group means). Display adapted from Zimmerman et al. 2025
(Fig. 1h): every brain weighted equally, one hemisphere, no statistical threshold. Each brain's density volume
(cells_to_atlas.py: cells binned on the 25-um atlas grid, Gaussian sigma 100 um, cells/mm3) is put on the
within-brain scale of the region statistics, 10^(M + S (log10 d - m_b) / s_b), a power law of d, so zero stays
zero. Each brain's hemisphere is mirrored onto the left half, and a voxel's group mean is shown only where every
brain of the group imaged it.

Inputs   processed/<brain>/cells/<brain>_density_k<k>.npy and <brain>_imaged_mask_25um.npy (cells_to_atlas.py);
         analysis/brain_constants.csv (within_brain_z.py); the CCFv3 annotation
Outputs  analysis/panels/voxel_maps.npz (contrast maps and group means at the plotted levels)
         analysis/panels/voxel_maps.pdf/.png/.svg

Usage:  python voxel_maps.py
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
LEVELS = list(F["voxel_map_levels_mm"])                  # mm from bregma
CONTRASTS = list(F["maps"])
LIM = float(F["voxel_map_limit"])                        # colour limit, normalised cells/mm3


def load(atlas):
    import csv
    with open(P.ANALYSIS / "brain_constants.csv", newline="", encoding="utf-8") as fh:
        const = {r["brain"]: r for r in csv.DictReader(fh)}
    M = np.mean([float(r["mean_log10_density"]) for r in const.values()])
    S = np.median([float(r["sd_log10_density"]) for r in const.values()])
    vols, masks, group = {}, {}, {}
    for r in P.brains(included_only=True):
        b = r["brain"]
        cells = P.detect_dir(b)
        d = np.load(cells / f"{b}_density_k{C.K:g}.npy", mmap_mode="r")
        im = np.load(cells / f"{b}_imaged_mask_25um.npy")
        if r["hemisphere"] == "right":
            d, im = d[:, :, ::-1], im[:, :, ::-1]
        d = np.ascontiguousarray(d[:, :, :atlas.mid], dtype=np.float32)
        m, s = float(const[b]["mean_log10_density"]), float(const[b]["sd_log10_density"])
        vols[b] = (10 ** (M - S * m / s) * np.power(np.maximum(d, 0), S / s)).astype(np.float32)
        masks[b] = np.ascontiguousarray(im[:, :, :atlas.mid] & atlas.grey_h)
        group[b] = r["group"]
    return vols, masks, group


def group_means(vols, masks, group):
    means = {}
    for g in sorted(set(group.values())):
        bs = [b for b in vols if group[b] == g]
        total = np.zeros_like(vols[bs[0]])
        n = np.zeros(total.shape, np.int16)
        for b in bs:
            total += np.where(masks[b], vols[b], 0)
            n += masks[b]
        with np.errstate(invalid="ignore", divide="ignore"):
            means[g] = np.where(n >= len(bs), total / np.maximum(n, 1), np.nan).astype(np.float32)
    return means


def main():
    plt = style.setup_mpl()
    atlas = style.Atlas()
    means = group_means(*load(atlas))
    idx = [style.ap_index(mm) for mm in LEVELS]
    diffs = {c: sum(w * means[g] for g, w in C.CONTRASTS[c].items() if w) for c in CONTRASTS}
    out = P.ANALYSIS / "panels"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "voxel_maps.npz", bregma_mm=np.array(LEVELS), ccf_ap_index=np.array(idx), limit=LIM,
                        annotation=np.stack([atlas.ann_h[i] for i in idx]),
                        **{f"contrast_{c}": np.stack([d[i] for i in idx]) for c, d in diffs.items()},
                        **{f"mean_{g}": np.stack([m[i] for i in idx]) for g, m in means.items()})
    images = [[diffs[c][i] for i in idx] for c in CONTRASTS]
    fig = style.section_figure(plt, images, [atlas.ann_h[i] for i in idx], [atlas.grey_h[i] for i in idx],
                               len(CONTRASTS), len(LEVELS), LEVELS, style.diverging(), LIM,
                               "difference (normalised cells / mm³)", [-LIM, -LIM / 2, 0, LIM / 2, LIM])
    fig.text(0.01, 0.995, "Rows: " + "; ".join(C.CONTRAST_LABEL[c] for c in CONTRASTS),
             fontsize=6.5, color=style.INK, va="top")
    style.save(fig, out / "voxel_maps")
    plt.close(fig)
    print(f"wrote {out / 'voxel_maps'}.*  ({len(LEVELS)} levels, colour limit +-{LIM:,.0f})")


if __name__ == "__main__":
    main()
