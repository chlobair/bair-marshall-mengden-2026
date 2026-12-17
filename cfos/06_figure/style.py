"""Figure style shared by the panel scripts: colours, matplotlib settings, coronal section drawing."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import atlas as _atlas  # noqa: E402

NEGATIVE = "#2a78d6"         # blue
POSITIVE = "#c03a76"         # berry
INK, INK_2 = "#0b0b0b", "#52514e"
MISSING = "#ecebe7"          # grey matter imaged by too few brains
NONGREY = (0.84, 0.84, 0.84, 1.0)
BORDER = (0.78, 0.78, 0.78, 1.0)
UP = 4                       # region borders drawn at 4x the 25 um grid
CCF_BREGMA_AP_MM = 5.40      # CCFv3 AP coordinate of bregma (approximation)
SECTION_ASPECT = 320 / 228.0


def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5})
    return plt


def diverging():
    """blue -> white -> berry"""
    from matplotlib.colors import LinearSegmentedColormap, to_rgb
    return LinearSegmentedColormap.from_list("blue_white_berry", [to_rgb(NEGATIVE), (1, 1, 1), to_rgb(POSITIVE)])


def save(fig, stem):
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"), dpi=600)
    fig.savefig(stem.with_suffix(".png"), dpi=300)
    fig.savefig(stem.with_suffix(".svg"), dpi=300)


def ap_index(mm):
    return int(round((CCF_BREGMA_AP_MM - mm) * 1000.0 / 25.0))


class Atlas:
    """CCFv3 25 um annotation, left half, with a grey-matter mask (fibre tracts and ventricles excluded)."""

    def __init__(self):
        self.ann = _atlas.annotation()
        self.mid = self.ann.shape[2] // 2
        self.nodes = _atlas.structure_tree()
        self.by_acr = {v["acronym"]: k for k, v in self.nodes.items()}
        self.kids = {}
        for k, v in self.nodes.items():
            if v.get("parent_id") is not None:
                self.kids.setdefault(int(v["parent_id"]), []).append(k)
        drop = {self.by_acr["fiber tracts"], self.by_acr["VS"]}
        keep = np.zeros(int(self.ann.max()) + 1, bool)
        for rid in np.unique(self.ann):
            if rid > 0 and not (drop & set(self.ancestors(int(rid)))):
                keep[int(rid)] = True
        self.grey = keep[self.ann]
        self.ann_h = self.ann[:, :, :self.mid]
        self.grey_h = self.grey[:, :, :self.mid]

    def ancestors(self, i):
        out = []
        while i is not None and i in self.nodes:
            out.append(i)
            p = self.nodes[i].get("parent_id")
            i = int(p) if p is not None else None
        return out

    def desc(self, acronym):
        root = self.by_acr[acronym]
        out, todo = [root], [root]
        while todo:
            ch = self.kids.get(todo.pop(), [])
            out += ch
            todo += ch
        return out

    def depth(self, acronym):
        return len(self.ancestors(self.by_acr[acronym]))


def section_panel(ax, img, lab, grey, cmap, vmin, vmax):
    """one coronal hemisection: values, light-grey region borders, black outline."""
    from matplotlib.colors import to_rgba
    h, w = lab.shape
    ext = (-0.5, w - 0.5, h - 0.5, -0.5)
    tissue = lab > 0
    shown = np.where(grey & np.isfinite(img), img, np.nan)
    rgba = cmap(np.clip((np.nan_to_num(shown) - vmin) / (vmax - vmin), 0, 1))
    rgba[~np.isfinite(shown)] = (1, 1, 1, 1)
    rgba[tissue & grey & ~np.isfinite(img)] = to_rgba(MISSING)
    rgba[tissue & ~grey] = NONGREY
    ax.imshow(rgba, extent=ext, interpolation="nearest")
    labu = np.repeat(np.repeat(lab, UP, 0), UP, 1)
    e = np.zeros(labu.shape, bool)
    e[:-1, :] |= labu[:-1, :] != labu[1:, :]
    e[:, :-1] |= labu[:, :-1] != labu[:, 1:]
    ov = np.zeros(labu.shape + (4,))
    ov[e & (labu > 0)] = BORDER
    ax.imshow(ov, extent=ext, interpolation="nearest")
    ys = (np.arange(h * UP) + 0.5) / UP - 0.5
    xs = (np.arange(w * UP) + 0.5) / UP - 0.5
    ax.contour(xs, ys, (labu > 0).astype(float), levels=[0.5], colors="k", linewidths=0.5)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def colorbar(fig, cmap, vmin, vmax, rect, label, ticks, fmt="{:,.0f}"):
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    cax = fig.add_axes(rect)
    cb = fig.colorbar(ScalarMappable(Normalize(vmin, vmax), cmap), cax=cax, orientation="horizontal")
    cb.set_ticks(ticks)
    cb.ax.set_xticklabels([fmt.format(t) for t in ticks])
    cb.ax.tick_params(labelsize=6, colors=INK_2, length=2, width=0.5)
    cb.outline.set_visible(False)
    cb.set_label(label, fontsize=6.5, color=INK_2, labelpad=2)


def section_figure(plt, images, labels, grey, rows, cols, levels, cmap, lim, cb_label, ticks, fmt="{:,.0f}"):
    """rows x cols coronal hemisections; images[r][c] are 2-D arrays, levels[c] the bregma level in mm."""
    width = 7.09
    pw = width / cols
    ph = pw * SECTION_ASPECT
    H = ph * rows + 0.35 + 0.6
    fig = plt.figure(figsize=(width, H))
    for r in range(rows):
        for c in range(cols):
            ax = fig.add_axes([c * pw / width + 0.002, 1 - (0.35 + ph * (r + 1)) / H, pw / width - 0.004, ph / H - 0.004])
            section_panel(ax, images[r][c], labels[c], grey[c], cmap, -lim, lim)
            if r == 0:
                ax.set_title(f"{levels[c]:+.1f} mm", fontsize=6.5, color=INK_2, pad=1)
    colorbar(fig, cmap, -lim, lim, [0.3, 0.3 / H, 0.4, 0.05 / H], cb_label, ticks, fmt)
    return fig
