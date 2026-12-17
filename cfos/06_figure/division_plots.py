"""Share of each division's regions among the regions with the smallest P, split by direction.

One panel per contrast in study.json figures.division_plots. Bars: % of the division's regions in the list
(increased right, decreased left); lines: exact 95% CI; dashed: chance (list size / regions analysed);
* = q below the FDR level on both the Fisher and the rank test (division_enrichment.py).

Inputs   analysis/division_enrichment.csv, regions.csv
Outputs  analysis/panels/division_proportion.pdf/.png/.svg

Usage:  python division_plots.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import style

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "05_statistics"))
import common as C  # noqa: E402
from common import P  # noqa: E402

PANELS = {c: C.CONTRAST_LABEL[c] for c in C.STUDY["figures"]["division_plots"]}
TOP = C.STUDY["enrichment"].get("top", 50)


def tint(hex_colour, a):
    return "#" + "".join(f"{round(255 - a * (255 - int(hex_colour[k:k + 2], 16))):02x}" for k in (1, 3, 5))


def draw(ax, rows, title, show_y, n_all):
    y = list(range(len(rows)))[::-1]
    colour = {"up": style.POSITIVE, "down": style.NEGATIVE}
    for i, d in zip(y, rows):
        for side, sign in (("up", 1), ("down", -1)):
            marked = d[f"marked_{side}"] == "True"
            lo, hi = float(d[f"ci_low_{side}"]), float(d[f"ci_high_{side}"])
            ax.plot([sign * lo, sign * hi], [i, i], color=style.INK_2, lw=0.5, zorder=3, solid_capstyle="butt")
            ax.barh(i, sign * float(d[f"pct_{side}"]), height=0.62, lw=0, zorder=2,
                    color=colour[side] if marked else tint(colour[side], 0.35))
            ax.text(sign * 106, i, f"{d[f'n_{side}']}/{d['n_regions']}" + (" *" if marked else ""),
                    ha="left" if sign > 0 else "right", va="center", fontsize=5.2,
                    color=style.INK if marked else style.INK_2, fontweight="bold" if marked else "normal")
    for side, sign in (("up", 1), ("down", -1)):
        ax.axvline(sign * 100 * int(rows[0][f"list_{side}"]) / n_all, color=style.INK_2, lw=0.6, ls=(0, (3, 2)))
    ax.axvline(0, color=style.INK, lw=0.6, zorder=3)
    ax.set_xlim(-138, 138)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xticks([-100, -50, 0, 50, 100])
    ax.set_xticklabels(["100", "50", "0", "50", "100"], fontsize=5.5)
    ax.set_yticks(y)
    ax.set_yticklabels([d["division"] for d in rows] if show_y else [], fontsize=6)
    ax.tick_params(axis="y", length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_title(title, fontsize=6.5, color=style.INK, pad=11)
    ax.text(-65, len(rows) - 0.35, f"{rows[0]['list_down']} decreased", ha="center", va="bottom", fontsize=5.5,
            color=style.NEGATIVE)
    ax.text(65, len(rows) - 0.35, f"{rows[0]['list_up']} increased", ha="center", va="bottom", fontsize=5.5,
            color=style.POSITIVE)
    ax.set_xlabel(f"% of the division's regions in the top {TOP}", fontsize=5.8, color=style.INK)


def main():
    plt = style.setup_mpl()
    rows = C.read_csv(P.ANALYSIS / "division_enrichment.csv")
    n_all = sum(r["analysed"] == "True" for r in C.read_csv(P.ANALYSIS / "regions.csv"))
    width = 1.05 + 2.75 * len(PANELS) - 0.25
    fig = plt.figure(figsize=(width, 3.0))
    for j, (c, title) in enumerate(PANELS.items()):
        ax = fig.add_axes([(1.05 + 2.75 * j) / width, 0.17, 2.45 / width, 0.68])
        draw(ax, [r for r in rows if r["contrast"] == c], title, show_y=j == 0, n_all=n_all)
    style.save(fig, P.ANALYSIS / "panels" / "division_proportion")
    plt.close(fig)
    print(f"wrote {P.ANALYSIS / 'panels' / 'division_proportion'}.*")


if __name__ == "__main__":
    main()
