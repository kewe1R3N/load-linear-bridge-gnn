"""Figure fig:main_results: envelope P90 error of every model of tab:main_results,
homogeneous and heterogeneous, seed-mean bars with the individual seeds as dots.

Reads ONLY eaai_v2/results/posttrain_dev_batch2/stats_base19.json
(metrics -> env_sw_both -> homog_all / het_all -> per_model -> {seeds, mean}).
Nothing is typed by hand. The seed means are asserted to agree, at the printed
precision, with paper/figures/main_results_table.tex (exploratory development set).
"""
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SRC = os.path.join(ROOT, "eaai_v2", "results", "posttrain_dev_all150", "stats_all150.json")
TAB = os.path.join(ROOT, "paper", "figures", "main_results_table.tex")
OUT = os.path.abspath(os.path.join(HERE, ".."))

MODELS = [("L", "L"), ("N", "N"), ("T", "T"), ("U", "U"), ("Jft", "Jft"), ("G", "G"),
          ("Lloc", "L without global exchange"), ("Lglob", "L without local mixing")]
REGIMES = [("homog_all", "homogeneous", "o"), ("het_all", "heterogeneous", "s")]

plt.rcParams.update({
    "font.size": 8, "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "axes.labelsize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": 0.6, "pdf.fonttype": 42,
    "ps.fonttype": 42, "savefig.dpi": 300,
})
# Okabe-Ito; L blue, N orange (as in fig:paths / fig:load_types), others grey
C = {"L": "#0072B2", "N": "#E69F00"}
C_OTHER = "0.72"
C_ABL = "#56B4E9"


def table_values():
    """Seed means printed in main_results_table.tex: {label: (hom, het)}."""
    out = {}
    for line in open(TAB, encoding="utf-8"):
        cells = [c.strip() for c in line.split("&")]
        if len(cells) != 6:
            continue
        nums = [re.sub(r"\\textbf\{([^}]*)\}", r"\1", c) for c in cells[2:4]]
        if all(re.fullmatch(r"\d+\.\d+", n) for n in nums):
            out[cells[0]] = tuple(nums)
    return out


def main():
    d = json.load(open(SRC, encoding="utf-8"))["metrics"]["env_sw_both"]
    tab = table_values()
    vals = {}
    for key, label in MODELS:
        vals[key] = {}
        for reg, _, _ in REGIMES:
            pm = d[reg]["per_model"][key if key == "Jft" else key + "_e150"]   # 150-epoch runs (Jft: one length only)
            seeds = [pm["seeds"][s] for s in sorted(pm["seeds"])]
            vals[key][reg] = (pm["mean"], seeds)
        tl = label if key in ("L", "N", "T", "U", "G") else "Jft$^\\dagger$" if key == "Jft" else f"{label} ({key})"
        assert tl in tab, (tl, list(tab))
        for j, (reg, _, _) in enumerate(REGIMES):
            printed = tab[tl][j]
            ndp = len(printed.split(".")[1])
            assert f"{vals[key][reg][0]:.{ndp}f}" == printed, (key, reg, vals[key][reg][0], printed)
            # the seed mean stored is the mean of the stored seeds
            m, s = vals[key][reg]
            assert abs(m - sum(s) / len(s)) < 1e-12, (key, reg)

    fig, axes = plt.subplots(1, 2, figsize=(5.4, 3.3), sharex=True,
                             gridspec_kw={"wspace": 0.08})
    xmax = max(max(vals[k][r][1] + [vals[k][r][0]]) for k, _ in MODELS for r, _, _ in REGIMES)
    for ax, (reg, rname, mk) in zip(axes, REGIMES):
        order = sorted(MODELS, key=lambda m: vals[m[0]][reg][0])   # sorted by error
        for i, (key, label) in enumerate(order):
            m, seeds = vals[key][reg]
            col = C.get(key, C_ABL if key in ("Lloc", "Lglob") else C_OTHER)
            ax.barh(i, m, height=0.62, color=col, edgecolor="black", linewidth=0.5,
                    hatch="//" if reg == "het_all" else "", zorder=2)
            ax.scatter(seeds, [i] * len(seeds), marker=mk, s=13, facecolor="white",
                       edgecolor="black", linewidth=0.7, zorder=4)
            ax.text(max(seeds + [m]) + 0.009, i, f"{m:.3f}", va="center", ha="left", fontsize=7,
                    fontweight="bold" if key == "L" else "normal", zorder=5)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([lab for _, lab in order])
        for t, (key, _) in zip(ax.get_yticklabels(), order):
            if key == "L":
                t.set_fontweight("bold")
        ax.invert_yaxis()
        ax.set_xlim(0, xmax * 1.25)
        ax.set_xlabel("Envelope error P90")
        ax.grid(axis="x", color="0.9", lw=0.5, zorder=0)
        ax.set_title(f"({'a' if reg == 'homog_all' else 'b'}) {rname}", loc="left",
                     fontsize=8.5, fontweight="bold")
    axes[1].yaxis.tick_right()
    axes[1].spines["right"].set_visible(True)
    axes[1].spines["left"].set_visible(False)
    handles = [Patch(facecolor=C["L"], edgecolor="black", lw=0.5, label="L"),
               Patch(facecolor=C["N"], edgecolor="black", lw=0.5, label="N"),
               Patch(facecolor=C_ABL, edgecolor="black", lw=0.5, label="path ablations of L"),
               Patch(facecolor=C_OTHER, edgecolor="black", lw=0.5, label="other baselines"),
               Patch(facecolor="white", edgecolor="black", lw=0.5, label="bar: seed mean"),
               Line2D([], [], marker="o", ls="", mfc="white", mec="black", ms=4,
                      label="dots: individual seeds")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.04), handlelength=1.4, columnspacing=1.1)
    fig.subplots_adjust(left=0.2, right=0.8, top=0.92, bottom=0.22)
    fig.savefig(os.path.join(OUT, "main_results.pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(OUT, "main_results.png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    for key, _ in MODELS:
        print(key, {r: (round(vals[key][r][0], 4), [round(x, 4) for x in vals[key][r][1]])
                    for r, _, _ in REGIMES})


if __name__ == "__main__":
    main()
