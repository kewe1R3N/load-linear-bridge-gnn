"""Figure fig:load_types: L-vs-N P90 reduction by load type, and P90 of L by training
mixture (R2 / R1 / R0) against N (R2) on the asymmetric lane cases.

Reads ONLY pilot_L/SHIFT_TABLE_20261120.md (exploratory, development set).
Every plotted value is parsed from that file; nothing is typed by hand.
"""
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SRC = os.path.join(ROOT, "pilot_L", "SHIFT_TABLE_E150_20261122.md")   # 150-epoch runs
OUT = os.path.abspath(os.path.join(HERE, ".."))

plt.rcParams.update({
    "font.size": 8,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.labelsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "pdf.fonttype": 42,
    "savefig.dpi": 300,
})

# Okabe-Ito (colour-blind safe)
OI = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73",
      "verm": "#D55E00", "sky": "#56B4E9", "grey": "#999999", "black": "#000000"}


def read_tables(path):
    """Return list of tables; each table = (header list, list of row lists)."""
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    tables, cur = [], None
    for ln in lines:
        s = ln.strip()
        if s.startswith("|"):
            cells = [c.strip() for c in s.strip("|").split("|")]
            if cur is None:
                cur = [cells, []]
            elif all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
                continue
            else:
                cur[1].append(cells)
        else:
            if cur is not None:
                tables.append(cur)
                cur = None
    if cur is not None:
        tables.append(cur)
    return tables


def pair(cell, pct=False):
    """'0.027 / 0.038' -> (0.027, 0.038); '23 % / 22 %' -> (23.0, 22.0)."""
    nums = re.findall(r"-?\d+(?:\.\d+)?", cell)
    if len(nums) != 2:
        raise ValueError(f"cannot parse pair from {cell!r}")
    return float(nums[0]), float(nums[1])


def main():
    tables = read_tables(SRC)
    t1 = next(t for t in tables if "L vs N" in t[0])
    t2 = next(t for t in tables if "L_R0 vs N" in t[0])

    h1 = t1[0]
    i_type, i_cls, i_ln = h1.index("load type"), h1.index("class"), h1.index("L vs N")
    rows1 = [(r[i_type], r[i_cls], pair(r[i_ln])) for r in t1[1]]

    h2 = t2[0]
    i_t2 = h2.index("load type")
    model_cols = [c for c in h2 if c not in ("load type", "L_R0 vs N")]
    rows2 = [(r[i_t2], {c: pair(r[h2.index(c)]) for c in model_cols}) for r in t2[1]]

    fig, (axa, axb) = plt.subplots(
        1, 2, figsize=(7.0, 3.3), gridspec_kw={"width_ratios": [1.25, 1.0], "wspace": 0.85})

    # ---------- (a) L vs N relative P90 reduction, by load type ----------
    # keep file order but group by class (first-appearance order of classes)
    classes = []
    for _, c, _ in rows1:
        if c not in classes:
            classes.append(c)
    ordered = [r for c in classes for r in rows1 if r[1] == c]
    ys, y, labels, bands = [], 0.0, [], []
    for k, c in enumerate(classes):
        grp = [r for r in ordered if r[1] == c]
        start = y
        for r in grp:
            ys.append(y)
            labels.append(r[0])
            y += 1.0
        bands.append((c, start, y - 1.0))
        y += 0.6
    ys = [-v for v in ys]
    for yy, (_, _, (hom, het)) in zip(ys, ordered):
        axa.plot([hom, het], [yy, yy], color=OI["grey"], lw=0.8, zorder=1)
        axa.scatter([hom], [yy], marker="o", s=22, color=OI["blue"], zorder=3)
        axa.scatter([het], [yy], marker="s", s=20, facecolor="white",
                    edgecolor=OI["verm"], linewidth=1.0, zorder=3)
    axa.set_yticks(ys)
    axa.set_yticklabels(labels)
    xmax = max(max(r[2]) for r in rows1)
    axa.set_xlim(0, 10 * (int(xmax // 10) + 1))
    for c, s, e in bands:
        if c != classes[0]:
            axa.axhline(-(s - 0.8), color="0.85", lw=0.6, zorder=0)
        axa.text(1.02, -(s + e) / 2, c, transform=axa.get_yaxis_transform(),
                 ha="left", va="center", fontsize=6.8, style="italic", color="0.35")
    axa.set_xlabel("P90 reduction of L relative to N (%)")
    axa.grid(axis="x", color="0.9", lw=0.5)
    axa.set_axisbelow(True)
    axa.tick_params(axis="y", length=0)
    axa.text(-0.02, 1.10, "(a)", transform=axa.transAxes, ha="right", va="bottom",
             fontweight="bold", fontsize=9)
    handles = [Line2D([], [], marker="o", ls="", color=OI["blue"], ms=4.5, label="homogeneous"),
               Line2D([], [], marker="s", ls="", mfc="white", mec=OI["verm"], mew=1.0, ms=4.3,
                      label="heterogeneous")]
    axa.legend(handles=handles, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0),
               ncol=2, handletextpad=0.2, columnspacing=1.2, borderaxespad=0.2)

    # ---------- (b) P90 by training mixture, three load types ----------
    colours = [OI["blue"], OI["sky"], OI["green"], OI["orange"]]
    nm, nt = len(model_cols), len(rows2)
    width = 0.8 / nm
    for j, col in enumerate(model_cols):
        for i, (lt, vals) in enumerate(rows2):
            hom, het = vals[col]
            yb = -(i * 1.0) + (j - (nm - 1) / 2) * width
            axb.plot([hom, het], [yb, yb], color=colours[j], lw=0.9, zorder=2)
            axb.scatter([hom], [yb], marker="o", s=18, color=colours[j], zorder=3)
            axb.scatter([het], [yb], marker="s", s=16, facecolor="white",
                        edgecolor=colours[j], linewidth=1.0, zorder=3)
    axb.set_yticks([-i for i in range(nt)])
    axb.set_yticklabels([lt.replace(" (primary)", "\n(primary)") for lt, _ in rows2])
    axb.set_ylim(-(nt - 1) - 0.55, 0.55)
    axb.set_xlabel("P90 error (circle: homogeneous; square: heterogeneous)")
    axb.set_xlim(0, None)
    axb.grid(axis="x", color="0.9", lw=0.5)
    axb.set_axisbelow(True)
    axb.tick_params(axis="y", length=0)
    axb.text(-0.02, 1.10, "(b)", transform=axb.transAxes, ha="right", va="bottom",
             fontweight="bold", fontsize=9)

    def nice(name):
        name = name.replace(" (never saw these kinds)", "")
        name = re.sub(r"L_R(\d)", r"L, R\1", name)
        name = re.sub(r"^(L|N) \(R(\d)\)$", r"\1, R\2", name)
        return name
    handles = [Line2D([], [], marker="o", color=colours[j], ms=4, lw=0.9, label=nice(c))
               for j, c in enumerate(model_cols)]
    axb.legend(handles=handles, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0),
               ncol=4, handletextpad=0.3, columnspacing=0.9, borderaxespad=0.2)

    fig.subplots_adjust(left=0.22, right=0.98, top=0.93, bottom=0.14)
    fig.savefig(os.path.join(OUT, "load_types.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, "load_types.png"), bbox_inches="tight", dpi=300)
    print("rows (a):", len(rows1), "rows (b):", len(rows2), "models:", model_cols, file=sys.stderr)


if __name__ == "__main__":
    main()
