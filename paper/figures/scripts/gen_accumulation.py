"""Fig. accumulation: gross vs net load-weighted coefficient error at the FE-governing
member and placement (development set). Every value is parsed from
eaai_v2/results/accum_dev/accum_tables.md; no result number is typed here."""
import os
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "eaai_v2/results/accum_dev_e150/accum_tables.md"   # 150-epoch runs (Jft: single length)
OUT = ROOT / "paper/figures"

MODELS = ["L", "U", "Jft", "G"]
NUM = r"-?\d+\.\d+"


def pair(cell):
    """'0.039 / 0.049 (0.064 / 0.080)' -> (0.039, 0.049) (median homog / het)."""
    v = re.findall(NUM, cell)
    return float(v[0]), float(v[1])


def section(text, header):
    start = text.index(header)
    nxt = text.find("\n## ", start + 1)
    return text[start: nxt if nxt > 0 else None]


def rows(block):
    out = []
    for line in block.splitlines():
        if line.startswith("|") and not line.startswith("|---"):
            out.append([c.strip() for c in line.strip().strip("|").split("|")])
    return out[1:]  # drop header


text = SRC.read_text()
main = {r[0]: {"gross": pair(r[1]), "net": pair(r[2]), "r": pair(r[3])}
        for r in rows(section(text, "## 2. Main table")) if r[0] in MODELS}
fam = {(r[0], r[1]): {"gross": pair(r[2]), "net": pair(r[3]), "r": pair(r[4])}
       for r in rows(section(text, "## 6. By family"))}
assert set(main) == set(MODELS)

plt.rcParams.update({
    "font.size": 8, "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix", "axes.labelsize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7, "axes.spines.top": False,
    "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42,
})
# Okabe-Ito
C_GROSS, C_NET = "#E69F00", "#56B4E9"
C_MODEL = {"L": "#0072B2", "U": "#D55E00", "Jft": "#CC79A7", "G": "#009E73"}
SETS = [("homog.", 0, "o"), ("heterog.", 1, "s")]

fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.55),
                         gridspec_kw={"width_ratios": [1.35, 1.0, 1.0], "wspace": 0.42})

# (a) dumbbell: gross -> net per model and set, log axis
ax = axes[0]
ylab, ypos = [], []
y = 0
for m in MODELS:
    for sname, k, mk in SETS:
        g, n = main[m]["gross"][k], main[m]["net"][k]
        ax.plot([n, g], [y, y], color="0.6", lw=1.0, zorder=1)
        ax.scatter(g, y, marker=mk, s=22, color=C_GROSS, edgecolor="k", lw=0.4, zorder=3)
        ax.scatter(n, y, marker=mk, s=22, color=C_NET, edgecolor="k", lw=0.4, zorder=3)
        ylab.append(f"{m}, {sname}")
        ypos.append(y)
        y += 1
    y += 0.6
ax.set_yticks(ypos)
ax.set_yticklabels(ylab)
ax.invert_yaxis()
ax.set_xscale("log")
ax.set_xlabel("Median error at governing pair (utilisation)")
ax.grid(axis="x", which="both", lw=0.3, color="0.85")
h = [plt.Line2D([], [], ls="", marker="o", color=C_GROSS, mec="k", mew=0.4, label="gross"),
     plt.Line2D([], [], ls="", marker="o", color=C_NET, mec="k", mew=0.4, label="net")]
ax.legend(handles=h, loc="upper right", frameon=False, handletextpad=0.2)
ax.text(-0.02, 1.03, "(a)", transform=ax.transAxes, ha="right", fontweight="bold")

# (b) net-to-gross ratio
ax = axes[1]
w = 0.38
for i, m in enumerate(MODELS):
    for sname, k, mk in SETS:
        ax.bar(i + (k - 0.5) * w, main[m]["r"][k], w, color=C_MODEL[m],
               alpha=1.0 if k == 0 else 0.55, edgecolor="k", lw=0.4,
               hatch=None if k == 0 else "///")
ax.set_xticks(range(len(MODELS)))
ax.set_xticklabels(MODELS)
ax.set_ylabel("Median net / gross ratio $r$")
ax.set_ylim(0, 1.2 * max(max(main[m]["r"]) for m in MODELS))
ax.grid(axis="y", lw=0.3, color="0.85")
ax.set_axisbelow(True)
h = [plt.Rectangle((0, 0), 1, 1, fc="0.45", ec="k", lw=0.4, label="homog."),
     plt.Rectangle((0, 0), 1, 1, fc="0.45", alpha=0.55, ec="k", lw=0.4, hatch="///", label="heterog.")]
ax.legend(handles=h, loc="upper left", frameon=False, ncol=2, columnspacing=0.8)
ax.text(-0.02, 1.03, "(b)", transform=ax.transAxes, ha="right", fontweight="bold")

# (c) girder family: L vs U gross and net
ax = axes[2]
cats = ["gross", "net"]
for j, q in enumerate(cats):
    for i, m in enumerate(["L", "U"]):
        for sname, k, mk in SETS:
            x = j * 2.4 + i * 1.0 + (k - 0.5) * w
            ax.bar(x, fam[(m, "girder")][q][k], w, color=C_MODEL[m],
                   alpha=1.0 if k == 0 else 0.55, edgecolor="k", lw=0.4,
                   hatch=None if k == 0 else "///")
ax.set_xticks([0, 1, 2.4, 3.4])
ax.set_xticklabels(["L", "U", "L", "U"])
for j, q in enumerate(cats):
    ax.text(j * 2.4 + 0.5, -0.17, q, transform=ax.get_xaxis_transform(),
            ha="center", va="top")
ax.set_ylabel("Median error, girder family (util.)")
ax.grid(axis="y", lw=0.3, color="0.85")
ax.set_axisbelow(True)
ax.text(-0.02, 1.03, "(c)", transform=ax.transAxes, ha="right", fontweight="bold")

fig.subplots_adjust(left=0.115, right=0.99, top=0.92, bottom=0.2)
OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "accumulation.pdf")
fig.savefig(OUT / "accumulation.png", dpi=300)
print("saved", OUT / "accumulation.pdf")
