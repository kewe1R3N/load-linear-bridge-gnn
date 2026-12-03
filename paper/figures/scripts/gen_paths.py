"""Fig. paths: L, N and the two path ablations of L (development set).

Reads ONLY pilot_L/BATCH2_DEV_PARTIAL_NOTES_20261119.md; every plotted value is parsed
from its last table (column 'all 1,200', homogeneous / heterogeneous P90 of the
two-sided live-load envelope error). The evidence file gives seed means only
(no per-seed values for L, N, Lglob, Lloc), so individual seeds cannot be drawn.
"""
import os, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
SRC = os.path.join(ROOT, "pilot_L", "E150_DEV_NOTES_20261122.md")   # 150-epoch runs
OUT = os.path.join(ROOT, "paper", "figures")

text = open(SRC, encoding="utf-8").read()
# Last table: "| model | all 1,200 | 900 not used for selection | ..."
sec = text[text.index("| model | all 1,200 |"):]
vals = {}
for line in sec.splitlines():
    if not line.startswith("|"):
        break
    cells = [c.strip() for c in line.strip("|").split("|")]
    m = re.fullmatch(r"([\d.]+)\s*/\s*([\d.]+)", cells[1]) if len(cells) > 1 else None
    if m:
        vals[cells[0]] = (float(m.group(1)), float(m.group(2)))

models = [  # (key in file, display label)
    ("L", "L"),
    ("Lglob", "L without local mixing"),
    ("Lloc", "L without global exchange"),
    ("N", "N"),
]
for k, _ in models:
    assert k in vals, f"{k} not found in {SRC}"

plt.rcParams.update({
    "font.size": 9, "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix", "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
# Okabe-Ito (colour-blind safe), plus hatch for greyscale print
families = [("homogeneous", "#0072B2", ""), ("heterogeneous", "#E69F00", "//")]

fig, ax = plt.subplots(figsize=(3.5, 2.5))
n = len(models)
h = 0.36
for j, (fam, col, hatch) in enumerate(families):
    ys = [i + (j - 0.5) * h for i in range(n)]
    xs = [vals[k][j] for k, _ in models]
    bars = ax.barh(ys, xs, height=h, color=col, edgecolor="black",
                   linewidth=0.5, hatch=hatch, label=fam)
    for y, x in zip(ys, xs):
        ax.text(x + 0.002, y, f"{x:.3f}", va="center", ha="left", fontsize=7)
ax.set_yticks(range(n))
ax.set_yticklabels([lab for _, lab in models])
ax.invert_yaxis()
xmax = max(max(v) for k, v in vals.items() if k in dict(models))
ax.set_xlim(0, xmax * 1.25)
ax.set_xlabel("Envelope error P90 (development set)", loc="right")
ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2,
          handlelength=1.6, borderaxespad=0.2, columnspacing=1.0)
ax.xaxis.grid(True, linewidth=0.4, alpha=0.5)
ax.set_axisbelow(True)
fig.tight_layout(pad=0.3)
fig.savefig(os.path.join(OUT, "paths.pdf"), bbox_inches="tight", pad_inches=0.02)
fig.savefig(os.path.join(OUT, "paths.png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
print({k: vals[k] for k, _ in models})
