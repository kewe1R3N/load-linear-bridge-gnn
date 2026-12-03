"""Fig. workflow: time per structure against envelope error for FE and surrogate workflows.

Reads ONLY pilot_L/WORKFLOW_TIMING_NOTES_20261120.md (development-set CPU trial under
concurrent load). Every plotted value is parsed from that file; no result number is typed here.
"""
import os
import re
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "4"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SRC = os.path.join(ROOT, "pilot_L", "WORKFLOW_TIMING_NOTES_20261120.md")
OUT = os.path.abspath(os.path.join(HERE, ".."))

NUM = r"[0-9][0-9,]*\.?[0-9]*"


def num(s):
    return float(s.replace(",", ""))


def section(text, head):
    i = text.index(head)
    j = text.find("\n## ", i + 1)
    return text[i: j if j > 0 else len(text)]


def table_rows(block, first_cell_pattern):
    rows = []
    for line in block.splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if re.fullmatch(first_cell_pattern, cells[0]):
            rows.append(cells)
    return rows


text = open(SRC, encoding="utf-8").read()
s6 = section(text, "## 6. CPU trial")

# --- timing table: | S | C | best FE (workflow) | C_L | ratio | D_L k=1 | C_U |
timing = {}
for cells in table_rows(s6.split("Accuracy against")[0], r"[0-9]+"):
    S, C = int(cells[0]), int(num(cells[1]))
    m = re.match(rf"({NUM})\s*\((\w+)\)", cells[2])
    timing[(S, C)] = dict(fe=num(m.group(1)), fe_wf=m.group(2), CL=num(cells[3]),
                          DL=num(cells[5]), CU=num(cells[6]))

# --- accuracy table: | model | C error P90 | D k=1 loss P90 | ...
acc = {}
for cells in table_rows(s6.split("Accuracy against")[1], r"[LU]"):
    lo, hi = re.match(rf"({NUM})[–-]({NUM})", cells[1]).groups()
    dub = re.search(rf"≤\s*({NUM})", cells[2]).group(1)
    acc[cells[0]] = dict(c_lo=num(lo), c_hi=num(hi), d_ub=num(dub))

if not timing or set(acc) != {"L", "U"}:
    sys.exit("parse failed")

# ---------------------------------------------------------------- style
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})
# Okabe-Ito (colour-blind safe)
COL = dict(fe="#000000", CL="#0072B2", DL="#009E73", CU="#D55E00")
MK = dict(fe="s", CL="o", DL="v", CU="D")
LAB = dict(fe="Best FE workflow (exact)", CL="Surrogate L, cached operator",
           DL="L-screened FE, k = 1 (upper bound)", CU="Surrogate U")

EXACT_Y = 2.0e-4  # plotting position of the zero-error FE row (axis tick relabelled "0")
panels = [S for S in (1, 30) if any(k[0] == S for k in timing)]

fig, axes = plt.subplots(1, len(panels), figsize=(6.8, 2.7), sharey=True)
for p, (ax, S) in enumerate(zip(axes, panels)):
    Cs = sorted(C for (s, C) in timing if s == S)
    for key in ("fe", "CL", "DL", "CU"):
        xs = [timing[(S, C)][key] for C in Cs]
        if key == "fe":
            ys, yerr = [EXACT_Y] * len(Cs), None
        elif key == "CL":
            mid = (acc["L"]["c_lo"] + acc["L"]["c_hi"]) / 2
            ys = [mid] * len(Cs)
            yerr = [[mid - acc["L"]["c_lo"]] * len(Cs), [acc["L"]["c_hi"] - mid] * len(Cs)]
        elif key == "CU":
            mid = (acc["U"]["c_lo"] + acc["U"]["c_hi"]) / 2
            ys = [mid] * len(Cs)
            yerr = [[mid - acc["U"]["c_lo"]] * len(Cs), [acc["U"]["c_hi"] - mid] * len(Cs)]
        else:
            ys, yerr = [acc["L"]["d_ub"]] * len(Cs), None
        ax.plot(xs, ys, "-", color=COL[key], lw=0.8, alpha=0.6, zorder=1)
        ax.errorbar(xs, ys, yerr=yerr, fmt=MK[key], ms=4.5, color=COL[key], mfc=COL[key],
                    mec="white", mew=0.5, elinewidth=0.8, capsize=2, zorder=3,
                    label=LAB[key] if p == 0 else None)
        if key == "fe":
            for C, x, y in zip(Cs, xs, ys):
                if C in (Cs[0], Cs[-1]):
                    left = C == Cs[0]
                    ax.annotate(f"C = {C:,}", (x, y), xytext=(0, 7) if left else (5, 0),
                                textcoords="offset points", va="center",
                                ha="center" if left else "left", fontsize=6, color="0.25")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(1.2e-4, 0.4)
    ax.axhline(4.5e-4, color="0.6", lw=0.5, ls=(0, (3, 2)))
    ax.set_xlabel("Time per structure (ms, CPU, median)")
    ax.text(0.02, 0.98, f"({'ab'[p]}) S = {S} structure{'s' if S > 1 else ''} per batch",
            transform=ax.transAxes, va="top", ha="left", fontsize=7)
    ax.tick_params(which="both", direction="out")

yt = [EXACT_Y, 1e-3, 1e-2, 1e-1]
axes[0].set_yticks(yt)
axes[0].set_yticklabels(["0", "$10^{-3}$", "$10^{-2}$", "$10^{-1}$"])
axes[0].set_ylabel("P90 relative error of the\nenvelope vs. exact FE")
xmin = min(min(v["fe"], v["CL"]) for v in timing.values()) * 0.7
xmax = max(v["CU"] for v in timing.values()) * 1.5
for ax in axes:
    ax.set_xlim(xmin, xmax)
fig.legend(loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02),
           handletextpad=0.3, columnspacing=1.2)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(os.path.join(OUT, "workflow.pdf"))
fig.savefig(os.path.join(OUT, "workflow.png"), dpi=300)
print("saved", os.path.join(OUT, "workflow.pdf"))
