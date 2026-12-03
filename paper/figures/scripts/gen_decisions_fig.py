"""Figure fig:decisions: decision-level measures of L, N, T and U (development set,
exploratory), homogeneous and heterogeneous.

Reads ONLY eaai_v2/results/decision_dev/decision_tables.md, section
'Pooled over families, all structures (...)' (the section parsed by gen_decisions.py):
  M1 governing-member miss rate (%), env_sw_both          -> 'tol 1% homog/het'
  M2 signed error of structure max utilisation, env_sw_both -> '<-5% homog/het'
  M3 check flip at u = 1.0, hl93_strength                 -> flip %, unsafe flip %
Nothing is typed by hand. L and N values are asserted equal to the strings printed in
paper/figures/decisions_table.tex; the T and U miss rates are asserted equal to the
values in the note of paper/figures/decisions_float.tex.
"""
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SRC = os.path.join(ROOT, "eaai_v2", "results", "decision_dev_e150", "decision_tables_paperlabels.md")
TAB = os.path.join(ROOT, "paper", "figures", "decisions_table.tex")
FLOAT = os.path.join(ROOT, "paper", "figures", "decisions_float.tex")
OUT = os.path.abspath(os.path.join(HERE, ".."))

MODELS = ["L", "N", "T", "U"]

text = open(SRC, encoding="utf-8").read()
m = re.search(r"^## Pooled over families, all structures \((\d+) homog / (\d+) het\)\s*$", text, re.M)
assert m, "pooled all-structures section not found"
start = m.end()
nxt = re.search(r"^## ", text[start:], re.M)
section = text[start:start + nxt.start()] if nxt else text[start:]


def table(title):
    i = section.index("### " + title + "\n")
    block, started = [], False
    for ln in section[i:].splitlines()[1:]:
        if ln.startswith("|"):
            block.append(ln); started = True
        elif started:
            break
    hdr = [c.strip() for c in block[0].strip().strip("|").split("|")]
    data = {}
    for ln in block[2:]:
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        data[cells[0]] = cells
    return hdr, data


h1, d1 = table("M1 governing-member miss rate (%), env_sw_both")
h2, d2 = table("M2 signed error of structure max utilisation, env_sw_both")
h3, d3 = table("M3 check flip at u = 1.0, hl93_strength")
m3_names = ["model", "nseeds", "femed_h", "nnear_h", "flip_h", "flipnear_h", "unsafe_h",
            "femed_t", "nnear_t", "flip_t", "flipnear_t", "unsafe_t"]
m3 = {}
for k, cells in d3.items():
    assert len(cells) == len(m3_names), cells
    m3[k] = dict(zip(m3_names, cells))

S = {"homog": "h", "het": "t"}
MEASURES = [
    ("Governing-member miss,\n1 % tolerance (%)", "Miss, 1\\,\\% FE tolerance",
     lambda k, s: d1[k][h1.index(f"tol 1% {s}")]),
    ("Maximum underpredicted\nby > 5 % (%)", "Underprediction $>5$\\,\\%",
     lambda k, s: d2[k][h2.index(f"<-5% {s}")]),
    ("Strength I check flips,\nall structures (%)", "Flips, all structures",
     lambda k, s: m3[k]["flip_" + S[s]]),
    ("Unsafe Strength I\ncheck flips (%)", "Unsafe flips",
     lambda k, s: m3[k]["unsafe_" + S[s]]),
]

# ---- consistency with the printed table (L, N) and the table note (T, U) ----
tab = open(TAB, encoding="utf-8").read()
for _, tlabel, get in MEASURES:
    line = next(ln for ln in tab.splitlines() if ln.strip().startswith("\\quad " + tlabel))
    cells = [re.sub(r"\\textbf\{([^}]*)\}", r"\1", c).strip(" \\") for c in line.split("&")[2:]]
    printed = dict(zip([("N", "homog"), ("N", "het"), ("L", "homog"), ("L", "het")], cells))
    for (k, s), v in printed.items():
        assert get(k, s) == v, (tlabel, k, s, get(k, s), v)
note = open(FLOAT, encoding="utf-8").read()
for k in ("T", "U"):
    mm = re.search(r"([\d.]+)\\,\\% / ([\d.]+)\\,\\% for " + k + r" \(", note)
    assert mm, k
    assert (MEASURES[0][2](k, "homog"), MEASURES[0][2](k, "het")) == mm.groups(), k
seeds = {k: d1[k][1] for k in MODELS}

plt.rcParams.update({
    "font.size": 8, "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "axes.labelsize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": 0.6, "pdf.fonttype": 42,
    "ps.fonttype": 42, "savefig.dpi": 300,
})
C = {"L": "#0072B2", "N": "#E69F00", "T": "0.72", "U": "#D55E00"}

fig, axes = plt.subplots(2, 2, figsize=(5.4, 4.3), gridspec_kw={"wspace": 0.3, "hspace": 0.55})
axes = axes.ravel()
w = 0.2
for ax, lab, (title, _, get) in zip(axes, "abcd", MEASURES):
    ymax = 0.0
    for j, s in enumerate(("homog", "het")):
        for i, k in enumerate(MODELS):
            v = float(get(k, s))
            x = j + (i - 1.5) * w
            ax.bar(x, v, w, color=C[k], edgecolor="black", linewidth=0.5,
                   hatch="//" if s == "het" else "", zorder=2)
            ax.annotate(f"{get(k, s)}", (x, v), xytext=(0, 1.5), textcoords="offset points",
                        ha="center", va="bottom", fontsize=6.8, rotation=90,
                        fontweight="bold" if k == "L" else "normal")
            ymax = max(ymax, v)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["homog.", "heterog."])
    ax.set_ylim(0, ymax * 1.32)
    ax.set_title(f"({lab}) " + title.replace("\n", " "), fontsize=8, loc="left")
    ax.grid(axis="y", color="0.9", lw=0.5, zorder=0)
handles = [Patch(facecolor=C[k], edgecolor="black", lw=0.5,
                 label=f"{k} ({seeds[k]} seed{'s' if seeds[k] != '1' else ''})") for k in MODELS]
handles += [Patch(facecolor="white", edgecolor="black", lw=0.5, label="homogeneous"),
            Patch(facecolor="white", edgecolor="black", lw=0.5, hatch="//", label="heterogeneous")]
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
           bbox_to_anchor=(0.5, -0.04), handlelength=1.6, columnspacing=1.2)
fig.subplots_adjust(left=0.07, right=0.99, top=0.93, bottom=0.14)
fig.savefig(os.path.join(OUT, "decisions.pdf"), bbox_inches="tight", pad_inches=0.02)
fig.savefig(os.path.join(OUT, "decisions.png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
for title, _, get in MEASURES:
    print(title.replace("\n", " "), {k: (get(k, "homog"), get(k, "het")) for k in MODELS})
