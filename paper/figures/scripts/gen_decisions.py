"""Table decisions: decision-level errors of N and L (development set, exploratory).

Reads ONLY eaai_v2/results/decision_dev/decision_tables.md, section
'Pooled over families, all structures (...)'. Every value in the table is parsed
from that file (seed means as stored there); nothing is typed by hand.
Writes paper/figures/decisions_table.tex (booktabs tabular only).
"""
import os, re

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
SRC = os.path.join(ROOT, "eaai_v2", "results", "decision_dev_e150", "decision_tables_paperlabels.md")
OUT = os.path.join(ROOT, "paper", "figures", "decisions_table.tex")

text = open(SRC, encoding="utf-8").read()

# Restrict to the pooled, all-structures section.
m = re.search(r"^## Pooled over families, all structures \((\d+) homog / (\d+) het\)\s*$",
              text, re.M)
assert m, "pooled all-structures section not found"
N_HOM, N_HET = m.group(1), m.group(2)
start = m.end()
nxt = re.search(r"^## ", text[start:], re.M)
section = text[start:start + nxt.start()] if nxt else text[start:]


def table(title):
    """Return (header cells, {model: cells}) of the markdown table under '### title'."""
    i = section.index("### " + title + "\n")
    lines = section[i:].splitlines()[1:]
    rows = [l for l in lines if l.startswith("|")]
    # stop at first non-table line after the table started
    block = []
    started = False
    for l in lines:
        if l.startswith("|"):
            block.append(l)
            started = True
        elif started:
            break
    # Header cells may contain '|' inside '|maxFE-1|'; split data rows plainly and
    # rely on column positions counted from the right for that table.
    hdr = block[0]
    data = {}
    for l in block[2:]:
        cells = [c.strip() for c in l.strip().strip("|").split("|")]
        data[cells[0]] = cells
    return hdr, data


def col(hdr, name):
    cells = [c.strip() for c in hdr.strip().strip("|").split("|")]
    return cells.index(name)


MODELS = ["N", "L"]

# M1: governing-member miss rate, two-sided live-load envelope
h1, d1 = table("M1 governing-member miss rate (%), env_sw_both")
# M2: signed error of structure max utilisation, two-sided envelope
h2, d2 = table("M2 signed error of structure max utilisation, env_sw_both")
# M3: check flip at u = 1.0, Strength I (hl93_strength)
h3, d3 = table("M3 check flip at u = 1.0, hl93_strength")

# M3 header contains '|maxFE-1|', which breaks naive splitting; data rows do not.
# Data row layout (from the header text): model, n seeds, then per set (homog, het):
# FE max med, n near-limit, flip %, flip % of near-limit, unsafe flip %.
m3_names = ["model", "nseeds",
            "femed_h", "nnear_h", "flip_h", "flipnear_h", "unsafe_h",
            "femed_t", "nnear_t", "flip_t", "flipnear_t", "unsafe_t"]
assert "n |maxFE-1|<=0.1 homog" in h3 and "unsafe flip % het" in h3
m3 = {}
for k, cells in d3.items():
    assert len(cells) == len(m3_names), cells
    m3[k] = dict(zip(m3_names, cells))


def g1(model, name):
    return d1[model][col(h1, name)]


def g2(model, name):
    return d2[model][col(h2, name)]


for k in MODELS:
    assert k in d1 and k in d2 and k in m3, k
    # seed counts must agree across the three tables
    assert d1[k][1] == d2[k][1] == m3[k]["nseeds"], k

# near-limit counts are properties of the FE reference, identical for N and L
assert m3["N"]["nnear_h"] == m3["L"]["nnear_h"]
assert m3["N"]["nnear_t"] == m3["L"]["nnear_t"]
NEAR_H, NEAR_T = m3["L"]["nnear_h"], m3["L"]["nnear_t"]


def fmt_int(s):
    return f"{int(s):,}".replace(",", "{,}")


rows = []  # (label, basis, [N homog, N het, L homog, L het])


def r(label, basis, getter):
    vals = []
    for k in MODELS:
        vals += [getter(k, "homog"), getter(k, "het")]
    rows.append((label, basis, vals))


all_basis = f"{fmt_int(N_HOM)} / {fmt_int(N_HET)}"
near_basis = f"{fmt_int(NEAR_H)} / {fmt_int(NEAR_T)}"

groups = []
groups.append(("Governing member, two-sided live-load envelope", [
    ("Miss, strict (\\%)", all_basis, lambda k, s: g1(k, f"strict {s}")),
    ("Miss, 1\\,\\% FE tolerance (\\%)", all_basis, lambda k, s: g1(k, f"tol 1% {s}")),
    ("Miss, 5\\,\\% FE tolerance (\\%)", all_basis, lambda k, s: g1(k, f"tol 5% {s}")),
]))
groups.append(("Maximum utilisation, two-sided live-load envelope", [
    ("Underprediction $>5$\\,\\% (\\%)", all_basis, lambda k, s: g2(k, f"<-5% {s}")),
    ("Underprediction $>10$\\,\\% (\\%)", all_basis, lambda k, s: g2(k, f"<-10% {s}")),
    ("Overprediction $>5$\\,\\% (\\%)", all_basis, lambda k, s: g2(k, f">+5% {s}")),
]))
sk = {"homog": "h", "het": "t"}
groups.append(("Strength I check at $u=1$", [
    ("Flips, all structures (\\%)", all_basis, lambda k, s: m3[k]["flip_" + sk[s]]),
    ("Flips, near-limit structures (\\%)", near_basis, lambda k, s: m3[k]["flipnear_" + sk[s]]),
    ("Unsafe flips (\\%)", "--", lambda k, s: m3[k]["unsafe_" + sk[s]]),
]))

lines = []
lines.append("\\begin{tabular}{@{}llcccc@{}}")
lines.append("\\toprule")
lines.append(" & & \\multicolumn{2}{c}{N} & \\multicolumn{2}{c}{L} \\\\")
lines.append("\\cmidrule(lr){3-4}\\cmidrule(l){5-6}")
lines.append("Measure & Structures (hom./het.) & Hom. & Het. & Hom. & Het. \\\\")
lines.append("\\midrule")
for gi, (gname, items) in enumerate(groups):
    if gi:
        lines.append("\\addlinespace")
    lines.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\textit{{{gname}}}}} \\\\")
    for label, basis, getter in items:
        vals = []
        for k in MODELS:
            vals += [getter(k, "homog"), getter(k, "het")]
        # bold the lower (better) value of N vs L per set
        out = []
        for j, v in enumerate(vals):
            other = vals[j + 2] if j < 2 else vals[j - 2]
            out.append(f"\\textbf{{{v}}}" if float(v) < float(other) else v)
        lines.append(f"\\quad {label} & {basis} & " + " & ".join(out) + " \\\\")
lines.append("\\midrule")
lines.append(f"Seeds & & \\multicolumn{{2}}{{c}}{{{d1['N'][1]}}} & \\multicolumn{{2}}{{c}}{{{d1['L'][1]}}} \\\\")
lines.append("\\bottomrule")
lines.append("\\end{tabular}")

with open(OUT, "w", encoding="utf-8") as f:
    f.write("% Generated by figures/scripts/gen_decisions.py from\n")
    f.write("% eaai_v2/results/decision_dev/decision_tables.md (development set). Do not edit.\n")
    f.write("\n".join(lines) + "\n")
print("wrote", OUT)
