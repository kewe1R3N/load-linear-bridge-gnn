"""split15 Part B tables from <dir>/rows/<TAG>.pkl (split15_diag13_L.py output), next to the R0 numbers of
pilot_L/diag13/cells.csv (L / Jft / U, 3-seed means, and L seed 0). DEVELOPMENT SET, EXPLORATORY, one seed per new model.

  python code/split15_diag13_table_L.py --tags L_R1_s0,Llocal_R1_s0,Lglobal_R1_s0 [--dir pilot_L/split15/diag13]
         [--ref L_R1_s0] [--out pilot_L/split15/diag13/tables.md]

Statistics exactly as diag13_table_L.py: per structure and cell (coverage c, alpha) the metric is averaged over that
cell's loads (3 positions x 2 sides; 2 sides for c100); 'fa' = signed antisymmetric part alone. ebs = eb / max u_FE of
the alpha = 0 (f_s) row of the same base load (fixed per-base scale, all members); ebg = gn * max u_FE(row) / same scale.
Tables: gn P90 over structures at alpha = 0 / 0.25 / 0.5 / 0.75 / 1; ebs and ebg medians f_s / f_a / f(1);
paired mean per-structure differences with a 95 % bootstrap CI (2000 structure resamples, seed 20261114).
"""
import argparse, csv, os, pickle, sys
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("--tags", required=True); ap.add_argument("--dir", default="pilot_L/split15/diag13")
ap.add_argument("--ref", default="L_R1_s0"); ap.add_argument("--out", default="")
ap.add_argument("--r0", default="pilot_L/diag13/cells.csv"); ap.add_argument("--pairs", default="")
A = ap.parse_args()
Y2R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ab = lambda p: p if os.path.isabs(p) else f"{Y2R}/{p}"
D = ab(A.dir); TAGS = A.tags.split(",")
TESTSETS = [f"{h}_{f}" for h in ("homog", "het") for f in ("vierendeel", "arch", "girder")]
G6 = ["homog_arch", "het_arch", "homog_girder", "het_girder", "homog_vierendeel", "het_vierendeel"]
COVS = ("c15", "c40", "c100", "ax2"); ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
V = {}; rows = None; ts_of = None
for t in TAGS:
    d = pickle.load(open(f"{D}/rows/{t}.pkl", "rb")); rows = rows or d["rows"]
    X = {k: [] for k in ("gn", "eb", "umax")}; tl = []
    for ts in TESTSETS:
        for r in d["data"][ts]:
            tl.append(ts); [X[k].append(r[k]) for k in X]
    X = {k: np.array(v) for k, v in X.items()}
    i0 = {(r["layout"], r["side"]): i for i, r in enumerate(d["rows"]) if r["comp"] == "alpha" and r["alpha"] == 0.0}
    den = X["umax"][:, [i0[(r["layout"], r["side"])] for r in d["rows"]]]
    X["ebs"] = X["eb"] / den; X["ebg"] = X["gn"] * X["umax"] / den
    if ts_of is None: ts_of = np.array(tl)
    assert np.array_equal(ts_of, np.array(tl)); V[t] = X
cov_r = np.array([r["cov"] for r in rows]); comp_r = np.array([r["comp"] for r in rows]); al_r = np.array([r["alpha"] for r in rows], float)


def cm(c, a):
    m = cov_r == c
    return m & (comp_r == "fa") if a == "fa" else m & (comp_r == "alpha") & np.isclose(al_r, a)


CELL = {t: {k: {(c, a): V[t][k][:, cm(c, a)].mean(1) for c in COVS for a in ALPHAS + ("fa",)} for k in ("gn", "ebs", "ebg")} for t in TAGS}
GI = {g: np.flatnonzero(ts_of == g) for g in G6}
R0 = {}
if os.path.exists(ab(A.r0)):
    for r in csv.DictReader(open(ab(A.r0))): R0[(r["group"], r["model"], r["metric"], r["cov"], r["alpha"])] = r
astr = lambda a: a if a == "fa" else f"{a:.1f}" if a in (0.0, 0.5, 1.0) else f"{a}"
L = []; w = L.append
w("# split15 Part B: diag13 controlled loads, R1 seed-0 models (DEVELOPMENT SET, EXPLORATORY, one seed)\n")
w(f"Models (tags): {', '.join(TAGS)}. R0 reference columns from `{A.r0}`: L_R0 s0 = hist_L_R0_e75_s0 (seed 0, the seed-matched R0 "
  "counterpart), and L / Jft / U = 3-seed means (R0 sampler for L and Jft; U unit-load trained). R0 and R1 differ in the training "
  "load sampler only (R1 adds one-sided and offset patches).\n")
w("## gn P90 over structures, alpha = 0 / 0.25 / 0.5 / 0.75 / 1\n")
hdr = TAGS + ["L_R0 s0", "L_R0 3s", "Jft_R0 3s", "U 3s"]
w("| group | cov | " + " | ".join(hdr) + " |"); w("|---|---|" + "---|" * len(hdr))


def r0v(g, m, met, c, a, key):
    r = R0.get((g, m, met, c, astr(a)));
    return float(r[key]) if r and r.get(key) not in (None, "") else float("nan")


for g in G6:
    for c in COVS:
        cells = [" / ".join(f"{np.quantile(CELL[t]['gn'][(c, a)][GI[g]], 0.9):.3f}" for a in ALPHAS) for t in TAGS]
        cells += [" / ".join(f"{r0v(g, m, 'gn', c, a, key):.3f}" for a in ALPHAS) for m, key in (("L", "p90_s0"), ("L", "p90_mean"), ("Jft", "p90_mean"), ("U", "p90_mean"))]
        w(f"| {g} | {c} | " + " | ".join(cells) + " |")
for met in ("ebs", "ebg"):
    w(f"\n## Decomposition, {met} medians over structures, f_s / f_a / f(1)\n")
    w("| group | cov | " + " | ".join(hdr) + " |"); w("|---|---|" + "---|" * len(hdr))
    for g in G6:
        for c in COVS:
            cells = [" / ".join(f"{np.median(CELL[t][met][(c, a)][GI[g]]):.3f}" for a in (0.0, "fa", 1.0)) for t in TAGS]
            cells += [" / ".join(f"{r0v(g, m, met, c, a, key):.3f}" for a in (0.0, "fa", 1.0)) for m, key in (("L", "med_s0"), ("L", "med_mean"), ("Jft", "med_mean"), ("U", "med_mean"))]
            w(f"| {g} | {c} | " + " | ".join(cells) + " |")

# paired differences
pairs = [p.split("-") for p in A.pairs.split(",")] if A.pairs else [(t, A.ref) for t in TAGS if t != A.ref]
rng = np.random.default_rng(20261114); NB = 2000
BOOT = {g: rng.choice(len(GI[g]), (NB, len(GI[g]))) for g in G6}
for met, als in (("ebs", (0.0, "fa", 1.0)), ("gn", (0.0, 0.5, 1.0))):
    w(f"\n## Paired mean per-structure difference A - B, {met} (95 % bootstrap CI; * = excludes 0), cells " + " / ".join(map(str, als)) + "\n")
    w("| group | cov | " + " | ".join(f"{a}-{b}" for a, b in pairs) + " |"); w("|---|---|" + "---|" * len(pairs))
    for g in G6:
        for c in COVS:
            cells = []
            for a_, b_ in pairs:
                s = []
                for al in als:
                    dd = CELL[a_][met][(c, al)][GI[g]] - CELL[b_][met][(c, al)][GI[g]]
                    bs = dd[BOOT[g]].mean(1); lo, hi = np.quantile(bs, [0.025, 0.975])
                    s.append(f"{dd.mean():+.4f}{'*' if lo > 0 or hi < 0 else ''}")
                cells.append(" / ".join(s))
            w(f"| {g} | {c} | " + " | ".join(cells) + " |")
out = ab(A.out) if A.out else f"{D}/tables.md"
open(out, "w").write("\n".join(L) + "\n"); print("\n".join(L)); print("written", out)
