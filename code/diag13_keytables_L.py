"""diag13: compact key tables (pilot_L/diag13/key_tables.md) from cells.csv / pairs.csv / struct_flips.csv.
DEVELOPMENT SET, EXPLORATORY."""
import csv, os
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pilot_L", "diag13")
rd = lambda n: list(csv.DictReader(open(f"{OUT}/{n}")))
C = {(r["group"], r["model"], r["metric"], r["cov"], r["alpha"]): r for r in rd("cells.csv")}
P = {(r["group"], r["pair"], r["metric"], r["cov"], r["alpha"], r["seed"]): r for r in rd("pairs.csv")}
F = {(r["group"], r["pair"], r["metric"], r["cov"], r["alpha"]): r for r in rd("struct_flips.csv")}
G6 = ["homog_arch", "het_arch", "homog_girder", "het_girder", "homog_vierendeel", "het_vierendeel"]
COVS = ("c15", "c40", "c100", "ax2"); A3 = ("0.0", "0.5", "1.0")
L = []; w = L.append


def cellp(pr, met, g, c, a, key="mean_diff"):
    r = P[(g, pr, met, c, a, "mean")]; lo, hi = float(r[key.replace("diff", "lo")]), float(r[key.replace("diff", "hi")])
    sg = "".join("-" if float(P[(g, pr, met, c, a, s)][key]) < 0 else "+" for s in "012")
    return f"{float(r[key]):+.4f}{'*' if lo > 0 or hi < 0 else ''} {sg}"


w("### K1. gn P90 over structures (3-seed mean of per-seed P90), alpha = 0 / 0.5 / 1\n")
w("| group | cov | L | Jft | U | N |"); w("|---|---|---|---|---|---|")
for g in G6:
    for c in COVS:
        w(f"| {g} | {c} | " + " | ".join(" / ".join(f"{float(C[(g, m, 'gn', c, a)]['p90_mean']):.3f}" for a in A3) for m in ("L", "Jft", "U", "N")) + " |")
for pr in ("L-Jft", "L-U"):
    for met, key, nm in (("gn", "mean_diff", "mean per-structure difference"), ("gn", "p90_diff", "P90 difference"),
                         ("ebs", "mean_diff", "mean per-structure difference"), ("ebg", "mean_diff", "mean per-structure difference")):
        w(f"\n### K. {pr}, {met}, {nm} (3-seed mean; * = 95 % bootstrap CI over structures excludes 0; signs of seeds 0,1,2; negative = L better)\n")
        w("| group | cov | a=0 | a=0.25 | a=0.5 | a=0.75 | a=1 |" + (" fa |" if met != "gn" else "")); w("|---|---|---|---|---|---|---|" + ("---|" if met != "gn" else ""))
        for g in G6 + ["homog_all", "het_all"]:
            for c in COVS:
                al = ("0.0", "0.25", "0.5", "0.75", "1.0") + (("fa",) if met != "gn" else ())
                w(f"| {g} | {c} | " + " | ".join(cellp(pr, met, g, c, a, key) for a in al) + " |")
w("\n### K. Fraction of structures where L is better (seed-averaged per-structure gn difference), alpha = 0 / 0.5 / 1\n")
w("| group | cov | L vs Jft | L vs U |"); w("|---|---|---|---|")
for g in G6:
    for c in COVS:
        w(f"| {g} | {c} | " + " | ".join(" / ".join(f"{float(P[(g, pr, 'gn', c, a, 'mean')]['frac_A_better']):.2f}" for a in A3) for pr in ("L-Jft", "L-U")) + " |")
w("\n### K. Structure-level seed-stable ranking change: share of structures with L better than the other model in all 3 seeds at the "
  "full symmetric load (c100, alpha 0) AND the other model better in all 3 seeds in the cell; alpha = 0 / 0.5 / 1\n")
w("| group | cov | L->Jft gn | L->Jft ebs | L->U gn | L->U ebs |"); w("|---|---|---|---|---|---|")
for g in G6:
    for c in COVS:
        w(f"| {g} | {c} | " + " | ".join(" / ".join(f"{float(F[(g, pr, met, c, a)]['flip_Aref_to_Bcell_all3']):.2f}" for a in A3)
                                         for pr, met in (("L-Jft", "gn"), ("L-Jft", "ebs"), ("L-U", "gn"), ("L-U", "ebs"))) + " |")
w("\n### K. Decomposition, ebs (fixed per-base scale, all members): median over structures (3-seed mean), f_s / f_a / f(1)\n")
w("| group | cov | L | Jft | U |"); w("|---|---|---|---|---|")
for g in G6:
    for c in COVS:
        w(f"| {g} | {c} | " + " | ".join(" / ".join(f"{float(C[(g, m, 'ebs', c, a)]['med_mean']):.3f}" for a in ("0.0", "fa", "1.0")) for m in ("L", "Jft", "U")) + " |")
w("\n### K. Decomposition, ebg (fixed per-base scale, governing members of the row only): median, f_s / f_a / f(1)\n")
w("| group | cov | L | Jft | U |"); w("|---|---|---|---|---|")
for g in G6:
    for c in COVS:
        w(f"| {g} | {c} | " + " | ".join(" / ".join(f"{float(C[(g, m, 'ebg', c, a)]['med_mean']):.3f}" for a in ("0.0", "fa", "1.0")) for m in ("L", "Jft", "U")) + " |")
w("\n### K. FE scale: median max_e u_FE / U_ref (U_ref = full symmetric uniform load, same total force), alpha = 0 / 0.5 / 1\n")
w("| group | c15 | c40 | c100 | ax2 |"); w("|---|---|---|---|---|")
for g in G6:
    w(f"| {g} | " + " | ".join(" / ".join(f"{float(C[(g, 'FE', 'umax_over_Uref', c, a)]['med_mean']):.2f}" for a in A3) for c in COVS) + " |")
open(f"{OUT}/key_tables.md", "w").write("\n".join(L) + "\n"); print(len(L))
