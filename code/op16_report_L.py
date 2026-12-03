"""op16 step 3: tables (pilot_L/op16/tables.md, results.json) and figures (pilot_L/op16/fig/) from analysis_rows.pkl.
DEVELOPMENT SET, EXPLORATORY, seed 0, 120 structures."""
import json, os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from op16_analyse_L import MODELS, GROUPS, PAIRS, OUT, FIG, sp, partial_sp, med, plt

R = pickle.load(open(f"{OUT}/analysis_rows.pkl", "rb"))
T = []; RES = {}
MS = {"L_R0": "R0", "L_R1": "R1", "Jft": "R0", "U": "R0"}   # sampler used for the energy axis (U: control, not its own metric)


def col(rows, k): return np.array([x[k] for x in rows], dtype=float)
def by_struct(rows):
    out = {}
    for d in rows: out.setdefault((d["ts"], d["gi"]), []).append(d)
    return out
def grp(rows, g): return [d for d in rows if d["ts"] == g]
def f3(x): return "nan" if not np.isfinite(x) else f"{x:.3f}"
def table(head, rows):
    T.append("| " + " | ".join(head) + " |"); T.append("|" + "---|" * len(head))
    for r in rows: T.append("| " + " | ".join(str(x) for x in r) + " |")
    T.append("")


svd = [d for d in R["dirrows"] if d["kind"] == "svd"]; spl = [d for d in R["dirrows"] if d["kind"] == "split"]
S = by_struct(svd)

# ------------------------------------------------------------------ item 3
def struct_stats(rows, energy="eps"):
    out = {m: dict(rho=[], part=[], part2=[]) for m in MODELS}; out["delta"] = []; out["delta_part"] = []
    for key, rr in by_struct(rows).items():
        lsig = np.log(col(rr, "sig")); kn = col(rr, "kn")
        for m in MODELS:
            lr, le = np.log(col(rr, f"r_{m}")), np.log(col(rr, f"{energy}_{MS[m]}"))
            out[m]["rho"].append(sp(lr, le)); out[m]["part"].append(partial_sp(lr, le, lsig))
            out[m]["part2"].append(partial_sp(lr, le, np.c_[lsig, np.log(col(rr, "r_U"))]))
        dr_ = np.log(col(rr, "r_L_R1")) - np.log(col(rr, "r_L_R0")); de = np.log(col(rr, f"{energy}_R1")) - np.log(col(rr, f"{energy}_R0"))
        out["delta"].append(sp(dr_, de)); out["delta_part"].append(partial_sp(dr_, de, lsig))
    return out


T.append("# op16 tables — DEVELOPMENT SET, EXPLORATORY, seed 0, 120 structures (20 per group)\n")
T.append("## Item 3: per-direction relative operator error r(v) = ||E v|| / ||H v|| (loss-B units) vs training energy eps(v) = v'Cv / tr C\n")
T.append("Spearman per structure, median over the 20 structures of the group. rho = rank corr(log r, log eps); partial = same, controlling log sigma (singular value); "
         "partial2 = controlling log sigma and log r_U (U's error in that direction: a 'direction difficulty' covariate learned without combined loads). "
         "Energy axis: L_R0, Jft, U -> C_R0; L_R1 -> C_R1. U is a CONTROL (its own metric is isotropic). delta = rank corr of log(r_L_R1/r_L_R0) with log(eps_R1/eps_R0) (paired, sigma-free).\n")
rows = []; RES["item3"] = {}
for g in GROUPS + ["all"]:
    rr = svd if g == "all" else grp(svd, g); st = struct_stats(rr); RES["item3"][g] = {}
    line = [g]
    for m in MODELS:
        line += [f3(med(st[m]["rho"])), f3(med(st[m]["part"])), f3(med(st[m]["part2"]))]
        RES["item3"][g][m] = dict(rho=med(st[m]["rho"]), partial_sigma=med(st[m]["part"]), partial_sigma_rU=med(st[m]["part2"]),
                                  frac_partial_neg=float(np.nanmean(np.array(st[m]["part"]) < 0)))
    line += [f3(med(st["delta"])), f"{np.nanmean(np.array(st['delta']) < 0):.2f}", f3(med(st["delta_part"]))]
    RES["item3"][g]["delta"] = dict(median=med(st["delta"]), frac_neg=float(np.nanmean(np.array(st["delta"]) < 0)), partial_sigma=med(st["delta_part"]))
    rows.append(line)
table(["group"] + [f"{m} {k}" for m in MODELS for k in ("rho", "part", "part2")] + ["delta", "frac<0", "delta|sig"], rows)

# sensitivity: raw C, and own vs other sampler for L
st_raw = struct_stats(svd, "epsraw")
T.append("Sensitivity (all 120): raw C (loads not divided by peak nodal load): " + ", ".join(f"{m} partial {f3(med(st_raw[m]['part']))}" for m in MODELS)
         + f", delta {f3(med(st_raw['delta']))}.\n")
RES["item3"]["raw_C"] = {m: med(st_raw[m]["part"]) for m in MODELS}; RES["item3"]["raw_C"]["delta"] = med(st_raw["delta"])
pu = {}
for m in MODELS:
    pu[m] = med([partial_sp(np.log(col(rr, f"ru_{m}")), np.log(col(rr, f"eps_{MS[m]}")), np.log(col(rr, "sig"))) for rr in S.values()])
pu["delta"] = med([sp(np.log(col(rr, "ru_L_R1") / col(rr, "ru_L_R0")), np.log(col(rr, "eps_R1") / col(rr, "eps_R0"))) for rr in S.values()])
RES["item3"]["util_error_partial"] = pu
T.append("Sensitivity (all 120): error measured in utilisation weights instead of loss weights (same directions): " + ", ".join(f"{k} {f3(v)}" for k, v in pu.items()) + "\n")
cross = {}
for m in ("L_R0", "L_R1", "Jft", "U"):
    for sk in ("R0", "R1"):
        v = [partial_sp(np.log(col(rr, f"r_{m}")), np.log(col(rr, f"eps_{sk}")), np.log(col(rr, "sig"))) for rr in S.values()]
        cross[f"{m}~{sk}"] = med(v)
T.append("Own vs other sampler (partial | sigma, all 120): " + ", ".join(f"{k} {f3(v)}" for k, v in cross.items()) + "\n")
RES["item3"]["cross_sampler_partial"] = cross
# pooled
pool = {}
for m in MODELS:
    x = np.log(col(svd, f"r_{m}")); y = np.log(col(svd, f"eps_{MS[m]}") * col(svd, "n"))
    pool[m] = dict(rho=sp(x, y), partial_sigma_rel_kn=partial_sp(x, y, np.c_[np.log(col(svd, "sig_rel")), col(svd, "kn")]))
x = np.log(col(svd, "r_L_R1") / col(svd, "r_L_R0")); y = np.log(col(svd, "eps_R1") / col(svd, "eps_R0")); pool["delta"] = sp(x, y)
RES["item3"]["pooled"] = pool
T.append(f"Pooled over all {len(svd)} svd directions (energy as n*eps, i.e. relative to isotropic): " + ", ".join(f"{m} rho {f3(pool[m]['rho'])} (partial | sigma_rel, k/n {f3(pool[m]['partial_sigma_rel_kn'])})" for m in MODELS)
         + f"; delta {f3(pool['delta'])}.\n")
# delta in the split basis within s and a
for typ in ("s", "a"):
    rr = [d for d in spl if d["typ"] == typ]; v = []
    for q in by_struct(rr).values():
        v.append(sp(np.log(col(q, "r_L_R1") / col(q, "r_L_R0")), np.log(col(q, "eps_R1") / col(q, "eps_R0"))))
    RES["item3"][f"delta_within_{typ}"] = med(v)
T.append(f"delta within subspace (split basis): symmetric {f3(RES['item3']['delta_within_s'])}, antisymmetric {f3(RES['item3']['delta_within_a'])}.\n")

zero = [d for d in svd if d["eps_R0"] * d["n"] < 1e-4 and d["eps_R1"] * d["n"] < 1e-4]
zs = {(d["ts"], d["gi"]) for d in zero}; zall = [d for d in svd if (d["ts"], d["gi"]) in zs]
RES["item3"]["zero_energy"] = dict(n_dirs=len(zero), groups=sorted({d["ts"] for d in zero}), n_structs=len(zs),
                                   r_zero={m: med(col(zero, f"r_{m}")) for m in MODELS}, r_all_same_structs={m: med(col(zall, f"r_{m}")) for m in MODELS},
                                   kn_median=med(col(zero, "kn")))
T.append(f"Directions with (numerically) zero training energy under both R0 and R1 (n*eps < 1e-4): {len(zero)} directions in {len(zs)} structures, all "
         f"{', '.join(sorted({d['ts'] for d in zero}))} (multi-line decks: the samplers load all lines of one side equally, so within-side differences are never excited). "
         "Median r there: " + ", ".join(f"{m} {f3(RES['item3']['zero_energy']['r_zero'][m])}" for m in MODELS)
         + "; all directions of the same structures: " + ", ".join(f"{m} {f3(RES['item3']['zero_energy']['r_all_same_structs'][m])}" for m in MODELS) + ".\n")
# 3b: eigenbasis of the training second moment
T.append("### 3b: directions = eigenvectors of the training second moment C (the loss is sum_k lambda_k ||E u_k||^2 exactly in this basis)\n")
T.append("Range directions only (lambda > 1e-10 lambda_max). Per-structure partial Spearman of log r vs log lambda controlling log ||H u|| (median over structures). "
         "L_R0, Jft, U use C_R0 eigenvectors; L_R1 uses C_R1 eigenvectors (U = control).\n")
rows = []; RES["item3"]["ceig"] = {}
for g in GROUPS + ["all"]:
    line = [g]
    for m, kd, sk in (("L_R0", "ceig0", "R0"), ("L_R1", "ceig1", "R1"), ("Jft", "ceig0", "R0"), ("U", "ceig0", "R0")):
        rr = [d for d in R["dirrows"] if d["kind"] == kd and d["typ"] == "range" and (g == "all" or d["ts"] == g)]
        v = [partial_sp(np.log(col(q, f"r_{m}")), np.log(col(q, f"eps_{sk}")), np.log(col(q, "sig"))) for q in by_struct(rr).values()]
        v0 = [sp(np.log(col(q, f"r_{m}")), np.log(col(q, f"eps_{sk}"))) for q in by_struct(rr).values()]
        line += [f3(med(v0)), f3(med(v))]; RES["item3"]["ceig"][f"{g}|{m}"] = dict(rho=med(v0), partial_gain=med(v))
    rows.append(line)
table(["group"] + [f"{m} {k}" for m in MODELS for k in ("rho", "part")], rows)
T.append("Null space of C (directions the sampler never excites; only multi-line girder decks: the samplers load every line of one deck side identically). "
         "||E P|| / ||H P|| (Frobenius, loss units; in brackets utilisation units) on null(C) vs range(C), median over structures with a null space:\n")
rows = []; RES["item3"]["null"] = {}
for g in ("homog_girder", "het_girder"):
    for sk in ("R0", "R1"):
        rr = [d for d in grp(R["struct"], g) if d[f"null_dim_{sk}"] > 0]
        line = [g, sk, len(rr), f"{med(col(rr, f'null_dim_{sk}') / col(rr, 'n')):.2f}"]
        for m in MODELS:
            line.append(f"{f3(med(col(rr, f'rel_null_{sk}_{m}')))} vs {f3(med(col(rr, f'rel_range_{sk}_{m}')))} ({f3(med(col(rr, f'urel_null_{sk}_{m}')))} vs {f3(med(col(rr, f'urel_range_{sk}_{m}')))})")
        rows.append(line); RES["item3"]["null"][f"{g}|{sk}"] = line[2:]
table(["group", "C", "n struct", "null dim / n"] + [f"{m} null vs range" for m in MODELS], rows)
others = [d for d in R["struct"] if d["null_dim_R0"] > 0 and d["fam"] != "girder"]
T.append(f"Structures outside girder with a null space: {len(others)}.\n")
# sigma-rank terciles and sym/anti table
T.append("### Relative error and training energy by direction class (medians over directions; n*eps: 1 = isotropic share)\n")
rows = []; RES["item3"]["classes"] = {}
for g in ["homog", "het"]:
    for cls, sel in (("svd top third", lambda d: d["kind"] == "svd" and d["kn"] < 1 / 3), ("svd mid third", lambda d: d["kind"] == "svd" and 1 / 3 <= d["kn"] < 2 / 3),
                     ("svd low third", lambda d: d["kind"] == "svd" and d["kn"] >= 2 / 3), ("sym subspace", lambda d: d["kind"] == "split" and d["typ"] == "s"),
                     ("antisym subspace", lambda d: d["kind"] == "split" and d["typ"] == "a")):
        rr = [d for d in R["dirrows"] if d["set"] == g and sel(d)]
        line = [g, cls, len(rr)] + [f3(med(col(rr, f"r_{m}"))) for m in MODELS] + [f3(med(col(rr, f"eps_{s}") * col(rr, "n"))) for s in ("R0", "R1")]
        rows.append(line); RES["item3"]["classes"][f"{g}|{cls}"] = line[2:]
table(["set", "class", "n dir"] + [f"r {m}" for m in MODELS] + ["n*eps R0", "n*eps R1"], rows)
# per family sym/anti
rows = []
for g in GROUPS:
    for typ in ("s", "a"):
        rr = [d for d in spl if d["ts"] == g and d["typ"] == typ]
        rows.append([g, typ] + [f3(med(col(rr, f"r_{m}"))) for m in MODELS] + [f3(med(col(rr, f"eps_{s}") * col(rr, "n"))) for s in ("R0", "R1")])
table(["group", "sub", *[f"r {m}" for m in MODELS], "n*eps R0", "n*eps R1"], rows)
T.append("Longitudinal mirror (x -> 2 x_mid - x, loss-metric SVD within each subspace; geometric map valid for "
         f"{sum(d['x_valid'] for d in R['struct'])}/120 structures):\n")
rows = []; RES["item3"]["xsplit"] = {}
xs_ = [d for d in R["dirrows"] if d["kind"] == "xsplit"]
for g in GROUPS:
    for typ in ("s", "a"):
        rr = [d for d in xs_ if d["ts"] == g and d["typ"] == typ]
        rows.append([g, typ] + [f3(med(col(rr, f"r_{m}"))) for m in MODELS] + [f3(med(col(rr, f"eps_{s_}") * col(rr, "n"))) for s_ in ("R0", "R1")])
        RES["item3"]["xsplit"][f"{g}|{typ}"] = rows[-1][2:]
table(["group", "x-sub", *[f"r {m}" for m in MODELS], "n*eps R0", "n*eps R1"], rows)
T.append("Share of training energy in the longitudinally symmetric subspace (median): " + ", ".join(
    f"{g} R0 {f3(med(col(grp(R['struct'], g), 'xfrac_sym_R0')))} / R1 {f3(med(col(grp(R['struct'], g), 'xfrac_sym_R1')))}" for g in GROUPS) + "\n")
T.append("Share of training energy in the symmetric subspace (median over structures): " + ", ".join(
    f"{g} R0 {f3(med(col(grp(R['struct'], g), 'frac_sym_R0')))} / R1 {f3(med(col(grp(R['struct'], g), 'frac_sym_R1')))} / unit {f3(med(col(grp(R['struct'], g), 'frac_sym_unit')))}" for g in GROUPS) + "\n")

# figure: binned error vs energy
fig, axs = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
for ax, m in zip(axs, MODELS):
    for st_, c_ in (("homog", "C0"), ("het", "C3")):
        rr = [d for d in svd if d["set"] == st_]
        x = np.maximum(np.log10(col(rr, f"eps_{MS[m]}") * col(rr, "n")), -4); y = np.log10(col(rr, f"r_{m}"))
        ax.scatter(x, y, s=2, alpha=.15, color=c_)
        bins = np.quantile(x, np.linspace(0, 1, 11)); idx = np.clip(np.digitize(x, bins[1:-1]), 0, 9)
        ax.plot([np.median(x[idx == i]) for i in range(10)], [np.median(y[idx == i]) for i in range(10)], "-o", color=c_, ms=3, label=st_)
    ax.set_title(f"{m} (energy under {MS[m]}{' - control' if m == 'U' else ''})", fontsize=9); ax.set_xlabel("log10(n * v'Cv / tr C), clipped at -4")
axs[0].set_ylabel("log10 ||E v|| / ||H v||"); axs[0].legend(fontsize=8)
fig.suptitle("op16 item 3: error vs training energy, svd directions (dev set, exploratory, seed 0, 120 structures)", fontsize=9)
fig.tight_layout(); fig.savefig(f"{FIG}/item3_err_vs_energy.png", dpi=130); plt.close(fig)
# figure: delta
fig, ax = plt.subplots(figsize=(4.5, 3.8))
x = np.log10(col(svd, "eps_R1") / col(svd, "eps_R0")); y = np.log10(col(svd, "r_L_R1") / col(svd, "r_L_R0"))
ax.scatter(x, y, s=2, alpha=.2); bins = np.quantile(x, np.linspace(0, 1, 11)); idx = np.clip(np.digitize(x, bins[1:-1]), 0, 9)
ax.plot([np.median(x[idx == i]) for i in range(10)], [np.median(y[idx == i]) for i in range(10)], "-o", color="k", ms=3)
ax.axhline(0, lw=.5, color="grey"); ax.axvline(0, lw=.5, color="grey")
ax.set_xlabel("log10 eps_R1 / eps_R0"); ax.set_ylabel("log10 r(L_R1) / r(L_R0)"); ax.set_title("item 3 paired: R1 vs R0 (dev, seed 0)", fontsize=9)
fig.tight_layout(); fig.savefig(f"{FIG}/item3_delta_R1_R0.png", dpi=130); plt.close(fig)
# figure: error vs sigma rank
fig, ax = plt.subplots(figsize=(5, 3.8))
for m in MODELS:
    kn = col(svd, "kn"); y = np.log10(col(svd, f"r_{m}")); b = np.minimum((kn * 10).astype(int), 9)
    ax.plot(np.arange(10) / 10 + .05, [np.median(y[b == i]) for i in range(10)], "-o", ms=3, label=m)
ax.set_xlabel("normalised singular index k/(n-1) (0 = strongest response)"); ax.set_ylabel("median log10 r"); ax.legend(fontsize=8)
ax.set_title("item 3: error vs singular-value rank (dev, seed 0)", fontsize=9); fig.tight_layout(); fig.savefig(f"{FIG}/item3_err_vs_rank.png", dpi=130); plt.close(fig)

# ------------------------------------------------------------------ item 4
T.append("## Item 4: coherence of column errors: ratio = ||E f||^2 / sum_j f_j^2 ||e_j||^2 (1 = incoherent; up to n_loaded = fully coherent)\n")
T.append("Medians over structures; rel = ||E f|| / ||H f||. 'H' column = same ratio for the true response (coherence of the response itself). Loads: full_ones = 1 on every loadable node; c15/c40/ax2 one-sided (alpha 1) and symmetrised (alpha 0), positions pooled; c100 = full span.\n")
rows = []; RES["item4"] = {}
coh = R["coh"]
for st_ in ("homog", "het"):
    for ln in ("full_ones", "c100_all_a0", "c100_all_a1", "c40", "c15", "ax2"):
        rr = [d for d in coh if d["set"] == st_ and (d["load"] == ln if ln.startswith(("full", "c100")) else d["fam_load"] == ln)]
        line = [st_, ln, f"{med(col(rr, 'n_loaded')):.0f}"] + [f3(med(col(rr, f"ratio_{m}"))) for m in MODELS + ["H"]] + [f3(med(col(rr, f"rel_{m}"))) for m in MODELS]
        rows.append(line); RES["item4"][f"{st_}|{ln}"] = line[2:]
table(["set", "load", "n loaded"] + [f"ratio {m}" for m in MODELS + ["H"]] + [f"rel {m}" for m in MODELS], rows)
rows = []
for g in GROUPS:
    rr = [d for d in coh if d["ts"] == g and d["load"] == "full_ones"]
    rows.append([g] + [f3(med(col(rr, f"ratio_{m}"))) for m in MODELS + ["H"]] + [f3(med(col(rr, f"rel_{m}"))) for m in MODELS])
rows = []
for st_ in ("homog", "het"):
    for ln in ("full_ones", "c100_all_a1", "c40", "c15", "ax2"):
        rr = [d for d in coh if d["set"] == st_ and (d["load"] == ln if ln.startswith(("full", "c100")) else d["fam_load"] == ln)]
        rows.append([st_, ln] + [f3(med(col(rr, f"uratio_{m}"))) for m in MODELS + ["H"]] + [f3(med(col(rr, f"urel_{m}"))) for m in MODELS])
        RES["item4"][f"util|{st_}|{ln}"] = rows[-1][2:]
T.append("Same in utilisation weights (uratio, urel):\n"); table(["set", "load"] + [f"uratio {m}" for m in MODELS + ["H"]] + [f"urel {m}" for m in MODELS], rows)
T.append("full_ones per group:\n"); table(["group"] + [f"ratio {m}" for m in MODELS + ["H"]] + [f"rel {m}" for m in MODELS], rows)
fig, ax = plt.subplots(figsize=(6, 3.6))
lds = ["full_ones", "c40", "c15", "ax2"]
for i, m in enumerate(MODELS):
    ax.bar(np.arange(len(lds)) + i * .2, [med(col([d for d in coh if (d["load"] == l or d["fam_load"] == l)], f"ratio_{m}")) for l in lds], .2, label=m)
ax.set_xticks(np.arange(len(lds)) + .3); ax.set_xticklabels(lds); ax.set_yscale("log"); ax.set_ylabel("||Ef||^2 / diagonal part"); ax.legend(fontsize=8)
ax.set_title("item 4: error coherence across columns (dev, seed 0)", fontsize=9); fig.tight_layout(); fig.savefig(f"{FIG}/item4_coherence.png", dpi=130); plt.close(fig)

# ------------------------------------------------------------------ item 5
T.append("## Item 5: commonality between models (svd directions; medians)\n")
T.append("cos = cosine between error vectors E_A v and E_B v; d = ||(Hhat_A - Hhat_B) v|| / ||H v||; q = d / sqrt(r_A^2 + r_B^2) (1 = unrelated errors, < 1 shared, > 1 opposed).\n")
rows = []; RES["item5"] = {}
classes = (("top third", lambda d: d["kind"] == "svd" and d["kn"] < 1 / 3), ("mid third", lambda d: d["kind"] == "svd" and 1 / 3 <= d["kn"] < 2 / 3),
           ("low third", lambda d: d["kind"] == "svd" and d["kn"] >= 2 / 3), ("sym", lambda d: d["kind"] == "split" and d["typ"] == "s"),
           ("antisym", lambda d: d["kind"] == "split" and d["typ"] == "a"))
for a_, b_ in PAIRS:
    for cls, sel in classes:
        rr = [d for d in R["dirrows"] if sel(d)]
        q = col(rr, f"d_{a_}|{b_}") / np.sqrt(col(rr, f"r_{a_}") ** 2 + col(rr, f"r_{b_}") ** 2)
        line = [f"{a_} vs {b_}", cls, f3(med(col(rr, f"cos_{a_}|{b_}"))), f3(med(col(rr, f"d_{a_}|{b_}"))), f3(med(col(rr, f"r_{a_}"))), f3(med(col(rr, f"r_{b_}"))), f3(med(q))]
        rows.append(line); RES["item5"][f"{a_}|{b_}|{cls}"] = line[2:]
table(["pair", "class", "cos", "d", "r_A", "r_B", "q"], rows)
for fam in ("arch", "girder", "vierendeel"):
    rr = [d for d in svd if d["fam"] == fam]
    RES["item5"][f"cos_by_family_{fam}"] = {f"{a}|{b}": med(col(rr, f"cos_{a}|{b}")) for a, b in PAIRS}
T.append("cos by family (svd, all directions): " + "; ".join(f"{fam}: " + ", ".join(f"{k} {f3(v)}" for k, v in RES['item5'][f'cos_by_family_{fam}'].items()) for fam in ("arch", "girder", "vierendeel")) + "\n")
fig, ax = plt.subplots(figsize=(6, 3.8))
for a_, b_ in PAIRS:
    kn = col(svd, "kn"); y = col(svd, f"cos_{a_}|{b_}"); b = np.minimum((kn * 10).astype(int), 9)
    ax.plot(np.arange(10) / 10 + .05, [np.median(y[b == i]) for i in range(10)], "-o", ms=3, label=f"{a_}~{b_}")
ax.set_xlabel("normalised singular index (0 = strongest)"); ax.set_ylabel("median cos(E_A v, E_B v)"); ax.legend(fontsize=7); ax.axhline(0, lw=.5, color="grey")
ax.set_title("item 5: shared error direction (dev, seed 0)", fontsize=9); fig.tight_layout(); fig.savefig(f"{FIG}/item5_cos_vs_rank.png", dpi=130); plt.close(fig)

# ------------------------------------------------------------------ item 6
T.append("## Item 6: operator prediction tr(E C_T E') vs measured mean squared error (both / tr(H C_T H'), loss-B units)\n")
f6 = R["fam6"]; RES["item6"] = {}
mx = {m: float(np.max(np.abs(col(f6, f"pred_{m}") - col(f6, f"meas_{m}")) / col(f6, f"meas_{m}"))) for m in MODELS}
T.append("Max relative |pred - meas| / meas over all structure x family cells: " + ", ".join(f"{m} {v:.1e}" for m, v in mx.items())
         + " (L_R0, L_R1: measured by direct forward passes; U, Jft: their prediction route is superposition, so the identity is exact by construction).\n")
RES["item6"]["max_rel_pred_vs_meas"] = mx
# compare with diag13 gn on the same structures / rows
d13 = {"L_R0": f"{os.path.dirname(OUT)}/diag13/rows/L0.pkl", "U": f"{os.path.dirname(OUT)}/diag13/rows/U0.pkl", "Jft": f"{os.path.dirname(OUT)}/diag13/rows/Jft0.pkl",
       "L_R1": f"{os.path.dirname(OUT)}/split15/diag13/rows/L_R1_s0.pkl"}
gnmap = {}
for m, p in d13.items():
    z = pickle.load(open(p, "rb")); al_idx = [i for i, x in enumerate(z["rows"]) if x["comp"] == "alpha"]
    for ts, lst in z["data"].items():
        for x in lst: gnmap[(m, ts, x["gi"])] = x["gn"][al_idx]
rows = []; cells = []
for st_ in ("homog", "het"):
    for fam in ("vierendeel", "arch", "girder"):
        for cov in ("c15", "c40", "c100", "ax2"):
            for al in (0.0, 1.0):
                rr = [d for d in f6 if d["set"] == st_ and d["fam"] == fam and d["cov"] == cov and d["alpha"] == al]
                for m in MODELS:
                    pr = med(np.sqrt(col(rr, f"pred_{m}"))); gn = med([np.mean(gnmap[(m, d["ts"], d["gi"])][d["idx"]]) for d in rr])
                    cells.append((st_, fam, cov, al, m, pr, gn))
cellsu = []
for st_ in ("homog", "het"):
    for fam in ("vierendeel", "arch", "girder"):
        for cov in ("c15", "c40", "c100", "ax2"):
            for al in (0.0, 1.0):
                rr = [d for d in f6 if d["set"] == st_ and d["fam"] == fam and d["cov"] == cov and d["alpha"] == al]
                for m in MODELS: cellsu.append(med(np.sqrt(col(rr, f"predu_{m}"))))
rho_all = sp([c[5] for c in cells], [c[6] for c in cells])
within = []
for key in {(c[0], c[1], c[2], c[3]) for c in cells}:
    cc = [c for c in cells if c[:4] == key]; within.append(int(np.argmin([c[5] for c in cc]) == np.argmin([c[6] for c in cc])))
rho_u = sp(cellsu, [c[6] for c in cells]); within_u = []
for i0 in range(0, len(cells), 4):
    within_u.append(int(np.argmin(cellsu[i0:i0 + 4]) == np.argmin([c[6] for c in cells[i0:i0 + 4]])))
RES["item6"]["rho_opRMS_util_vs_gn"] = rho_u; RES["item6"]["best_model_agree_frac_util"] = float(np.mean(within_u))
T.append(f"With the operator error measured in utilisation weights: Spearman {f3(rho_u)}, best-model agreement {np.mean(within_u):.2f}.\n")
RES["item6"]["rho_opRMS_vs_diag13_gn_cells"] = rho_all; RES["item6"]["best_model_agree_frac"] = float(np.mean(within))
T.append(f"Across {len(cells)} (set x family x coverage x alpha x model) cells: Spearman(median operator RMS relative error, median diag13 governing error gn) = {f3(rho_all)}; "
         f"the model ranked best by the operator RMS is also best by gn in {np.mean(within):.2f} of the 48 load cells.\n")
rows = []
for st_ in ("homog", "het"):
    for fam in ("arch", "girder", "vierendeel"):
        for cov in ("c40", "c100"):
            for al in (0.0, 1.0):
                cc = {c[4]: c for c in cells if c[:4] == (st_, fam, cov, al)}
                rows.append([st_, fam, cov, int(al)] + [f"{f3(cc[m][5])} / {f3(cc[m][6])}" for m in MODELS])
T.append("Selected cells, operator RMS rel. error / diag13 gn (medians):\n"); table(["set", "fam", "cov", "alpha"] + MODELS, rows)
# 6b: each model under each training metric
T.append("### 6b: relative error under each training metric, sqrt(tr(E C_S E') / tr(H C_S H')) (median over structures)\n")
rows = []; RES["item6"]["by_metric"] = {}
for g in ["homog", "het"]:
    for sk in ("R0", "R1", "unit"):
        rr = [d for d in R["struct"] if d["set"] == g]
        line = [g, sk] + [f3(med(col(rr, f"relC_{m}_{sk}"))) for m in MODELS]; rows.append(line); RES["item6"]["by_metric"][f"{g}|{sk}"] = line[2:]
table(["set", "metric C_S"] + MODELS, rows)
fig, ax = plt.subplots(figsize=(4.5, 4))
for m, c_ in zip(MODELS, ("C0", "C1", "C2", "C3")):
    cc = [c for c in cells if c[4] == m]; ax.scatter([c[5] for c in cc], [c[6] for c in cc], s=10, color=c_, label=m)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("operator RMS rel. error (median)"); ax.set_ylabel("diag13 gn (median)"); ax.legend(fontsize=8)
ax.set_title("item 6: operator view vs case-level error (dev, seed 0)", fontsize=9); fig.tight_layout(); fig.savefig(f"{FIG}/item6_op_vs_gn.png", dpi=130); plt.close(fig)

# ------------------------------------------------------------------ item 7
T.append("## Item 7a: mechanics of the load directions\n")
T.append("Directions = right singular vectors of the UTILISATION-weighted operator W_util H' restricted to the symmetric (s) / antisymmetric (a) load subspace ('usplit'). "
         "ax = share of the squared utilisation response that is axial (truss N + beam N; bending = My, Mz; torsion has weight 0); ax(loss) = same share in loss-B weights "
         "(axial 1, moments 1/L_ref). gain = ||W_util H v|| for ||v||_2 = 1 (utilisation per N, x1e6); a/s = per-structure ratio of the largest antisymmetric to the largest symmetric gain, "
         "also with v normalised to unit total load ||v||_1 = 1 (a/s L1). top = first direction of the subspace; unif = |1'v|/sqrt(n) of the top symmetric direction.\n")
def tops(rr):
    first = {}
    for d in rr:
        key = (d["ts"], d["gi"])
        if key not in first or d["k"] < first[key]["k"]: first[key] = d
    return list(first.values())
rows = []; RES["item7a"] = {}
for kd in ("usplit", "uxsplit"):
  us = [d for d in R["dirrows"] if d["kind"] == kd]
  for g in GROUPS:
    line = [{"usplit": "transverse", "uxsplit": "longitudinal"}[kd], g]
    for typ in ("s", "a"):
        rr = [d for d in us if d["ts"] == g and d["typ"] == typ]; top = tops(rr)
        line += [f3(med(col(rr, "ax_share"))), f3(med(col(top, "ax_share"))), f3(med(col(top, "ax_share_loss"))), f"{med(col(top, 'gain_util')) * 1e6:.3g}"]
        if typ == "s": line.append(f3(med(col(top, "uniform_overlap"))))
    rat, rat1 = [], []
    for q in by_struct([d for d in us if d["ts"] == g]).values():
        S_ = [d for d in q if d["typ"] == "s"]; A_ = [d for d in q if d["typ"] == "a"]
        if A_:
            rat.append(max(d["gain_util"] for d in A_) / max(d["gain_util"] for d in S_))
            rat1.append(max(d["gain_util_l1"] for d in A_) / max(d["gain_util_l1"] for d in S_))
    line += [f3(med(rat)), f3(med(rat1))]
    rows.append(line); RES["item7a"][f"{kd}|{g}"] = line[2:]
table(["mirror", "group", "s ax all", "s ax top", "s ax(loss) top", "s gain top", "s unif", "a ax all", "a ax top", "a ax(loss) top", "a gain top", "a/s gain", "a/s gain L1"], rows)
# loss-metric directions: axial share in loss weights (what the training loss 'sees')
rows = []
for g in GROUPS:
    line = [g]
    for typ in ("s", "a"):
        rr = [d for d in spl if d["ts"] == g and d["typ"] == typ]; line += [f3(med(col(rr, "ax_share_loss"))), f3(med(col(tops(rr), "ax_share_loss"))), f3(med(col(tops(rr), "ax_share")))]
    rows.append(line)
T.append("Same, on the loss-metric directions ('split'): axial share in loss weights (all / top) and in utilisation weights (top):\n")
table(["group", "s ax(loss) all", "s ax(loss) top", "s ax(util) top", "a ax(loss) all", "a ax(loss) top", "a ax(util) top"], rows)
T.append("Arch: share of squared utilisation response by member role (usplit directions; median over directions; top = first direction of the subspace):\n")
rows = []; ro = R["roles"]; names = sorted({k for d in ro for k in d if k not in ("set", "typ", "k", "ts", "gi", "kind")})
for kd in ("usplit", "uxsplit"):
  for st_ in ("homog", "het"):
    for typ in ("s", "a"):
        for which in ("all", "top"):
            rr = [d for d in ro if d["kind"] == kd and d["set"] == st_ and d["typ"] == typ and (which == "all" or d["k"] == (0 if typ == "s" else d["k"]))]
            if which == "top":
                first = {}
                for d in rr:
                    key = (d["ts"], d["gi"])
                    if key not in first or d["k"] < first[key]["k"]: first[key] = d
                rr = list(first.values())
            rows.append([{"usplit": "transverse", "uxsplit": "longitudinal"}[kd], st_, typ, which] + [f3(med([d.get(k, 0.0) for d in rr])) for k in names])
table(["mirror", "set", "sub", "dirs"] + names, rows)
RES["item7a"]["arch_roles"] = rows
T.append("## Item 7b: error vs stiffness contrast (het groups; homog for reference)\n")
rows = []; RES["item7b"] = {}
for g in GROUPS:
    rr = grp(R["struct"], g)
    line = [g, f3(med(col(rr, "sd_logI"))), f3(med(col(rr, "mean_jump_beam")))]
    for m in ("L_R0", "L_R1", "U"):
        line.append(f3(sp(col(rr, "sd_logI"), col(rr, f"relF_{m}"))))
    mm = [d for d in R["mem"] if d["ts"] == g]
    for m in ("L_R0", "L_R1", "U"):
        q = [d for d in mm if d["model"] == m]; line.append(f3(med(col(q, "rho_rel_jump_beam"))))
    q = [d for d in mm if d["model"] == "L_R1"]; line += [f3(med(col(q, "top10_jump_errshare"))), f3(med(col(q, "top10_jump_respshare")))]
    dd = [d for d in svd if d["ts"] == g]; pj = [sp(col(x, "r_L_R1"), col(x, "jump_w")) for x in by_struct(dd).values()]
    line.append(f3(med(pj)))
    rows.append(line); RES["item7b"][g] = line[1:]
table(["group", "sd log I", "mean beam jump", "rho(sd logI, ||E||/||H||) L_R0", "L_R1", "U", "member rho(rel err, jump) L_R0", "L_R1", "U",
       "L_R1 err share top-10% jump beams", "resp share same beams", "dir rho(r L_R1, resp-weighted jump)"], rows)
hh = {g: med(col(grp(R["struct"], g), "relF_L_R1")) for g in GROUPS}
T.append("||E||_F / ||H||_F (median) L_R1: " + ", ".join(f"{g} {f3(v)}" for g, v in hh.items()) + "\n")
RES["item7b"]["relF_L_R1"] = hh; RES["item7b"]["relF_all"] = {g: {m: med(col(grp(R["struct"], g), f"relF_{m}")) for m in MODELS} for g in GROUPS}
T.append("## Item 7c: reciprocity (FE flexibility at the loadable vertical dofs)\n")
fa = col(R["struct"], "flex_asym"); ka = col(R["struct"], "K_asym")
T.append(f"max |F - F'| / max |F| over 120 structures = {fa.max():.2e} (median {np.median(fa):.2e}); assembled K symmetry max |K - K'| / max |K| = {ka.max():.2e}.\n")
RES["item7c"] = dict(flex_asym_max=float(fa.max()), flex_asym_median=float(np.median(fa)), K_asym_max=float(ka.max()))
ro_ok = [d["role_ok"] for d in R["struct"] if d["role_ok"] is not None]; RES["roles_check"] = dict(n=len(ro_ok), all_match=bool(all(ro_ok)))
T.append(f"Role reconstruction from geometry vs stored het roles: {sum(ro_ok)}/{len(ro_ok)} match.\n")
open(f"{OUT}/tables.md", "w").write("\n".join(T)); json.dump(RES, open(f"{OUT}/results.json", "w"), indent=1, default=float)
print("\n".join(T))
