"""arch19 v2 analysis: side-by-side old arches / v1 / v2 -> pilot_L/arch19/v2/tables.md, results.json, fig/."""
import glob, json, os, pickle, sys
from collections import Counter
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
Y2R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); O1 = f"{Y2R}/pilot_L/arch19"; O = f"{O1}/v2"; FIG = f"{O}/fig"
os.makedirs(FIG, exist_ok=True)
key = lambda s: int(s.split("_")[-1][:-4])
old = {g: [pickle.load(open(f"{Y2R}/pilot_L/stab18/raw/{g}_arch_{i}_n4.pkl", "rb")) for i in range(100)] for g in ("homog", "het")}
v1 = {g: [pickle.load(open(f, "rb")) for f in sorted(glob.glob(f"{O1}/raw/{g}_*.pkl"), key=key)] for g in ("homog", "het")}
v2 = {g: [pickle.load(open(f, "rb")) for f in sorted(glob.glob(f"{O}/raw/{g}_*.pkl"), key=key)] for g in ("homog", "het")}
L = []; R = {}
q3 = lambda x: np.percentile(np.asarray(x, float), [10, 50, 90])
fmt = lambda x: " / ".join(f"{v:.3g}" for v in q3(x)) if len(x) else "-"


def T(title, head, rows, note=None):
    L.append(f"\n### {title}\n\n| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for r in rows: L.append("| " + " | ".join(str(c) for c in r) + " |")
    if note: L.append("\n" + note)


def ucr(r, p, src):
    return r["pat"][p]["M1_B"][0] * r["pat"][p]["u_lin"] if src == "old" else r["pat"][p]["lam"][0] * r["pat"][p]["u_lin"]


def g_old(r, k):
    g = r["geom"]
    return {"span": g["span"], "rise_over_span": g["rise"] / g["span"], "spacing_over_span": g["width"] / g["span"],
            "eqdepth_over_span": g["rib_depth"] / g["span"], "slend_panel": g["slend_panel"], "n_panels": g["n_panels"],
            "n_nodes": g["n_nodes"], "n_beams": g["n_beams"], "n_truss": g["n_truss"]}.get(k, np.nan)


# ---------------------------------------------------------------- side by side
rows = []
SETS = [("old", old, "homog"), ("old", old, "het"), ("v1", v1, "homog"), ("v1", v1, "het"), ("v2", v2, "homog"), ("v2", v2, "het")]
head = ["quantity"] + [f"{s} {g}" for s, _, g in SETS]
for k, nm in (("span", "span (m)"), ("rise_over_span", "rise / span"), ("n_panels", "panels"), ("spacing_over_span", "rib spacing / span"),
              ("eqdepth_over_span", "rib equiv. depth / span"), ("depth_over_span", "rib true depth / span"), ("tie_h_over_span", "tie depth / span"),
              ("slend_panel", "rib L_panel / r_y"), ("n_nodes", "nodes"), ("n_beams", "beams"), ("n_truss", "trusses"), ("steel_kg_m2", "steel kg/m2")):
    rows.append([nm] + [fmt([g_old(r, k) if s == "old" else r["geom"].get(k, np.nan) for r in D[g]]) for s, D, g in SETS])
for p in ("a", "b1", "b2"):
    rows.append([f"u_cr {p} (SF at u_lin = 1, label formula), counts <1/<2/<4; median"] +
                [(lambda v: f"{(v < 1).sum()}/{(v < 2).sum()}/{(v < 4).sum()}; {np.median(v):.3g}")(np.array([ucr(r, p, s) for r in D[g]])) for s, D, g in SETS])
rows.append(["alpha_cr at factored design combination, min / median"] + ["-", "-"] +
            [(lambda v: f"{v.min():.2f} / {np.median(v):.2f}")(np.array([min(l[0] for l in r["uls"]["lam"]) for r in D[g]])) for s, D, g in SETS[2:]])
rows.append(["per-structure max u_lin, dataset LIVE cases only (label formula)"] +
            [fmt([r["cases"]["u_lin"].max() for r in D[g]]) if s == "old" else
             fmt([r["cases"]["u_lin"].max() for r in D[g]]) if s == "v1" else fmt([r["cases"]["u_code_live"].max() for r in D[g]]) for s, D, g in SETS])
rows.append(["SF worst dataset case alone, median (min)"] +
            [(lambda v: f"{np.median(v):.3g} ({v.min():.3g})")(np.array([(r["cases"]["lam_M1"] if s == "old" else r["cases"]["lam"]).min() for r in D[g]])) for s, D, g in SETS])
rows.append(["SF dead + worst dataset case, median (min)"] + ["-", "-"] +
            [(lambda v: f"{np.median(v):.3g} ({v.min():.3g})")(np.array([r["cases"]["lam_dead"].min() for r in D[g]])) for s, D, g in SETS[2:]])
rows.append(["null vectors per structure"] + ["1", "1"] + [str(sorted(set(r["n_null"] for r in D[g]))) for s, D, g in SETS[2:]])
rows.append(["label reproduction, loader FE, max rel (beam basic)"] + ["(stab18 4e-10)", ""] + [f"{max(r['lab_err_qb'] for r in D[g]):.1e}" for s, D, g in SETS[2:]])
T("Side by side: old development arches / v1 / v2 (P10 / median / P90 unless stated)", head, rows,
  "Old = stab18 development arches (edit state, supports B). v1, v2 = pilots (base state, stored supports). Design loads: v1 EN 1991-2 LM1 with 1.35 / 1.35; v2 AASHTO HL-93 with Strength I. Dataset live cases: old and v1 use P_RANGE 40-250 kN per node; v2 uses the per-structure design-tied range (0.3-1.3) x P_des.")

# steel by span band
rows = []
for s, D in (("v1", v1), ("v2", v2)):
    for g in ("homog", "het"):
        sp = np.array([r["geom"]["span"] for r in D[g]]); st = np.array([r["geom"]["steel_kg_m2"] for r in D[g]])
        rows.append([f"{s} {g}"] + [f"{(sel := (sp >= lo) & (sp < hi)).sum()}: " + (fmt(st[sel]) if sel.any() else "-") for lo, hi in ((60, 100), (100, 150), (150, 221))])
T("Steel (kg/m2 of deck area between arch planes, incl. kappa = 0.20) by span band: n: P10 / median / P90", ["set", "60-100 m", "100-150 m", "150-220 m"], rows,
  "Only verified reference: Calbe vertical-hanger tied arch, L = 100 m, 530 t / 1390 m2 = 380 kg/m2 [R1, tonnes and area read in the full text]; network arches 143 kg/m2 (not comparable).")

# ---------------------------------------------------------------- v2 dataset utilisation
rows = []; R["dataset"] = {}
for g in ("homog", "het"):
    c = [r["cases"] for r in v2[g]]
    mx = lambda k: np.array([x[k].max() for x in c])
    dl = mx("u_true_dl"); R["dataset"][g] = dict(u_true_dl_max=q3(dl).tolist(), frac_05_10=float(((dl >= 0.5) & (dl <= 1.0)).mean()),
                                                u_code_dl_max=q3(mx("u_code_dl")).tolist(), u_true_live_max=q3(mx("u_true_live")).tolist(),
                                                u_true_dead=q3([x["u_true_dead"] for x in c]).tolist(), u_true_fact_max=q3(mx("u_true_fact")).tolist())
    allc = np.concatenate([x["u_true_dl"] for x in c])
    rows.append([g, fmt(mx("u_true_live")), fmt([x["u_true_dead"] for x in c]), fmt(dl), f"{((dl >= 0.5) & (dl <= 1.0)).sum()} / {(dl > 1).sum()} / {(dl < 0.5).sum()}",
                 fmt(mx("u_code_dl")), fmt(allc), fmt(mx("u_true_fact")),
                 fmt([x["P_tot"][[i for i, k in enumerate(x["kinds"]) if k == "rand_full"]].mean() / (x["P_des"] * x["n_ld"]) for x in c])])
T("v2 dataset utilisation (51 cases per structure, per-structure max unless stated; u_true = true elastic moduli)",
  ["set", "max u, live only", "u dead only (unfactored)", "max u, dead + live", "structures in [0.5, 1.0] / > 1 / < 0.5", "max u_code, dead + live",
   "u_true dead + live, ALL cases", "max u, 1.25DC + 1.5DW + 1.75 live", "rand_full total / design live total"], rows)

# ---------------------------------------------------------------- u_true vs u_code
rows = []; R["util_cmp"] = {}
import arch19_gen_L as A
names = A.BEAM_ROLES
for g in ("homog", "het"):
    rat = {r_: [] for r_ in names}; gov = []
    for r in v2[g]:
        z = np.load(r["file"]); role = z["arch2_beam_role"]; nb = len(role); ut, uc = z["util_true"][:nb], z["util_code"][:nb]
        for i_, r_ in enumerate(names):
            s = (role == i_) & (ut > 1e-6 * ut.max())
            if s.any(): rat[r_] += list(uc[s] / ut[s])
        gov.append(z["util_code"].max() / z["util_true"].max())
        r.setdefault("_u", (r["uls"]["u_code"].max() / r["uls"]["u_true"].max()))
    rows.append([g] + [fmt(rat[r_]) if rat[r_] else "-" for r_ in names if r_ != "stringer"] + [fmt(gov), fmt([r["_u"] for r in v2[g]])])
    R["util_cmp"][g] = {r_: q3(rat[r_]).tolist() for r_ in names if rat[r_]}
T("u_code / u_true (old solid-rectangle formula / true elastic moduli), stored load case: member ratio by role, and governing ratio",
  ["set"] + [r_ for r_ in names if r_ != "stringer"] + ["governing, stored case", "governing, Strength I"], rows,
  "Ratio > 1: the old formula over-states (box strong axis); < 1: under-states (I-section weak axis bending, or axial-dominated members where both agree = 1).")

# ---------------------------------------------------------------- design level, economy
rows = []; R["design"] = {}
for g in ("homog", "het"):
    D = v2[g]; a4 = np.array([min(l[0] for l in r["uls"]["lam"]) for r in D]); ag = np.array([min(r["uls"]["alpha_gen"]) for r in D])
    ut = np.array([r["uls"]["u_true"].max() for r in D]); uc = np.array([r["uls"]["u_code"].max() for r in D])
    ty = Counter(r["uls"]["types"][int(np.argmin([l[0] for l in r["uls"]["lam"]]))][0] for r in D)
    pre_a = np.array([r["meta"]["pre_econ"]["alpha_min"] for r in D]); pre_st = np.array([r["meta"]["pre_econ"]["steel_t"] for r in D])
    post_st = np.array([r["meta"]["steel_t"] for r in D]); udes = np.array([r["meta"]["u_des_max"] for r in D])
    rows.append([g, fmt(a4), f"{np.median(a4 / ag):.4f} ({(a4 / ag).min():.3f})", fmt(pre_a), fmt(ut), fmt(uc), fmt(udes),
                 fmt(1 - post_st / pre_st), ", ".join(f"{k} {v}" for k, v in ty.most_common())])
    R["design"][g] = dict(alpha=q3(a4).tolist(), alpha_min=float(a4.min()), alpha_pre=q3(pre_a).tolist(), u_true=q3(ut).tolist(),
                          u_code=q3(uc).tolist(), steel_saving=q3(1 - post_st / pre_st).tolist(), alpha_le_6=int((a4 < 6).sum()), alpha_gt_10=int((a4 > 10).sum()))
T("v2 design level (Strength I, linear; P10 / median / P90)", ["set", "alpha_cr (n_sub 4)", "n_sub 4 / generator n_sub 2", "alpha_cr before economy",
  "max u_true", "max u_code", "max u_des (sizing)", "steel saved by economy", "first mode"], rows)
man = [json.loads(l) for l in open(f"{O}/data/manifest.jsonl")]
acc = [m for m in man if "homog_meta" in m]; rej = [m for m in man if m["status"] == "rejected"]
rr = []
for nm in ("homog_meta",):
    ru = {r_: [m[nm]["role_u"].get(r_, np.nan) for m in acc] for r_ in names if r_ != "stringer"}
    rr.append(["homog"] + [fmt(v) for v in ru.values()])
T("v2 max design utilisation per role (u_des, incl. amplification and cross-beam deck bending)", ["set"] + [r_ for r_ in names if r_ != "stringer"], rr)
R["generation"] = dict(tried=len(man), accepted=len(acc), rejected=len(rej), reasons=dict(Counter(m.get("reason") for m in rej)),
                       het_attempts=dict(Counter(m.get("het_attempts") for m in acc)),
                       t_design_med=float(np.median([m["t_design"] for m in acc])), t_het_med=float(np.median([m["t_het"] for m in acc])),
                       t_pair_mean=float(np.mean([m["t_design"] + m.get("t_het", 0) for m in man])), t_pair_max=float(max(m["t_design"] + m.get("t_het", 0) for m in man)))
L.append(f"\nGeneration: {len(man)} seeds tried, {len(acc)} accepted, {len(rej)} rejected {dict(Counter(m.get('reason') for m in rej))}; "
         f"het section attempts {dict(Counter(m.get('het_attempts') for m in acc))}; time per pair median {R['generation']['t_design_med'] + R['generation']['t_het_med']:.1f} s, "
         f"mean incl. rejects {R['generation']['t_pair_mean']:.1f} s, max {R['generation']['t_pair_max']:.0f} s.")

# ---------------------------------------------------------------- het scatter, incl. old het reference
oldman = [json.loads(l) for l in open("/home/kewei/FEA/sprint_x_arch_het/truss_test_audit/manifest.jsonl")][:100]
o_all, o_role = [], {"rib": [], "tie": [], "rib_strut": [], "tie_strut": []}
ROLE_OLD = {5: "rib", 6: "tie", 7: "rib_strut", 8: "tie_strut"}
for m in oldman:
    z = np.load(f"/home/kewei/FEA/sprint_x_arch_het/truss_test_audit/{m['file']}"); la = np.log(z["beam_A"] / m["A_ch"]); o_all.append(np.std(la))
    for rid, nm in ROLE_OLD.items():
        s = z["beam_role"] == rid
        if s.sum() > 1: o_role[nm].append(np.std(la[s]))
hm = [m["het_meta"] for m in acc]
rows = [["old het (dev, 100)", f"{np.median(o_all):.3f}", "-", ", ".join(f"{k} {np.median(v):.2f}" for k, v in o_role.items())],
        ["v2 het (100)", f"{np.median([h['logratio_std_beams'] for h in hm]):.3f}", f"{np.median([h['logratio_std_truss'] for h in hm]):.3f}",
         ", ".join(f"{r_} {np.median([h['logA_std_within_role'].get(r_, np.nan) for h in hm]):.2f}" for r_ in names if r_ != "stringer")],
        ["v1 het (100)", "-", "-", "rib 0.16, tie 0.18, others 0.05-0.08 (v1 notes)"]]
T("Het scatter: std of log(A_het / A_homog) over all beams (old: log(A / A_ch)), and within-role std of log A (medians over structures)",
  ["set", "all beams", "all trusses", "within role"], rows,
  "Old het generator: s_role ~ N(0, 0.30) + s_member ~ N(0, 0.25), so the expected total std is 0.39 and the within-role std 0.25. "
  f"v2: s_role 0.30, s_member 0.30, depth 0.10, applied after the plate floor, then repair. Rejected seeds because het repair failed: {sum(m.get('reason') == 'het repair failed' for m in rej)}.")
R["het"] = dict(old_all=float(np.median(o_all)), old_role={k: float(np.median(v)) for k, v in o_role.items()},
                v2_all=float(np.median([h["logratio_std_beams"] for h in hm])))

# ---------------------------------------------------------------- transverse-member correction
rows = []; R["mcorr"] = {}
for g in ("homog", "het"):
    D = v2[g]; tr = set(["cross", "end_cross", "rib_strut", "portal"])
    wo = sum(any(x in tr for x in r["gov"]["without"]) for r in D); wi = sum(any(x in tr for x in r["gov"]["with_"]) for r in D)
    gw = Counter(x for r in D for x in r["gov"]["with_"]); go = Counter(x for r in D for x in r["gov"]["without"])
    over = sum(r["gov"]["transverse_umax_with"] > 1.0 for r in D)
    rows.append([g, wo, wi, fmt([r["gov"]["transverse_umax_without"] for r in D]), fmt([r["gov"]["transverse_umax_with"] for r in D]), over,
                 fmt([r["gov"]["umax_with"].max() / r["gov"]["umax_without"].max() for r in D]), dict(go.most_common(4)), dict(gw.most_common(4))])
    R["mcorr"][g] = dict(gov_without=wo, gov_with=wi, over1=over)
T("Transverse members (cross / end cross / rib strut / portal) with the analytic own-span correction (Strength I, u_true)",
  ["set", "structures governed by a transverse member: without", "with", "max transverse u without", "with", "structures with transverse u > 1 (with)",
   "governing u with / without", "governing role counts without (x4 arrangements)", "with"], rows)

# ---------------------------------------------------------------- NL
nl = [pickle.load(open(f, "rb")) for f in sorted(glob.glob(f"{O}/nl/*.pkl"))]
if nl:
    rows = []; R["nl"] = {}
    for c in ("uls0", "uls1", "uls2", "uls3", "service", "a1", "b1_1"):
        ok = [r["r"][c] for r in nl if r["r"][c]["converged"]]; amp = np.array([x["amp"] for x in ok]); gn = np.array([x["gn"] for x in ok])
        rows.append([c, len(ok), len(nl) - len(ok), f"{np.median(amp):.3f} / {np.percentile(amp, 90):.3f} / {amp.max():.3f}",
                     f"{np.median(gn):.3f} / {np.percentile(gn, 90):.3f} / {gn.max():.3f}"])
        R["nl"][c] = dict(amp=[float(np.median(amp)), float(np.percentile(amp, 90)), float(amp.max())], gn=[float(np.median(gn)), float(np.percentile(gn, 90)), float(gn.max())])
    T("v2 geometric nonlinearity (corotational, n_sub 4, 10 homog + 10 het; u_true)", ["case", "converged", "failed", "u_NL / u_lin max (med / P90 / max)", "gn (med / P90 / max)"], rows,
      "uls0-3 = Strength I (full both / half both / full L / half L); service = 1.0 (DC + DW) + 1.0 HL-93 full; a1, b1_1 = stab18 patterns at linear label-formula utilisation 1 without dead load. v1 values in ../tables.md.")

# ---------------------------------------------------------------- compat
cp = f"{O}/compat.json"
if os.path.exists(cp):
    c = json.load(open(cp)); hc = c.get("hashcheck", {})
    L.append(f"\n### Format compatibility\n\nhashcheck (R0, pilot as sprint_x_arch*): identical = {hc.get('identical')}, items {hc.get('n_items')}; files {c['files']}; "
             f"deck lines {c['n_lines']}; stored pattern on loadable nodes only: {c['loaded_ok_all']}; pattern fit residual max {c['pattern_resid_max']:.1e}; "
             f"extra keys: {', '.join(c['extra_keys'])}; untrained forward finite: {all(x['finite'] for x in c['forward'])}.")

# ---------------------------------------------------------------- figures
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for g, col in (("homog", "C0"), ("het", "C1")):
    for s, D, ls in (("v1", v1, "--"), ("v2", v2, "-")):
        ax[0].scatter([r["geom"]["span"] for r in D[g]], [r["geom"]["steel_kg_m2"] for r in D[g]], s=8, color=col, marker="o" if s == "v2" else "x", label=f"{s} {g}")
        a = np.sort([min(l[0] for l in r["uls"]["lam"]) for r in D[g]]); ax[1].plot(a, np.linspace(0, 1, len(a)), ls, color=col, label=f"{s} {g}")
    d = np.sort([r["cases"]["u_true_dl"].max() for r in v2[g]]); ax[2].plot(d, np.linspace(0, 1, len(d)), color=col, label=f"v2 {g} dead + live (u_true)")
    o = np.sort([r["cases"]["u_lin"].max() for r in old[g]]); ax[2].plot(o, np.linspace(0, 1, len(o)), ":", color=col, label=f"old {g} live (u_code)")
ax[0].axhline(380, color="k", lw=.5); ax[0].set_xlabel("span (m)"); ax[0].set_ylabel("steel kg/m2"); ax[0].legend(fontsize=7)
ax[1].set_xlabel("alpha_cr at factored design combination"); ax[1].axvline(5, color="r", lw=.5); ax[1].set_ylabel("CDF"); ax[1].legend(fontsize=7)
ax[2].set_xlabel("per-structure max utilisation, dataset cases"); ax[2].axvspan(0.5, 1.0, alpha=0.1); ax[2].set_ylabel("CDF"); ax[2].legend(fontsize=7); ax[2].set_xscale("log")
plt.tight_layout(); plt.savefig(f"{FIG}/v2_overview.png", dpi=120); plt.close()
open(f"{O}/tables.md", "w").write("# arch19 v2 tables (generated by code/arch19v2_analyse_L.py)\n" + "\n".join(L) + "\n")
json.dump(R, open(f"{O}/results.json", "w"), indent=1, default=float)
print("\n".join(L))
