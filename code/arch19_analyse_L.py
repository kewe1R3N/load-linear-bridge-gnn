"""arch19 analysis: tables (pilot_L/arch19/tables.md), results.json, figures (pilot_L/arch19/fig/).
Old arches = development arches of stab18 (pilot_L/stab18/raw/{homog,het}_arch_<gi>_n4.pkl, truss_test_audit first 100, edit
state, supports B), read only. arch2 = pilot_L/arch19/raw, nl, sw."""
import glob, json, os, pickle, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
Y2R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); O = f"{Y2R}/pilot_L/arch19"; FIG = f"{O}/fig"
os.makedirs(FIG, exist_ok=True)
sys.path.insert(0, f"{Y2R}/code")
import arch19_gen_L as A

old = {g: [pickle.load(open(f"{Y2R}/pilot_L/stab18/raw/{g}_arch_{i}_n4.pkl", "rb")) for i in range(100)] for g in ("homog", "het")}
new = {g: [pickle.load(open(f, "rb")) for f in sorted(glob.glob(f"{O}/raw/{g}_*.pkl"), key=lambda s: int(s.split("_")[-1][:-4]))] for g in ("homog", "het")}
L = []; R = {}
q = lambda x: np.percentile(np.asarray(x, float), [10, 50, 90])
fmt = lambda x: " / ".join(f"{v:.3g}" for v in q(x))


def T(title, head, rows):
    L.append(f"\n### {title}\n\n| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for r in rows: L.append("| " + " | ".join(str(c) for c in r) + " |")


# ---- geometry
geo_keys = [("span", "span (m)"), ("rise_over_span", "rise / span"), ("n_panels", "panels"), ("spacing_over_span", "rib spacing / span"),
            ("eqdepth_over_span", "rib equiv. depth sqrt(12 Iy/A) / span"), ("depth_over_span", "rib true depth / span"),
            ("tie_h_over_span", "tie true depth / span"), ("rib_r", "rib r_y (m)"), ("slend_panel", "rib L_panel / r_y"),
            ("slend_panel_z", "rib L_panel / r_z"), ("slend_arc", "rib arc / r_y"), ("Iz_over_Iy_rib", "rib Iz / Iy"), ("J_over_I", "J / max(Iy, Iz) (all beams)"),
            ("hanger_A_over_rib", "hanger A / rib A"), ("n_nodes", "nodes"), ("n_beams", "beams"), ("n_truss", "trusses"), ("steel_kg_m2", "steel kg/m2 (incl. kappa)")]
def og(r, k):
    g = r["geom"]
    if k == "rise_over_span": return g["rise"] / g["span"]
    if k == "spacing_over_span": return g["width"] / g["span"]
    if k == "eqdepth_over_span": return g["rib_depth"] / g["span"]
    if k in ("slend_panel_z",): return g["slend_panel"]
    if k in ("Iz_over_Iy_rib", "J_over_I"): return 1.0
    return g.get(k, np.nan)
rows = []
for k, nm in geo_keys:
    rr = [nm]
    for g in ("homog", "het"): rr.append(fmt([og(r, k) for r in old[g]]))
    for g in ("homog", "het"): rr.append(fmt([r["geom"].get(k, np.nan) for r in new[g]]))
    rows.append(rr)
T("Geometry, sections and slenderness (P10 / median / P90)", ["quantity", "old homog", "old het", "arch2 homog", "arch2 het"], rows)
R["geom"] = {nm: {g: q([r["geom"].get(k, np.nan) for r in new[g]]).tolist() for g in new} for k, nm in geo_keys}

# ---- dataset utilisation and SF
def sf_old(r):
    c = r["cases"]; return c["lam_M1"], c["u_lin"]
def sf_new(r):
    c = r["cases"]; return np.asarray(c["lam"]), np.asarray(c["u_lin"])
rows = []; R["sf"] = {}
for src, D, fn in (("old", old, sf_old), ("arch2", new, sf_new)):
    for g in ("homog", "het"):
        lam = [fn(r)[0] for r in D[g]]; ul = [fn(r)[1] for r in D[g]]
        worst = np.array([l.min() for l in lam]); med = np.array([np.median(l) for l in lam]); umx = np.array([u.max() for u in ul])
        allu = np.concatenate(ul)
        if src == "old": pa = {p: np.array([r["pat"][p]["M1_B"][0] * r["pat"][p]["u_lin"] for r in D[g]]) for p in ("a", "b1", "b2")}
        else: pa = {p: np.array([r["pat"][p]["lam"][0] * r["pat"][p]["u_lin"] for r in D[g]]) for p in ("a", "b1", "b2")}
        cnt = lambda x: f"{(x < 1).sum()} / {(x < 2).sum()} / {(x < 4).sum()}"
        rows.append([f"{src} {g}", fmt(allu), fmt(umx), f"{cnt(worst)}; med {np.median(worst):.3g}", f"{np.median(med):.3g}",
                     f"{cnt(pa['a'])}; med {np.median(pa['a']):.3g}", f"{cnt(pa['b1'])}; med {np.median(pa['b1']):.3g}", f"{cnt(pa['b2'])}; med {np.median(pa['b2']):.3g}"])
        R["sf"][f"{src}_{g}"] = dict(u_all=q(allu).tolist(), umax=q(umx).tolist(), sf_worst_med=float(np.median(worst)), sf_worst_min=float(worst.min()),
                                     sf_worst_counts=[int((worst < t).sum()) for t in (1, 2, 4)], sf_median_case=float(np.median(med)),
                                     ucr={p: dict(med=float(np.median(v)), min=float(v.min()), counts=[int((v < t).sum()) for t in (1, 2, 4)]) for p, v in pa.items()})
T("Dataset load cases (51 per structure, linear, real_force_L.util) and buckling safety factors (stab18 definitions; counts SF<1 / <2 / <4 of 100)",
  ["set", "u_lin all cases P10/med/P90", "per-structure max u_lin", "SF worst case", "SF median case (med)", "u_cr a", "u_cr b1", "u_cr b2"], rows)
L.append("\nOld: stab18 (edit state, n_sub 4, supports B, M1). arch2: base state, n_sub 4, stored supports (no mechanism), same element matrices.")

# ---- arch2 design-level
rows = []; R["design"] = {}
for g in ("homog", "het"):
    D = new[g]; a4 = np.array([min(l[0] for l in r["uls"]["lam"]) for r in D]); ag = np.array([min(r["uls"]["alpha_gen"]) for r in D])
    ld = np.array([r["cases"]["lam_dead"].min() for r in D]); dl = np.array([r["dead"]["lam"] for r in D])
    uc = np.array([r["uls"]["u_code"].max() for r in D]); ut = np.array([r["uls"]["u_true_lin"].max() for r in D])
    ty = [r["uls"]["types"][int(np.argmin([l[0] for l in r["uls"]["lam"]]))][0] for r in D]
    from collections import Counter
    rows.append([g, fmt(a4), f"{np.median(a4 / ag):.4f} ({(a4 / ag).min():.3f}-{(a4 / ag).max():.3f})", fmt(dl), fmt(ld), fmt(uc), fmt(ut),
                 ", ".join(f"{k} {v}" for k, v in Counter(ty).most_common())])
    R["design"][g] = dict(alpha_uls_n4=q(a4).tolist(), alpha_min=float(a4.min()), ratio_n4_n2=float(np.median(a4 / ag)), alpha_dead=q(dl).tolist(),
                          sf_dead_plus_worst=q(ld).tolist(), u_code_uls=q(uc).tolist(), u_true_lin_uls=q(ut).tolist(), types=dict(Counter(ty)))
T("arch2 at design level (P10 / median / P90)", ["set", "alpha_cr ULS min of 4 (n_sub 4)", "n_sub 4 / generator n_sub 2", "lambda dead load alone",
  "lambda (dead + worst dataset case)", "max u_code at ULS (linear, label formula)", "max u_true at ULS (linear, W_el)", "first mode at governing ULS"], rows)

# ---- checks
rows = []
for g in ("homog", "het"):
    D = new[g]
    rows.append([g, f"{max(r['lab_err_N'] for r in D):.1e}", f"{max(r['lab_err_qb'] for r in D):.1e}", sum(r["n_null"] for r in D),
                 f"{np.median([r['ke_ev'][0] for r in D]):.1e} ({min(r['ke_ev'][0] for r in D):.1e})",
                 f"{max(r['P_ref'][3] for r in D):.1e}", all(r["P_ref"][4] for r in D)])
T("Checks", ["set", "labels: loader FE vs stored N (max rel)", "beam basic (max rel per component)", "null vectors (sum over 100)",
              "smallest scaled K eigenvalue med (min)", "stored pattern fit residual max", "stored load on loadable nodes only"], rows)
old_null = [r["n_null_S"] for g in old for r in old[g]]
L.append(f"\nOld arches (stab18, stored supports): null vectors per structure = {sorted(set(old_null))} (rigid rotation about the vertical axis).")

# ---- design meta: roles, weights, rejections
man = [json.loads(l) for l in open(f"{O}/data/manifest.jsonl")]
acc = [m for m in man if "homog_meta" in m]; rej = [m for m in man if m["status"] == "rejected"]
rej_span = [A._geometry(m["seed"])[0]["span"] for m in rej]
R["generation"] = dict(tried=len(man), accepted=len(acc), rejected=len(rej), rejected_spans=sorted(rej_span),
                       t_design_med=float(np.median([m["t_design"] for m in acc])), t_het_med=float(np.median([m["t_het"] for m in acc])),
                       t_pair_p90=float(np.percentile([m["t_design"] + m["t_het"] for m in acc], 90)), t_pair_max=float(max(m["t_design"] + m["t_het"] for m in acc)),
                       t_pair_mean_incl_rejects=float(np.mean([m["t_design"] + m.get("t_het", 0) for m in man])))
roles = A.BEAM_ROLES; rows = []
for g, key in (("homog", "homog_meta"), ("het", "het_meta")):
    ru = {r: [m[key]["role_u"].get(r, np.nan) for m in acc] for r in roles if r != "stringer"}
    rows.append([g] + [fmt(v) for v in ru.values()])
T("Max design utilisation per role at ULS (u_des = max(u_code, amplified u_true); cross beams incl. deck bending; P10/med/P90)",
  ["set"] + [r for r in roles if r != "stringer"], rows)
lock = [m["homog_meta"]["lock"] for m in acc]
L.append(f"\nStability-governed (some role raised for alpha_cr) in {sum(bool(x) for x in lock)} / {len(acc)} homog designs; "
         f"alpha_cr exactly at target (< 5.05): {sum(min(m['homog_meta']['alpha']) < 5.05 for m in acc)}.")
het_ls = [m["het_meta"]["logA_std_within_role"] for m in acc]
L.append("Het: std of log(A) within role (median over structures): " + ", ".join(f"{r} {np.nanmedian([h.get(r, np.nan) for h in het_ls]):.2f}" for r in roles if r != "stringer")
         + f"; repair iterations median {np.median([m['het_meta']['repair_iterations'] for m in acc]):.0f}, max {max(m['het_meta']['repair_iterations'] for m in acc)}.")

# ---- NL
nl = [pickle.load(open(f, "rb")) for f in sorted(glob.glob(f"{O}/nl/*.pkl"))]
if nl:
    rows = []; R["nl"] = {}
    for c in ("uls0", "uls1", "uls2", "uls3", "a1", "b1_1"):
        amp = np.array([r["r"][c]["amp"] for r in nl if r["r"][c]["converged"]]); gn = np.array([r["r"][c]["gn"] for r in nl if r["r"][c]["converged"]])
        nf = sum(not r["r"][c]["converged"] for r in nl)
        rows.append([c, len(nl) - nf, nf, f"{np.median(amp):.3f} / {np.percentile(amp, 90):.3f} / {amp.max():.3f}" if len(amp) else "-",
                     f"{np.median(gn):.3f} / {np.percentile(gn, 90):.3f} / {gn.max():.3f}" if len(gn) else "-"])
        R["nl"][c] = dict(n_conv=len(amp), n_fail=nf, amp=[float(np.median(amp)), float(np.percentile(amp, 90)), float(amp.max())] if len(amp) else None,
                          gn=[float(np.median(gn)), float(np.percentile(gn, 90)), float(gn.max())] if len(gn) else None)
    T("Geometric nonlinearity at design level (corotational, n_sub 4, 10 homog + 10 het)", ["case", "converged", "failed",
      "max u_NL / max u_lin (med / P90 / max)", "gn linear vs NL (med / P90 / max)"], rows)
    L.append("\nuls0-3 = 1.35 G + 1.35 LM1 (full both / half both / full L-side / half L-side). a1, b1_1 = stab18 patterns at linear max utilisation 1 without dead load (old-arch reference: stab18 u_cr(a) median 0.44 / 0.52, i.e. most old arches are unstable at that level; nl17 amplification 1.07-1.20 at 0.25-0.5 u_cr).")

# ---- self-weight lumped vs distributed
sw = [pickle.load(open(f, "rb")) for f in sorted(glob.glob(f"{O}/sw/*.pkl"))]
if sw:
    grp = {"rib": ["rib"], "tie": ["tie"], "cross beam / strut / portal": ["cross", "end_cross", "rib_strut", "portal"]}
    rows = []; R["sw"] = {}
    for gname, rl in list(grp.items()) + [("hanger", None), ("diagonal", None)]:
        dabs, drel = [], []
        for r in sw:
            if rl is not None:
                sel = np.isin(r["roles"], rl)
                ua = r["dead_a"][0][sel][:, [0, 2]].max(1) * A.GAMMA; ub = r["dead_b"][0][sel].max(1) * A.GAMMA
                uu = np.max([r["arr"][c]["a"][0][sel][:, [0, 2]].max(1) for c in range(4)], 0)
            else:
                tr = ["hanger"] if gname == "hanger" else ["rib_brace", "deck_brace"]; sel = np.isin(r["troles"], tr)
                ua = r["dead_a"][1][sel] * A.GAMMA; ub = r["dead_b"][1][sel] * A.GAMMA; uu = np.max([r["arr"][c]["a"][1][sel] for c in range(4)], 0)
            dabs += list(ub - ua); drel += list((ub - ua) / uu)
        dabs, drel = np.array(dabs), np.array(drel)
        rows.append([gname, len(dabs), f"{np.median(dabs):.4f} / {np.percentile(dabs, 90):.4f} / {dabs.max():.4f} (min {dabs.min():.4f})",
                     f"{np.median(drel):.3f} / {np.percentile(drel, 90):.3f} / {drel.max():.3f} (min {drel.min():.3f})"])
        R["sw"][gname] = dict(abs=[float(np.median(dabs)), float(np.percentile(dabs, 90)), float(dabs.max())], rel=[float(np.median(drel)), float(np.percentile(drel, 90)), float(drel.max())])
    gov = []
    for r in sw:
        ga = max(max(r["arr"][c]["a"][0][:, [0, 2]].max(), r["arr"][c]["a"][1].max()) for c in range(4))
        gb = max(max(r["arr"][c]["b"][0].max(), r["arr"][c]["b"][1].max()) for c in range(4)); gov.append(gb / ga - 1)
    gov = np.array(gov); R["sw"]["governing_rel_change"] = [float(np.median(gov)), float(np.percentile(gov, 90)), float(gov.max())]
    T("Steel self-weight distributed (b) minus lumped (a): member utilisation under 1.35 x dead load (ends + mid-span for (b), ends for (a))",
      ["member type", "members", "delta u absolute (med / P90 / max)", "delta u / u(ULS, lumped) (med / P90 / max)"], rows)
    L.append(f"\nGoverning ULS utilisation per structure, (b)/(a) - 1: median {np.median(gov):.4f}, P90 {np.percentile(gov, 90):.4f}, max {gov.max():.4f} (20 structures).")

# ---- figures
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for src, D, fn, ls in (("old", old, sf_old, "--"), ("arch2", new, sf_new, "-")):
    for g, col in (("homog", "C0"), ("het", "C1")):
        w = np.sort([fn(r)[0].min() for r in D[g]]); ax[0].plot(w, np.linspace(0, 1, len(w)), ls, color=col, label=f"{src} {g}")
        if src == "old": ua = np.sort([r["pat"]["a"]["M1_B"][0] * r["pat"]["a"]["u_lin"] for r in D[g]])
        else: ua = np.sort([r["pat"]["a"]["lam"][0] * r["pat"]["a"]["u_lin"] for r in D[g]])
        ax[1].plot(ua, np.linspace(0, 1, len(ua)), ls, color=col, label=f"{src} {g}")
        sl = np.sort([(r["geom"]["slend_panel"]) for r in D[g]]); ax[2].plot(sl, np.linspace(0, 1, len(sl)), ls, color=col, label=f"{src} {g}")
for a_, t_ in zip(ax, ("SF vs worst dataset case", "u_cr pattern a (= SF at utilisation 1)", "rib L_panel / r (in-plane)")):
    a_.set_xscale("log"); a_.set_title(t_); a_.set_ylabel("CDF"); a_.grid(alpha=.3); a_.legend(fontsize=8)
for a_ in ax[:2]: a_.axvline(1, color="k", lw=.5); a_.axvline(4, color="r", lw=.5)
plt.tight_layout(); plt.savefig(f"{FIG}/sf_cdf.png", dpi=120); plt.close()
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for g, col in (("homog", "C0"), ("het", "C1")):
    ax[0].scatter([r["geom"]["span"] for r in new[g]], [r["geom"]["steel_kg_m2"] for r in new[g]], s=10, color=col, label=g)
    ax[1].scatter([r["geom"]["span"] for r in new[g]], [min(l[0] for l in r["uls"]["lam"]) for r in new[g]], s=10, color=col, label=g)
ax[0].set_xlabel("span (m)"); ax[0].set_ylabel("steel kg/m2 (incl. kappa)"); ax[0].axhline(380, color="k", lw=.5); ax[0].legend()
ax[1].set_xlabel("span (m)"); ax[1].set_ylabel("alpha_cr at ULS (n_sub 4)"); ax[1].axhline(5, color="r", lw=.5)
plt.tight_layout(); plt.savefig(f"{FIG}/design_vs_span.png", dpi=120); plt.close()

open(f"{O}/tables.md", "w").write("# arch19 tables (generated by code/arch19_analyse_L.py)\n" + "\n".join(L) + "\n")
json.dump(R, open(f"{O}/results.json", "w"), indent=1, default=float)
print("\n".join(L))
