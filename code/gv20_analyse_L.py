"""gv20 tables and figures -> pilot_L/gv20/tables.md, results.json, fig/*.png. usage: gv20_analyse_L.py"""
import glob, json, os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gv20_common_L as G
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = f"{G.Y2R}/pilot_L/gv20"; SETS = ("old_homog", "old_het", "new_homog", "new_het"); FAMS = ("girder", "vierendeel")
L = []; RES = {}


def q(a, f="{:.3g}"):
    a = np.asarray([x for x in a if x is not None and np.isfinite(x)], float)
    return "–" if len(a) == 0 else " / ".join(f.format(v) for v in np.percentile(a, [10, 50, 90]))


def load(fam):
    return {s: [pickle.load(open(f, "rb")) for f in sorted(glob.glob(f"{OUT}/raw/{fam}_{s}_*.pkl"), key=lambda x: int(x.split("_")[-1][:-4]))] for s in SETS}


def tab(title, rows, head):
    L.append(f"\n### {title}\n"); L.append("| " + " | ".join(head) + " |"); L.append("|" + "---|" * len(head))
    for r in rows: L.append("| " + " | ".join(str(x) for x in r) + " |")


def manifest(fam):
    return [json.loads(l) for l in open(f"{OUT}/data/manifest_{fam}.jsonl")]


def old_het_scatter(fam):
    man = {json.loads(l)["file"]: json.loads(l) for l in open(f"/home/kewei/FEA/sprint_x_{fam}_het/truss_test_audit/manifest.jsonl")}
    v = []
    for f in sorted(glob.glob(f"/home/kewei/FEA/sprint_x_{fam}_het/truss_test_audit/*.npz"))[:100]:
        z = np.load(f); m = man.get(os.path.basename(f))
        if m: v.append(float(np.std(np.log(z["beam_A"].astype(float) / m["A_ch"]))))
    return v


def main():
    L.append("# gv20 tables (P10 / median / P90 unless stated; old = truss_test_audit[0:100] development structures)\n")
    for fam in FAMS:
        D = load(fam); RES[fam] = {}; man = manifest(fam); ok = [r for r in man if r["status"] == "ok"]
        L.append(f"\n## {fam}\n"); L.append("counts: " + ", ".join(f"{s} {len(D[s])}" for s in SETS))
        gk = (["span", "span_i", "n_spans", "n_g", "n_x", "deck_width", "line_spacing", "eqdepth_over_span_i", "h_over_span_i", "Iz_over_Iy", "J_over_I",
               "elem_over_ry", "span_i_over_ry", "lb_over_rz", "cross_over_main_Iy", "steel_kg_m2_recalc", "n_nodes", "n_beams", "n_truss"] if fam == "girder" else
              ["span", "depth", "depth_over_span", "n_panels", "panel_over_depth", "deck_width", "width_over_span", "eqdepth_over_depth", "chord_h_over_depth",
               "Iz_over_Iy", "J_over_I", "panel_over_ry", "panel_over_rz", "post_Iz_over_chord_Iy", "steel_kg_m2_recalc", "n_nodes", "n_beams", "n_truss"])
        tab("geometry, sections, graph size", [[k] + [q([r["geom"].get(k) for r in D[s]]) for s in SETS] for k in gk], ["quantity"] + list(SETS))
        if fam == "vierendeel":
            L.append(f"\nthrough (top struts + bracing) / half-through: " + ", ".join(f"{s} {sum(r['geom']['through'] for r in D[s])}/{len(D[s])}" for s in SETS))
        # labels, mechanism
        rows = []
        for s in SETS:
            R = D[s]; rows.append([s, f"{max(r['lab_err_N'] for r in R):.1e}", f"{max(r['lab_err_qb'] for r in R):.1e}", sum(r["n_null"] > 0 for r in R),
                                   f"{np.median([r['ke_ev'][r['n_null']] for r in R]):.1e}", f"{min(r['ke_ev'][r['n_null']] for r in R):.1e}",
                                   f"{max(r.get('dead_label_err', 0) for r in R):.1e}", f"{max(r.get('stored_util_check', 0) for r in R):.1e}"])
        tab("labels (loader FE vs stored) and mechanism", rows, ["set", "max err N", "max err beam basic", "structures with null vector", "smallest non-null scaled eig (median)", "(min)", "dead-label err", "util_true field err"])
        # dataset utilisation
        rows = []
        for s in SETS:
            cs = [r["cases"] for r in D[s]]
            row = [s, q([c["u_code_live"].max() for c in cs]), q([c["u_code_live_main"].max() for c in cs])]
            if s.startswith("new"):
                um = np.array([c["u_true_dl_main"].max() for c in cs])
                row += [q([c["u_true_live_main"].max() for c in cs]), q([c["u_true_dead_main"] for c in cs]), q(um), q([c["u_true_dl"].max() for c in cs]),
                        q([c["u_code_dl_main"].max() for c in cs]), q([c["u_true_fact_main"].max() for c in cs]),
                        f"{int(((um >= 0.5) & (um <= 1)).sum())} / {int((um > 1).sum())} / {int((um < 0.5).sum())}",
                        q([np.median(c["P_tot"] / (c["P_des"] * r["n_ld"])) for c, r in zip(cs, D[s])])]
            else:
                row += ["–"] * 8
            rows.append(row)
        tab("dataset cases (51 per structure): per-structure max utilisation", rows,
            ["set", "u_code live (all)", "u_code live (main)", "u_true live (main)", "u_true dead (main)", "u_true dead+live (main)", "u_true dead+live (all)",
             "u_code dead+live (main)", "u_true 1.25DC+1.5DW+1.75case (main)", "dead+live main in [0.5,1] / >1 / <0.5", "case total / design live total (median case)"])
        RES[fam]["util"] = {s: dict(u_true_dl_main=[float(r["cases"]["u_true_dl_main"].max()) for r in D[s]]) for s in ("new_homog", "new_het")}
        RES[fam]["util"].update({s: dict(u_code_live=[float(r["cases"]["u_code_live"].max()) for r in D[s]]) for s in ("old_homog", "old_het")})
        # governing set
        rows = []
        for s in ("new_homog", "new_het"):
            cs = [r["cases"] for r in D[s]]
            rows.append([s, f"{np.mean([c['gov_main'].mean() for c in cs]):.3f}", f"{np.mean([c['gov_main_corr'].mean() for c in cs]):.3f}",
                         q([c["u_transverse_dl"].max() for c in cs]), q([c["u_transverse_dl_corr"].max() for c in cs]),
                         q([r["ucode_over_utrue_gov_dl"] for r in D[s]])])
        tab("governing member (dead + live dataset cases): main vs transverse; transverse u without / with the dead own-span correction (beam_Mcorr comps 0-2)", rows,
            ["set", "share of cases governed by a main member (all-member max)", "same, with correction", "max transverse u", "max transverse u, with correction", "u_code / u_true at governing (dead+live)"])
        roles = sorted(set(k for r in D["new_homog"] for k in r["ucode_over_utrue_role"]))
        tab("u_code / u_true at the stored case, median per role (new)", [[ro] + [q([r["ucode_over_utrue_role"].get(ro) for r in D[s]]) for s in ("new_homog", "new_het")] for ro in roles],
            ["role", "new_homog", "new_het"])
        # design-level meta
        mh = [r["homog_meta"] for r in ok]; me = [r["het_meta"] for r in ok]
        keys = ["u_main_max", "u_code_env_max", "defl_ratio", "steel_kg_m2", "P_des", "iterations"] + (["rho_ltb_min"] if fam == "girder" else ["amp"])
        rows = [[k, q([m[k] / (1e3 if k == "P_des" else 1) for m in mh]), q([m[k] / (1e3 if k == "P_des" else 1) for m in me])] for k in keys]
        if fam == "vierendeel":
            rows.append(["alpha_cr (generator, n_sub 2)", q([min(m["alpha"]) for m in mh]), q([min(m["alpha"]) for m in me])])
        allroles = sorted(set(k for m in mh for k in m["role_u"]))
        rows += [[f"role u ({ro})", q([m["role_u"].get(ro) for m in mh]), q([m["role_u"].get(ro) for m in me])] for ro in allroles]
        if fam == "girder": rows.append(["box girders (count)", sum(m["params"]["kind"] == "box" for m in mh), "same"])
        rows.append(["het: std log(A_het / A_homog), beams", "–", q([m["logratio_std_beams"] for m in me])])
        rows.append(["het: std log(A_het / A_homog), trusses", "–", q([m["logratio_std_truss"] for m in me])])
        osc = old_het_scatter(fam); rows.append(["old het: std log(A / A_ch), beams (dev manifest)", "–", q(osc)])
        hr = sorted(set(k for m in me for k in m["logA_std_within_role"]))
        rows += [[f"het within-role std log A ({ro})", q([np.std(np.log([1]))]) if False else "–", q([m["logA_std_within_role"].get(ro) for m in me])] for ro in hr]
        rows.append(["het repair iterations", "–", q([m["repair_iterations"] for m in me])])
        tab("design level (generator, Strength I envelope; u_des incl. amplification / LTB / floor-beam deck bending)", rows, ["quantity", "new homog", "new het"])
        # steel by band
        if fam == "girder":
            bands = [(25, 40), (40, 60), (60, 80)]; key = lambda m: m["params"]["span_i"]
        else:
            bands = [(40, 60), (60, 80), (80, 100)]; key = lambda m: m["params"]["span"]
        rows = []
        for nm, ms in (("homog", mh), ("het", me)):
            rows.append([nm] + [f"{np.median([m['steel_kg_m2'] for m in ms if a <= key(m) < b] or [np.nan]):.0f} (n {sum(a <= key(m) < b for m in ms)})" for a, b in bands])
        tab("steel kg/m² (incl. kappa) by " + ("span per span" if fam == "girder" else "span") + " band, median", rows, ["set"] + [f"{a}-{b} m" for a, b in bands])
        # vierendeel buckling
        if fam == "vierendeel":
            rows = []
            for s in SETS:
                R = D[s]; lw = np.array([r["buck"]["lam_case"].min() for r in R]); lm = np.array([np.median(r["buck"]["lam_case"]) for r in R])
                row = [s, f"{(lw < 1).sum()} / {(lw < 2).sum()} / {(lw < 4).sum()}; median {np.median(lw):.1f}; min {lw.min():.2f}", f"{np.median(lm):.0f}"]
                if s.startswith("new"):
                    ld_ = np.array([r["buck"]["lam_dcase"].min() for r in R]); lu = np.array([r["buck"]["lam_uls"].min() for r in R])
                    ag = np.array([min(r["buck"]["alpha_gen"]) for r in R]); lub = np.array([min(r["buck"]["lam_uls_unbraced_floor"]) for r in R])
                    row += [f"median {np.median(ld_):.1f}; min {ld_.min():.2f}", f"min {lu.min():.2f}; median {np.median(lu):.1f}", f"{np.median(lu / ag):.4f} (min {np.min(lu / ag):.4f})",
                            f"min {lub.min():.2f}; median {np.median(lub):.1f}", f"{np.median([r['buck']['lam_dead'] for r in R]):.1f}"]
                    ty = {}
                    for r in R:
                        t = r["buck"]["type_uls"][int(np.argmin(r["buck"]["lam_uls"]))]; ty[t] = ty.get(t, 0) + 1
                    row.append(", ".join(f"{k} {v}" for k, v in sorted(ty.items())))
                else:
                    ty = {}
                    for r in R:
                        t = r["buck"]["type_case"][int(np.argmin(r["buck"]["lam_case"]))]; ty[t] = ty.get(t, 0) + 1
                    row += ["–"] * 5 + [", ".join(f"{k} {v}" for k, v in sorted(ty.items()))]
                rows.append(row)
            tab("Vierendeel linearised buckling (n_sub 4; old: stored supports + x restraint, stab18 variant B)", rows,
                ["set", "SF worst dataset case alone: count <1 / <2 / <4", "SF median case (median)", "SF unfactored dead + worst case", "alpha_cr Strength I (4 arr.)",
                 "alpha n_sub4 / generator n_sub2", "alpha Strength I with floor beams NOT deck-braced", "lambda dead alone (median)", "first mode at governing (new: ULS; old: worst case)"])
            RES[fam]["buck"] = {s: [float(r["buck"]["lam_case"].min()) for r in D[s]] for s in SETS}
            RES[fam]["alpha_uls"] = {s: [float(r["buck"]["lam_uls"].min()) for r in D[s]] for s in ("new_homog", "new_het")}
        # nonlinear
        nl = [pickle.load(open(f, "rb")) for f in sorted(glob.glob(f"{OUT}/nl/{fam}_*.pkl"))]
        if nl:
            cn = list(nl[0]["r"]); rows = []
            for c in cn:
                rr = [r["r"][c] for r in nl]; conv = [x for x in rr if x["converged"]]
                rows.append([c, f"{len(conv)}/{len(rr)}", q([x["amp"] for x in conv], "{:.4f}").replace(" / ", " / "), f"{max(x['amp'] for x in conv):.4f}", q([x["gn"] for x in conv], "{:.4f}"), f"{max(x['gn'] for x in conv):.4f}"])
            tab(f"geometric nonlinearity at design level ({len(nl)} structures, corotational, n_sub 4; main members, u_true)", rows,
                ["case", "converged", "u_NL / u_lin P10 / med / P90", "max", "gn P10 / med / P90", "max gn"])
        # self-weight
        sw = [pickle.load(open(f, "rb")) for f in sorted(glob.glob(f"{OUT}/sw/{fam}_*.pkl"))]
        if sw:
            rows = []; roles = sorted(set(ro for r in sw for ro in r["roles"]))
            for ro in roles:
                dabs, drel = [], []
                for r in sw:
                    sel = r["roles"] == ro
                    if not sel.any(): continue
                    for c in r["arr"]:
                        ua = r["arr"][c]["a"][0][sel][:, [0, 2]].max(1); ub = r["arr"][c]["b"][0][sel].max(1)
                        dabs += list(ub - ua); drel += list((ub - ua) / np.maximum(ua, 1e-9))
                rows.append([ro, q(dabs, "{:+.3f}") + f" (max {max(dabs):+.3f})", q(np.array(drel) * 100, "{:+.1f}") + f" % (max {100 * max(drel):+.0f} %)"])
            gov = []
            for r in sw:
                for c in r["arr"]:
                    m = r["main"]; ua = r["arr"][c]["a"][0][m][:, [0, 2]].max(); ub = r["arr"][c]["b"][0][m].max(); gov.append(ub / ua - 1)
            rows.append(["governing main-member u, (b)/(a) - 1", q(np.array(gov) * 100, "{:+.2f}") + " %", f"max {100 * max(gov):+.2f} %"])
            tab(f"lumped (a) vs distributed (b) steel self-weight, Strength I ({len(sw)} structures; Δu = u_b(ends+mid) - u_a(ends))", rows, ["member type", "absolute Δu", "relative Δu"])
        # generation
        t_pair = [r["t_design"] + r.get("t_het", 0) + (r.get("t_homog", 0) - r["t_design"]) for r in ok]
        t_all = sum(r.get("t_design", 0) + r.get("t_het", 0) + max(r.get("t_homog", 0) - r.get("t_design", 0), 0) for r in man)
        rej = [r for r in man if r["status"] == "rejected"]
        reasons = {}
        for r in rej: reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
        RES[fam]["gen"] = dict(tried=len(man), ok=len(ok), rejected=len(rej), reasons=reasons, t_pair_med=float(np.median(t_pair)), t_pair_p90=float(np.percentile(t_pair, 90)),
                               t_pair_max=float(np.max(t_pair)), t_mean_per_accepted=t_all / len(ok), est_cpu_h_2150=t_all / len(ok) * 2150 / 3600)
        L.append(f"\ngeneration: {RES[fam]['gen']}")
        if fam == "vierendeel":
            rp = [m["params"]["span"] for m in mh]; L.append(f"\nrejected seeds: {len(rej)}; accepted span P10/med/P90 {q(rp)}")
        RES[fam]["steel"] = dict(x=[key(m) for m in mh], homog=[m["steel_kg_m2"] for m in mh], het=[m["steel_kg_m2"] for m in me],
                                 old_x=[r["geom"]["span_i" if fam == "girder" else "span"] for r in D["old_homog"]], old=[r["geom"]["steel_kg_m2_recalc"] for r in D["old_homog"]])
        RES[fam]["geomdist"] = {s: {k: [r["geom"].get(k) for r in D[s]] for k in gk} for s in SETS}
    if os.path.exists(f"{OUT}/lanes.json"):
        ln = json.load(open(f"{OUT}/lanes.json")); rows = []
        for s, R in ln.items():
            for ng in (2, 3, 4):
                RR = [r for r in R if r["n_g"] == ng]
                if RR: rows.append([s, ng, len(RR), q([r["e_out_med"] for r in RR]), q([r["e_out_max"] for r in RR]), q([r["err_dl_max"] for r in RR]), q([r["err_live_max"] for r in RR]), q([r["gov_err_dl"] for r in RR])])
        tab("girder2: HL-93 lane placements vs the sampler span (all lines of a side equal)", rows,
            ["set", "n_g", "n", "energy outside span, median over HL-93 vectors", "max over vectors", "main-member u error of the projection, dead+live (max over vectors)", "same, live only", "governing-u error dead+live"])
    open(f"{OUT}/tables.md", "w").write("\n".join(L) + "\n"); json.dump(RES, open(f"{OUT}/results.json", "w"), default=float)
    figs()


def figs():
    os.makedirs(f"{OUT}/fig", exist_ok=True)
    # steel vs span with references
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    g = RES["girder"]["steel"]; ax[0].scatter(g["x"], g["homog"], s=10, label="girder2 homog"); ax[0].scatter(g["x"], g["het"], s=10, marker="x", label="girder2 het")
    ax[0].scatter(g["old_x"], g["old"], s=8, c="grey", alpha=0.5, label="old homog (same formula)")
    ref = [(36, 172), (57.5, 232), (72.5, 222), (70, 230), (60, 240), (80, 252), (65, 266), (80.5, 276), (77.5, 267), (62, 283), (36, 241), (45, 217), (43.5, 247), (60, 260)]
    ax[0].scatter([r[0] for r in ref], [r[1] for r in ref], marker="*", s=60, c="k", label="composite bridges (COMBRI II; mid of span range)")
    ax[0].set_xlabel("span per span (m)"); ax[0].set_ylabel("steel kg/m² deck"); ax[0].legend(fontsize=7); ax[0].set_title("girder"); ax[0].set_ylim(0, 1200)
    v = RES["vierendeel"]["steel"]; ax[1].scatter(v["x"], v["homog"], s=10, label="vier2 homog"); ax[1].scatter(v["x"], v["het"], s=10, marker="x", label="vier2 het")
    ax[1].scatter(v["old_x"], v["old"], s=8, c="grey", alpha=0.5, label="old homog (same formula)")
    ax[1].set_xlabel("span (m)"); ax[1].set_title("vierendeel (no verified reference)"); ax[1].legend(fontsize=7); ax[1].set_ylim(0, 2000)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig/steel_vs_span.png", dpi=120); plt.close(fig)
    # utilisation CDF
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for i, fam in enumerate(("girder", "vierendeel")):
        U = RES[fam]["util"]
        for s, lab in (("old_homog", "old homog: u_code, live (old P range)"), ("old_het", "old het: u_code, live"), ("new_homog", "new homog: u_true main, dead+live"), ("new_het", "new het: u_true main, dead+live")):
            a = np.sort(list(U[s].values())[0]); ax[i].plot(a, np.arange(1, len(a) + 1) / len(a), label=lab)
        ax[i].axvline(0.5, c="k", lw=0.5); ax[i].axvline(1.0, c="k", lw=0.5); ax[i].set_xscale("log"); ax[i].set_xlabel("per-structure max utilisation over 51 dataset cases")
        ax[i].set_title(fam); ax[i].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig/util_cdf.png", dpi=120); plt.close(fig)
    # vierendeel buckling
    fig, ax = plt.subplots(figsize=(6, 4)); B = RES["vierendeel"]["buck"]
    for s in SETS: a = np.sort(B[s]); ax.plot(a, np.arange(1, len(a) + 1) / len(a), label=f"{s}: worst dataset case alone")
    for s in ("new_homog", "new_het"): a = np.sort(RES["vierendeel"]["alpha_uls"][s]); ax.plot(a, np.arange(1, len(a) + 1) / len(a), "--", label=f"{s}: alpha_cr Strength I")
    ax.set_xscale("log"); ax.axvline(5, c="k", lw=0.5); ax.set_xlabel("buckling load factor"); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(f"{OUT}/fig/vier_buckling_cdf.png", dpi=120); plt.close(fig)
    # geometry
    fig, ax = plt.subplots(2, 4, figsize=(14, 6))
    for row, (fam, keys) in enumerate((("girder", ["span", "span_i", "eqdepth_over_span_i", "n_nodes"]), ("vierendeel", ["span", "depth_over_span", "eqdepth_over_depth", "n_nodes"]))):
        for c, k in enumerate(keys):
            for s in SETS:
                a = [x for x in RES[fam]["geomdist"][s][k] if x is not None]; ax[row, c].hist(a, bins=20, histtype="step", label=s)
            ax[row, c].set_title(f"{fam}: {k}", fontsize=9)
            if k.startswith("eqdepth"): ax[row, c].set_xscale("log")
    ax[0, 0].legend(fontsize=7); fig.tight_layout(); fig.savefig(f"{OUT}/fig/geometry.png", dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()
