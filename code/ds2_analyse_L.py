"""ds2 tables and figures -> pilot_L/ds2/tables.md, results.json, fig/*.png. usage: ds2_analyse_L.py"""
import glob, json, os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds2_common_L as D
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = f"{D.Y2R}/pilot_L/ds2"; L = []; RES = {}
FS = {"arch": ["old_homog", "old_het", "arch_homog", "arch_het"], "girder": ["old_homog", "old_het", "uni_homog", "uni_het", "zone_homog", "zone_het"],
      "vierendeel": ["old_homog", "old_het", "vier_homog", "vier_het"]}
MAN = {"arch": ["ds2_arch"], "girder": ["ds2_girder_uni", "ds2_girder_zone"], "vierendeel": ["ds2_vier"]}
REF = [(36, 172), (57.5, 232), (72.5, 222), (70, 230), (60, 240), (80, 252), (65, 266), (80.5, 276), (77.5, 267), (62, 283), (36, 241), (45, 217), (43.5, 247), (60, 260)]
SIZES = "train 1500 / test_audit 400 / test_final 250 (file counts from directory listings) for each of sprint_x_{arch,girder,vierendeel}{,_het}"


def q(a, f="{:.3g}"):
    a = np.asarray([x for x in a if x is not None and np.isfinite(x)], float)
    return "–" if len(a) == 0 else " / ".join(f.format(v) for v in np.percentile(a, [10, 50, 90]))


def tab(title, rows, head):
    L.append(f"\n### {title}\n"); L.append("| " + " | ".join(head) + " |"); L.append("|" + "---|" * len(head))
    for r in rows: L.append("| " + " | ".join(str(x) for x in r) + " |")


def load(fam):
    return {s: [pickle.load(open(f, "rb")) for f in sorted(glob.glob(f"{OUT}/raw/{fam}_{s}_*.pkl"), key=lambda x: int(x.split("_")[-1][:-4]))] for s in FS[fam]}


def old_het_scatter(fam):
    man = {json.loads(l)["file"]: json.loads(l) for l in open(f"/home/kewei/FEA/sprint_x_{fam}_het/truss_test_audit/manifest.jsonl")}; v = []
    for f in sorted(glob.glob(f"/home/kewei/FEA/sprint_x_{fam}_het/truss_test_audit/*.npz"))[:100]:
        m = man.get(os.path.basename(f))
        if m and "A_ch" in m: v.append(float(np.std(np.log(np.load(f)["beam_A"].astype(float) / m["A_ch"]))))
    return v


def nl_rows(dirn, fam, sets, key="r"):
    rows = []
    for s in sets:
        R = [pickle.load(open(f, "rb")) for f in sorted(glob.glob(f"{OUT}/{dirn}/{fam}_{s}_*.pkl"))]
        if not R: continue
        for c in R[0][key]:
            rr = [r[key][c] for r in R]; cv = [x for x in rr if x["converged"]]
            amp = [x["amp"] for x in cv]; gn = [x["gn"] for x in cv]
            rows.append([s, c, f"{len(cv)}/{len(rr)}", q(amp, "{:.3f}"), f"{max(amp):.3f}" if amp else "–", q(gn, "{:.3f}"), f"{max(gn):.3f}" if gn else "–",
                         sum(a > 1.10 for a in amp) + (len(rr) - len(cv)),
                         (q([x["dr_lin_change"] for x in rr], "{:.3f}") if "dr_lin_change" in rr[0] else "")])
    return rows


def main():
    L.append("# ds2 tables (P10 / median / P90 unless stated; old = truss_test_audit[0:100] development structures; same code for old and new)\n")
    L.append(f"Existing set sizes: {SIZES}.\n"); cross = []
    for fam in ("arch", "girder", "vierendeel"):
        Dd = load(fam); S = FS[fam]; new = [s for s in S if not s.startswith("old")]; RES[fam] = {}
        L.append(f"\n## {fam}\n"); L.append("counts: " + ", ".join(f"{s} {len(Dd[s])}" for s in S))
        gk = {"arch": ["span", "rise_over_span", "n_panels", "spacing_over_span", "rib_eqdepth_over_span", "rib_h_over_span", "tie_h_over_span", "panel_over_ry", "rib_arc_over_ry", "Iz_over_Iy", "J_over_I", "hanger_A_over_rib"],
              "girder": ["span", "span_i", "n_spans", "n_g", "n_x", "deck_width", "line_spacing", "main_eqdepth_over_span_i", "h_over_span_i", "Iz_over_Iy", "J_over_I", "span_i_over_ry", "lb_over_rz", "girder_steel_share"],
              "vierendeel": ["span", "depth_over_span", "n_panels", "panel_over_depth", "deck_width", "width_over_span", "main_eqdepth_over_depth", "chord_h_over_depth", "Iz_over_Iy", "J_over_I", "panel_over_ry"]}[fam]
        gk += ["steel_kg_m2", "n_nodes", "n_beams", "n_truss"]
        tab("geometry, sections, slenderness, steel (77 kN/m³ × (1 + κ) for old and new), graph size", [[k] + [q([r["geom"].get(k) for r in Dd[s]]) for s in S] for k in gk], ["quantity"] + S)
        rows = [[s, f"{max(r['lab_err_N'] for r in Dd[s]):.1e}", f"{max(r['lab_err_qb'] for r in Dd[s]):.1e}", sum(r["n_null"] > 0 for r in Dd[s]),
                 f"{np.median([r['ke_ev'][r['n_null']] for r in Dd[s]]):.1e}", f"{max(r.get('dead_label_err', 0) for r in Dd[s]):.1e}"] for s in S]
        tab("labels (loader FE vs stored), mechanism", rows, ["set", "max err N", "max err beam basic", "structures with null vector", "smallest non-null scaled eig (median)", "dead-label err"])
        rows = []
        for s in S:
            cs = [r["cases"] for r in Dd[s]]; row = [s, q([c["u_code_live_main"].max() for c in cs])]
            if s in new:
                um = np.array([c["u_true_dl_main"].max() for c in cs])
                row += [q([c["u_true_live_main"].max() for c in cs]), q([c["u_true_dead_main"] for c in cs]), q(um),
                        f"{int(((um >= 0.5) & (um <= 1)).sum())} / {int((um > 1).sum())} / {int((um < 0.5).sum())}", q([c["u_true_fact_main"].max() for c in cs]),
                        q([r["hl93"]["u_service_main"] for r in Dd[s]]), q([r["hl93"]["u_strength_main"] for r in Dd[s]]), q([r["ucode_over_utrue_gov_dl"] for r in Dd[s]]),
                        f"{np.mean([c['gov_main'].mean() for c in cs]):.3f} / {np.mean([c['gov_main_corr'].mean() for c in cs]):.3f}",
                        q([c["u_transverse_dl"].max() for c in cs]) + " ; " + q([c["u_transverse_dl_corr"].max() for c in cs])]
            else: row += ["–"] * 10
            rows.append(row)
        tab("utilisation, main members (dataset: 51 cases; HL-93 evaluation cases: ds2_hl93eval_L, 12 governing positions)", rows,
            ["set", "u_code live (dataset)", "u_true live", "u_true dead", "u_true dead + live (service)", "in [0.5,1] / >1 / <0.5", "u_true 1.25DC+1.5DW+1.75 case",
             "HL-93 eval service", "HL-93 eval Strength I", "u_code/u_true at governing", "share governed by main (all-member max): without / with own-span corr.",
             "max transverse u: without ; with corr."])
        RES[fam]["u_dl"] = {s: [float(r["cases"]["u_true_dl_main"].max()) for r in Dd[s]] for s in new}
        RES[fam]["u_old"] = {s: [float(r["cases"]["u_code_live_main"].max()) for r in Dd[s]] for s in S if s.startswith("old")}
        if fam != "girder":
            rows = []
            for s in S:
                R = Dd[s]; lw = np.array([r["buck"]["lam_case"].min() for r in R])
                row = [s, f"{(lw < 1).sum()} / {(lw < 2).sum()} / {(lw < 4).sum()}; median {np.median(lw):.1f}; min {lw.min():.2f}"]
                if s in new:
                    ldc = np.array([r["buck"]["lam_dcase"].min() for r in R]); lu = np.array([r["buck"]["lam_uls"].min() for r in R]); ag = np.array([min(r["buck"]["alpha_gen"]) for r in R])
                    row += [f"median {np.median(ldc):.1f}; min {ldc.min():.2f}", f"min {lu.min():.2f}; median {np.median(lu):.1f}", f"{np.median(lu / ag):.4f} (min {np.min(lu / ag):.4f})",
                            (f"min {min(min(r['buck']['lam_uls_unbraced_floor']) for r in R):.2f}" if fam == "vierendeel" else "–")]
                else: row += ["–"] * 4
                rows.append(row)
            tab("linearised buckling (n_sub 4)", rows, ["set", "SF worst dataset case alone: <1 / <2 / <4", "SF dead + worst case", "α_cr Strength I (4 arr.)", "α n_sub4 / generator n_sub2", "α floor beams not deck-braced"])
            RES[fam]["alpha"] = {s: [float(r["buck"]["lam_uls"].min()) for r in Dd[s]] for s in new}
        # design meta from manifests
        rows = []; gen = {}
        for sn in MAN[fam]:
            man = [json.loads(l) for l in open(f"{OUT}/data/manifest_{sn}.jsonl")]; ok = [r for r in man if r["status"] == "ok"]
            mh = [r["homog_meta"] for r in ok]; me = [r["het_meta"] for r in ok]; rej = [r for r in man if r["status"] == "rejected"]
            tp = [r["t_design"] + r.get("t_het", 0) + max(r.get("t_homog", 0) - r["t_design"], 0) for r in ok]
            tall = sum(r.get("t_design", 0) + r.get("t_het", 0) + max(r.get("t_homog", 0) - r.get("t_design", 0), 0) for r in man)
            gen[sn] = dict(tried=len(man), ok=len(ok), rejected=len(rej), reasons=sorted(set(r["reason"] for r in rej)), t_pair_med=float(np.median(tp)),
                           t_pair_max=float(np.max(tp)), est_cpu_h=tall / len(ok) * 2150 / 3600)
            uk = {"arch": "u_true_max", "girder": "u_main_max", "vierendeel": "u_main_max"}[fam]
            for nm, ms in (("homog", mh), ("het", me)):
                r_ = [f"{sn} {nm}", q([m.get(uk) for m in ms]), q([m.get("defl_ratio") for m in ms]), q([m["steel_kg_m2"] for m in ms]), q([m.get("P_des", m.get("params", {}).get("P_des", np.nan)) / 1e3 for m in ms]),
                      q([min(m["alpha"]) for m in ms]) if "alpha" in ms[0] else "–", q([m.get("u_girder_mean") for m in ms]) if fam == "girder" else "–",
                      q([m.get("logratio_std_beams") for m in ms]) if nm == "het" else "–"]
                rows.append(r_)
            if fam == "girder":
                key = lambda m: m["params"]["span_i"]; bands = [(25, 40), (40, 60), (60, 80)]
            elif fam == "arch":
                key = lambda m: m["params"]["span"]; bands = [(60, 100), (100, 150)]
            else:
                key = lambda m: m["params"]["span"]; bands = [(40, 60), (60, 80), (80, 100)]
            RES[fam].setdefault("steel", {})[sn] = dict(x=[key(m) for m in mh], homog=[m["steel_kg_m2"] for m in mh], het=[m["steel_kg_m2"] for m in me],
                                                       bands={f"{a}-{b}": [float(np.median([m["steel_kg_m2"] for m in ms if a <= key(m) < b] or [np.nan])) for ms in (mh, me)] for a, b in bands})
        rows.append(["old het: std log(A/A_ch) (dev manifest)", "", "", "", "", "", "", q(old_het_scatter(fam))])
        tab("design level (generator) and het scatter", rows, ["set", "max design u (main)", "deflection / limit", "steel kg/m²", "P_des kN/node", "α_cr (gen)", "girder mean u / max", "het std log(A_het/A_homog)"])
        rows = [[sn] + [f"{v[0]:.0f} / {v[1]:.0f}" for v in RES[fam]["steel"][sn]["bands"].values()] for sn in MAN[fam]]
        tab("steel kg/m² by span band (median homog / het)" + (" — references (composite multi-girder / twin-girder / box, COMBRI II): 172–283 kg/m² for 30–90 m spans; 390 for 70–175 m" if fam == "girder" else
                                                              (" — reference: Calbe 100 m vertical-hanger arch ≈ 380 kg/m² (arch19 R1)" if fam == "arch" else " — no verified reference")),
            rows, ["set"] + list(next(iter(RES[fam]["steel"].values()))["bands"].keys()))
        RES[fam]["gen"] = gen; L.append(f"\ngeneration: {json.dumps(gen)}")
        nr = nl_rows("nl", fam, new)
        tab("geometric nonlinearity (corotational, n_sub 4, 10 homog + 10 het per set; main members u_true)" + ("; girder rows 'dr' below = continuous deck restraint" if fam == "girder" else ""),
            nr, ["set", "case", "converged", "u_NL/u_lin P10/med/P90", "max", "gn P10/med/P90", "max gn", "n with amp > 1.10 or not converged", ""])
        if fam == "girder":
            tab("girder, continuous deck restraint (u_y, θ_x at all girder nodes and girder mesh sub-nodes)", nl_rows("nl", fam, new, "dr"),
                ["set", "case", "converged", "u_NL/u_lin", "max", "gn", "max gn", "n amp > 1.10 or not conv.", "linear main-u change caused by the restraint"])
            tab("girder, NODAL deck restraint only (u_y, θ_x at girder nodes; first run, superseded)", nl_rows("nl_nodal_restraint", fam, new, "dr"),
                ["set", "case", "converged", "u_NL/u_lin", "max", "gn", "max gn", "n amp > 1.10 or not conv.", "linear main-u change"])
        sw = {s: [pickle.load(open(f, "rb")) for f in sorted(glob.glob(f"{OUT}/sw/{fam}_{s}_*.pkl"))] for s in new}
        rows = []
        for s, R in sw.items():
            if not R: continue
            gov = []; tra = []; mainr = []
            for r in R:
                for c in r["arr"]:
                    m = r["main"]; ua = r["arr"][c]["a"][0][:, [0, 2]].max(1); ub = r["arr"][c]["b"][0].max(1)
                    gov.append(ub[m].max() / ua[m].max() - 1); tra += list((ub - ua)[~m]); mainr += list(((ub - ua) / np.maximum(ua, 1e-9))[m])
            rows.append([s, q(np.array(gov) * 100, "{:+.2f}") + f" (max {100 * max(gov):+.2f}) %", q(np.array(mainr) * 100, "{:+.1f}") + f" (max {100 * max(mainr):+.0f}) %",
                         q(tra, "{:+.3f}") + f" (max {max(tra):+.3f})" if tra else "–"])
        tab("lumped vs distributed steel self-weight (Strength I)", rows, ["set", "governing main u change", "main members, relative Δu", "transverse members, absolute Δu"])
        for s in new:
            R = Dd[s]; cs = [r["cases"] for r in R]
            cross.append([fam, s, q([r["geom"]["span"] for r in R], "{:.0f}"), q([r["geom"]["steel_kg_m2"] for r in R], "{:.0f}"),
                          q([c["u_true_dl_main"].max() for c in cs], "{:.2f}"), q([r["hl93"]["u_strength_main"] for r in R], "{:.2f}"),
                          (f"{min(RES[fam]['alpha'][s]):.1f} / {np.median(RES[fam]['alpha'][s]):.1f}" if fam != "girder" else "–"),
                          sum(r["n_null"] > 0 for r in R), f"{max(r['lab_err_qb'] for r in R):.0e}", q([r["geom"]["n_nodes"] for r in R], "{:.0f}")])
        for s in S[:2]:
            R = Dd[s]; cross.append([fam, s, q([r["geom"]["span"] for r in R], "{:.0f}"), q([r["geom"]["steel_kg_m2"] for r in R], "{:.0f}"),
                                     "u_code live: " + q([r["cases"]["u_code_live_main"].max() for r in R], "{:.2f}"), "–", "–", sum(r["n_null"] > 0 for r in R),
                                     f"{max(r['lab_err_qb'] for r in R):.0e}", q([r["geom"]["n_nodes"] for r in R], "{:.0f}")])
        RES[fam]["geomdist"] = {s: {k: [r["geom"].get(k) for r in Dd[s]] for k in gk} for s in S}
    tab("ACROSS FAMILIES (P10 / median / P90)", cross, ["family", "set", "span", "steel kg/m²", "max u_true dead+live service (dataset, main)", "HL-93 eval Strength I (main)",
                                                       "α_cr Strength I min / median", "null vectors", "label err", "nodes"])
    if os.path.exists(f"{OUT}/lanes.json"):
        ln = json.load(open(f"{OUT}/lanes.json")); rows = []
        for fam, R in ln.items():
            for nl in sorted(set(r["n_lines"] for r in R)):
                RR = [r for r in R if r["n_lines"] == nl]
                for pl in ("p0.0", "p0.15"):
                    rows.append([fam, nl, len(RR), pl, q([r[pl]["span_cov"] for r in RR], "{:.3f}"), q([r[pl]["span_cov_min"] for r in RR], "{:.3f}"),
                                 q([r[pl]["pc_cov"] for r in RR], "{:.3f}"), q([r[pl]["pc_cov_min"] for r in RR], "{:.3f}"), q([r[pl]["excit"] for r in RR], "{:.3f}"), q([r[pl]["excit_min"] for r in RR], "{:.4f}")])
        tab("HL-93 load energy covered by the sampler space (R1, 2000 draws), without (p0.0) and with (p0.15) the optional 'lines' kind", rows,
            ["family", "deck lines", "n", "p_lines", "span coverage (median over HL-93 vectors)", "min", "99.9 % principal-subspace coverage", "min", "excitation hᵀCh/λmax", "min"])
    if os.path.exists(f"{OUT}/compat.json"):
        c = json.load(open(f"{OUT}/compat.json")); L.append("\n### format / hash\n")
        for k, v in c.items():
            if k.startswith("hashcheck"): L.append(f"- {k}: returncode {v['returncode']}, identical = {(v.get('result') or {}).get('identical')}")
            elif isinstance(v, dict) and "files" in v:
                L.append(f"- {k}: files {v['files']}, all existing keys {v['all_keys_present']}, bad dtype {len(v['any_bad_dtype'])}, lines {v['n_lines']}, pattern resid {v['pattern_resid_max']:.1e}, "
                         f"cases {v['n_cases']}/{v['n_cases_ds2']}, kinds {v['kinds']}, forward finite {v['forward_finite']}")
        L.append(f"- neutral key set difference vs vierendeel (excluding gen_het role keys and ds2_zone): {c.get('neutral_keyset_identical_across_families')}")
    open(f"{OUT}/tables.md", "w").write("\n".join(L) + "\n"); json.dump(RES, open(f"{OUT}/results.json", "w"), default=float)
    figs()


def figs():
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    for i, fam in enumerate(("arch", "girder", "vierendeel")):
        for sn, d in RES[fam]["steel"].items():
            ax[i].scatter(d["x"], d["homog"], s=9, label=f"{sn} homog"); ax[i].scatter(d["x"], d["het"], s=9, marker="x", label=f"{sn} het")
        if fam == "girder": ax[i].scatter([r[0] for r in REF], [r[1] for r in REF], marker="*", s=70, c="k", label="composite bridges (COMBRI II, mid-span-range)")
        if fam == "arch": ax[i].scatter([100], [380], marker="*", s=90, c="k", label="Calbe (Tveit)")
        ax[i].set_title(fam); ax[i].set_xlabel("span per span (m)" if fam == "girder" else "span (m)"); ax[i].legend(fontsize=6); ax[i].set_ylabel("steel kg/m²")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig/steel_vs_span.png", dpi=120); plt.close(fig)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    for i, fam in enumerate(("arch", "girder", "vierendeel")):
        for s, a in RES[fam]["u_old"].items(): a = np.sort(a); ax[i].plot(a, np.arange(1, len(a) + 1) / len(a), "--", label=f"{s}: u_code live, old P range")
        for s, a in RES[fam]["u_dl"].items(): a = np.sort(a); ax[i].plot(a, np.arange(1, len(a) + 1) / len(a), label=f"{s}: u_true main, dead + live")
        ax[i].axvline(0.5, c="k", lw=0.5); ax[i].axvline(1, c="k", lw=0.5); ax[i].set_xscale("log"); ax[i].set_title(fam); ax[i].legend(fontsize=6)
        ax[i].set_xlabel("per-structure max utilisation over the 51 dataset cases")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig/util_cdf.png", dpi=120); plt.close(fig)


if __name__ == "__main__":
    main()
