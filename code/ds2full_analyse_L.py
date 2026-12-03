"""ds2 FULL: tables from the train / development checks (pilot_L/ds2/full_raw), the generation manifests (train / dev design
summaries; sealed splits: counts / attempts / rejections / timings only) and the audit. -> pilot_L/ds2/full_tables.md, full_results.json
usage: ds2full_analyse_L.py"""
import glob, json, os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds2_analyse_L as DA

Y2R = DA.D.Y2R; RAW = f"{Y2R}/pilot_L/ds2/full_raw"; ROOT = "/home/kewei/FEA_ds2"; L = DA.L; q = DA.q; tab = DA.tab
SETS = ["old_homog", "old_het", "train_homog", "train_het", "dev_homog", "dev_het"]; NEW = SETS[2:]
GK = {"arch": ["span", "rise_over_span", "n_panels", "spacing_over_span", "rib_eqdepth_over_span", "rib_h_over_span", "panel_over_ry", "Iz_over_Iy", "J_over_I", "hanger_A_over_rib"],
      "girder": ["span", "span_i", "n_spans", "n_g", "n_x", "deck_width", "line_spacing", "h_over_span_i", "Iz_over_Iy", "J_over_I", "span_i_over_ry"],
      "vierendeel": ["span", "depth_over_span", "n_panels", "panel_over_depth", "deck_width", "main_eqdepth_over_depth", "chord_h_over_depth", "Iz_over_Iy", "J_over_I", "panel_over_ry"]}


def load(fam):
    return {s: [pickle.load(open(f, "rb")) for f in sorted(glob.glob(f"{RAW}/{fam}_{s}_*.pkl"), key=lambda x: int(x.split("_")[-1][:-4]))] for s in SETS}


def main():
    RES = {}; aud = json.load(open(f"{Y2R}/pilot_L/ds2/full_audit.json"))
    L.append("# ds2 FULL regeneration tables (/home/kewei/FEA_ds2). Checks on train (truss_train[::5], 300) and development (truss_test_audit, 400) only; "
             "old = /home/kewei/FEA dev [0:100]. P10 / median / P90.\n")
    rows = [[k, v["n"], v["attempts"], v["rejected"], "; ".join(v["reasons"]) or "–", f"{v['seed_first']}–{v['seed_last']}", f"{v['t_total_h']:.2f}", "yes" if v["sealed"] else ""]
            for k, v in aud["splits"].items()]
    tab("splits: generation (sealed rows: counts / attempts / generator rejections / timings only)", rows, ["family/split", "n", "seeds tried", "rejected", "reasons", "seed range", "CPU-h", "sealed"])
    L.append(f"\naudit: problems {aud['problems'] or 'none'}; seeds tried {aud['n_seeds_tried']} (all distinct); distinct geometry hashes {aud['n_geom_hashes']}, content hashes {aud['n_content_hashes']}; "
             f"overlap with earlier seed ranges {aud['earlier_overlap'] or 'none'}; leftover staged npz {aud['staging_leftover_npz']}")
    for fam in ("arch", "girder", "vierendeel"):
        Dd = load(fam); RES[fam] = {}; L.append(f"\n## {fam}\n"); L.append("checked: " + ", ".join(f"{s} {len(Dd[s])}" for s in SETS))
        gk = GK[fam] + ["steel_kg_m2", "n_nodes", "n_beams", "n_truss"]
        tab("geometry, sections, steel, graph size", [[k] + [q([r["geom"].get(k) for r in Dd[s]]) for s in SETS] for k in gk], ["quantity"] + SETS)
        rows = [[s, len(Dd[s]), f"{max(r['lab_err_N'] for r in Dd[s]):.1e}", f"{max(r['lab_err_qb'] for r in Dd[s]):.1e}", sum(r["n_null"] > 0 for r in Dd[s]),
                 f"{max(r.get('dead_label_err', 0) for r in Dd[s]):.1e}", f"{max(r.get('stored_util_check', 0) for r in Dd[s]):.1e}"] for s in SETS]
        tab("labels and mechanism", rows, ["set", "n", "max err N", "max err beam basic", "with null vector", "dead-label err", "ds2_util_true field err"])
        rows = []
        for s in NEW:
            cs = [r["cases"] for r in Dd[s]]; um = np.array([c["u_true_dl_main"].max() for c in cs])
            rows.append([s, q([c["u_true_live_main"].max() for c in cs]), q([c["u_true_dead_main"] for c in cs]), q(um),
                         f"{int(((um >= 0.5) & (um <= 1)).sum())} / {int((um > 1).sum())} / {int((um < 0.5).sum())}", q([c["u_true_fact_main"].max() for c in cs]),
                         q([r["hl93"]["u_service_main"] for r in Dd[s]]), q([r["hl93"]["u_strength_main"] for r in Dd[s]]), f"{max(r['hl93']['u_strength_main'] for r in Dd[s]):.3f}",
                         q([r["ucode_over_utrue_gov_dl"] for r in Dd[s]]), f"{np.mean([c['gov_main'].mean() for c in cs]):.3f}", q([c["u_transverse_dl_corr"].max() for c in cs])])
        for s in ("old_homog", "old_het"):
            rows.append([s + " (u_code live, old P range)", q([r["cases"]["u_code_live_main"].max() for r in Dd[s]])] + ["–"] * 10)
        tab("utilisation, main members", rows, ["set", "u_true live", "u_true dead", "u_true dead+live (service)", "in [0.5,1] / >1 / <0.5", "1.25DC+1.5DW+1.75 case",
                                                "HL-93 eval service", "HL-93 eval Strength I", "max", "u_code/u_true gov", "share gov. by main", "max transverse u (with corr.)"])
        RES[fam]["u_dl"] = {s: [float(r["cases"]["u_true_dl_main"].max()) for r in Dd[s]] for s in NEW}
        if fam != "girder":
            rows = []
            for s in SETS:
                R = Dd[s]; lw = np.array([r["buck"]["lam_case"].min() for r in R]); row = [s, f"{(lw < 1).sum()} / {(lw < 2).sum()} / {(lw < 4).sum()}; median {np.median(lw):.1f}; min {lw.min():.2f}"]
                if s in NEW:
                    lu = np.array([r["buck"]["lam_uls"].min() for r in R]); ag = np.array([min(r["buck"]["alpha_gen"]) for r in R]); ldc = np.array([r["buck"]["lam_dcase"].min() for r in R])
                    row += [f"median {np.median(ldc):.1f}; min {ldc.min():.2f}", f"min {lu.min():.2f}; median {np.median(lu):.1f}; < 5: {(lu < 5).sum()} (< 4.9: {(lu < 4.9).sum()})",
                            f"{np.median(lu / ag):.4f} (min {np.min(lu / ag):.4f})"]
                else: row += ["–"] * 3
                rows.append(row)
            tab("linearised buckling (n_sub 4)", rows, ["set", "SF worst dataset case: <1/<2/<4", "SF dead + worst case", "α_cr Strength I", "n_sub4 / generator"])
        # steel and het scatter from the generation records (all train / dev structures)
        rows = []; bands = {"arch": [(60, 100), (100, 150)], "girder": [(25, 40), (40, 60), (60, 80)], "vierendeel": [(40, 60), (60, 80), (80, 100)]}[fam]
        for sp in ("truss_train", "truss_test_audit"):
            m = json.load(open(f"{ROOT}/MANIFEST/{fam}_{sp}.json")); dsum = m["design_summary"]
            sp_key = np.array([r["span"] for r in dsum]); sh = np.array([r["steel_homog"] for r in dsum]); sx = np.array([r["steel_het"] for r in dsum])
            rows.append([sp, len(dsum), q(sh, "{:.0f}"), q(sx, "{:.0f}"), q([r["het_logratio"] for r in dsum], "{:.3f}"),
                         ("; ".join(f"{a}-{b} m: {np.median(sh[(sp_key >= a) & (sp_key < b)]):.0f} / {np.median(sx[(sp_key >= a) & (sp_key < b)]):.0f}" for a, b in bands) if fam != "girder" else "see span_i table")])
        tab("steel kg/m² and het scatter (generation records, all train / dev structures)", rows, ["split", "n", "steel homog", "steel het", "het std log(A_het/A_homog)", "by span band (homog / het median)"])
        if fam == "girder":
            rows = []
            for s in NEW:
                R = Dd[s]; si = np.array([r["geom"]["span_i"] for r in R]); st = np.array([r["geom"]["steel_kg_m2"] for r in R])
                rows.append([s] + [f"{np.median(st[(si >= a) & (si < b)]):.0f} (n {int(((si >= a) & (si < b)).sum())})" for a, b in bands])
            tab("girder steel kg/m² by span per span (checked structures; references COMBRI II 172–283 at 30–90 m)", rows, ["set"] + [f"{a}-{b} m" for a, b in bands])
        RES[fam]["geomdist"] = {s: {k: [r["geom"].get(k) for r in Dd[s]] for k in gk} for s in SETS}
    if os.path.exists(f"{Y2R}/pilot_L/ds2/full_hashcheck/hashcheck.json"):
        L.append("\n### hashcheck through the existing loader, --root /home/kewei/FEA_ds2\n"); L.append("```\n" + json.dumps(json.load(open(f"{Y2R}/pilot_L/ds2/full_hashcheck/hashcheck.json")), indent=1)[:1500] + "\n```")
    open(f"{Y2R}/pilot_L/ds2/full_tables.md", "w").write("\n".join(L) + "\n"); json.dump(RES, open(f"{Y2R}/pilot_L/ds2/full_results.json", "w"), default=float)


if __name__ == "__main__":
    main()
