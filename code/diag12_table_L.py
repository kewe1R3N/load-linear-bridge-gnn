"""diag12: tables.md from pilot_L/diag12/{A_rank,B_*,C_cost,C_train}.json (whatever exists)."""
import json, os
import numpy as np
Y2R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f"{Y2R}/pilot_L/diag12"
L = []; P = L.append
f = lambda x, d=3: "–" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))
g = lambda x: "–" if x is None else f"{x:.3g}"
FAMS = ("vierendeel", "arch", "girder")

if os.path.exists(f"{OUT}/A_rank.json"):
    A = json.load(open(f"{OUT}/A_rank.json")); S = A["summary"]
    P(f"# A3 (K = {A['K']}, c = {A['c']}, bound K c = {A['bound']})\n")
    P("## Geometry (per family; homog and het share the geometry)\n")
    P("| family | n str | nodes med (min–max) | n_ld med (min–max) | diameter med / P90 / max | loadable-set diam med / max | share pairs > K med / P90 / max | share > K/2 med | FE energy share > K med / P90 / max | FE energy > K/2 med |")
    P("|---|---|---|---|---|---|---|---|---|---|")
    for fm in FAMS:
        o = S[f"fam_{fm}"]
        P(f"| {fm} | {o['n_structures']} | {f(o['n']['median'],0)} ({f(o['n']['min'],0)}–{f(o['n']['max'],0)}) | {f(o['n_ld']['median'],0)} ({f(o['n_ld']['min'],0)}–{f(o['n_ld']['max'],0)}) | "
          f"{f(o['diam']['median'],0)} / {f(o['diam']['P90'],0)} / {f(o['diam']['max'],0)} | {f(o['diam_ld']['median'],0)} / {f(o['diam_ld']['max'],0)} | "
          f"{f(o['share_gtK']['median'])} / {f(o['share_gtK']['P90'])} / {f(o['share_gtK']['max'])} | {f(o['share_gtK2']['median'])} | "
          f"{g(o['fe_energy_share_gtK']['median'])} / {g(o['fe_energy_share_gtK']['P90'])} / {g(o['fe_energy_share_gtK']['max'])} | {g(o['fe_energy_share_gtK2']['median'])} |")
    P("\nDiameter histograms: " + "; ".join(f"{fm}: {S[f'fam_{fm}']['diam_hist']}" for fm in FAMS) + "\n")
    P("## Verification of the algebraic form (max over all structures and 3 seeds)\n")
    v = S["homog_all"]["verify"]; v2 = S["het_all"]["verify"]
    P(f"- explicit float64 operator vs GNNLoadLin.influence (max |diff| / max |H|): {g(max(v['explicit_vs_influence'], v2['explicit_vs_influence']))}")
    P(f"- telescoping identity H - H_loc = sum_k X_k Y_k residual: {g(max(v['telescoping'], v2['telescoping']))}")
    P(f"- max |H_loc| on (DOF, member) pairs with distance > K: {g(max(v['Hloc_far_max'], v2['Hloc_far_max']))}")
    P(f"- max numerical rank of a single virtual-node term X_k Y_k: {max(v['term_rank_max'], v2['term_rank_max'])}\n")
    P("## Far-field blocks (rectangular, best prefix/suffix; rows = weighted member rows, torsion excluded)\n")
    P("Columns: ldz = downward loads at loadable nodes; alldof = all free translational DOFs. Ranks: med / P90 / max over structures (model: over structures x 3 seeds).\n")
    P("| family | block | n str with block | cols med / max | rows med / max | min side med / max | min side > bound | FE rank 1e-6 | FE rank 1e-3 | FE eff 99 % | FE eff 99.9 % | LOADLIN rank 1e-6 | LOADLIN rank 1e-3 | LOADLIN eff 99 % | LOADLIN eff 99.9 % | FE eff99 > bound | FE full rank 1e-6 | LOADLIN full rank 1e-6 |")
    P("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    st = lambda d: "–" if not d.get("n") else f"{f(d['median'],1)} / {f(d['P90'],0)} / {f(d['max'],0)}"
    for gname in [f"fam_{fm}" for fm in FAMS] + ["homog_all", "het_all"]:
        o = S[gname]
        for bk in ("ldz_tau8", "ldz_tau4", "alldof_tau8", "alldof_tau4"):
            x = o[bk]
            if not x["n_with_block"]: P(f"| {gname} | {bk} | 0 |" + " – |" * 15); continue
            P(f"| {gname} | {bk} | {x['n_with_block']} | {f(x['n_cols']['median'],0)} / {f(x['n_cols']['max'],0)} | {f(x['n_rows']['median'],0)} / {f(x['n_rows']['max'],0)} | "
              f"{f(x['minside']['median'],0)} / {f(x['minside']['max'],0)} | {f(x['frac_minside_gt_bound'])} | {st(x['fe_rank_1e-06'])} | {st(x['fe_rank_0.001'])} | {st(x['fe_eff_0.99'])} | {st(x['fe_eff_0.999'])} | "
              f"{st(x['model_rank_1e-06'])} | {st(x['model_rank_0.001'])} | {st(x['model_eff_0.99'])} | {st(x['model_eff_0.999'])} | {f(x['frac_fe_eff_0.99_gt_bound'])} | {f(x['frac_fe_full_rank_1e-06'])} | {f(x['frac_model_full_rank_1e-06'])} |")
    P("\nLOADLIN ldz far-block relative error ||B_model - B_FE||_F / ||B_FE||_F (med / P90 / max over structures x seeds): " +
      "; ".join(f"{gn} {bk}: " + " / ".join(g(S[gn][bk]['model_block_relerr'][kk]) for kk in ('median', 'P90', 'max')) for gn in ("homog_all", "het_all") for bk in ("ldz_tau8", "ldz_tau4") if S[gn][bk]["n_with_block"]) + "\n")

KEYS = ["LOADLIN_s0", "LOADLIN_s1", "LOADLIN_s2", "F0unit_s0", "F0unit_s1", "F0unit_s2", "NGO_s0"]
Bs = {k: json.load(open(f"{OUT}/B_{k}.json"))["summary"] for k in KEYS if os.path.exists(f"{OUT}/B_{k}.json")}
if Bs:
    P("# B: unit-response error vs hop distance (utilisation-weighted, torsion excluded)\n")
    fams = {"LOADLIN": [k for k in Bs if k.startswith("LOADLIN")], "F0unit": [k for k in Bs if k.startswith("F0unit")], "NGO": [k for k in Bs if k.startswith("NGO")]}
    groups = ["homog_all", "het_all"] + [f"{h}_{fm}" for h in ("homog", "het") for fm in FAMS]
    bins = list(next(iter(Bs.values()))["homog_all"]["by_dist"])
    def ms(vals, d=3):
        vals = [v for v in vals if v is not None]
        if not vals: return "–"
        return f"{np.mean(vals):.{d}f}" + (f" ({min(vals):.{d}f}–{max(vals):.{d}f})" if len(vals) > 1 else "")
    for gname in groups:
        o0 = Bs[KEYS[0]][gname]
        P(f"## {gname} ({o0['n_structures']} structures, {o0['n_entries']} weighted entries)\n")
        P("| quantity | model | " + " | ".join(bins) + " |"); P("|---|---|" + "---|" * len(bins))
        P("| entry share | – | " + " | ".join(f"{o0['by_dist'][b]['entry_share']:.3f}" for b in bins) + " |")
        P("| FE energy share | – | " + " | ".join(f"{o0['by_dist'][b]['energy_share']:.4f}" for b in bins) + " |")
        P("| n str with bin | – | " + " | ".join(str(o0['by_dist'][b]['n_structures_with_bin']) for b in bins) + " |")
        for q, lab in (("relerr_pooled", "block rel. err (pooled)"), ("relerr_median", "block rel. err (median str)"), ("err_share", "share of sq. error")):
            for mn, ks in fams.items():
                if ks: P(f"| {lab} | {mn} | " + " | ".join(ms([Bs[k][gname]['by_dist'][b][q] for k in ks]) for b in bins) + " |")
        P("")
    P("## Per-structure operator error ||E||_F/||H||_F (median; mean over seeds, range)\n")
    for tag in ("by_diam", "by_nld"):
        for gname in ("homog_all", "het_all"):
            bb = list(Bs[KEYS[0]][gname][tag])
            P(f"**{gname}, {tag}**\n"); P("| model | all | " + " | ".join(f"{b} (n={Bs[KEYS[0]][gname][tag][b]['n']})" for b in bb) + " |"); P("|---|---|" + "---|" * len(bb))
            for mn, ks in fams.items():
                if ks: P(f"| {mn} | {ms([Bs[k][gname]['op_relerr']['median'] for k in ks])} | " + " | ".join(ms([Bs[k][gname][tag][b].get('median') for k in ks]) for b in bb) + " |")
            P("")
    P("Cross-check with diag10 D2(iv) (pooled per-node ||eps_j||/||q_j||, median): " + "; ".join(
        f"{k} {gname} {Bs[k][gname]['unit_rel_pooled']['median']:.4f}" for k in Bs for gname in ("homog_all", "het_all") if "unit_rel_pooled" in Bs[k][gname]) + "\n")

if os.path.exists(f"{OUT}/C_cost.json"):
    Cc = json.load(open(f"{OUT}/C_cost.json"))
    P(f"# C: CPU cost (ms, medians; torch threads {Cc['torch_threads']})\n")
    P("## C1: one load case vs number of loaded nodes k (LOADLIN fwd / LOADLIN collate+fwd / F0 unit route total / F0 forward only)\n")
    for R in Cc["results"]:
        P(f"**{R['name']}** ({R['nodes']} nodes, {R['n_loadable']} loadable, {R['outputs']} outputs, {R['free_dof']} free DOF): " + "; ".join(
            f"k={k}: {v['LOADLIN_forward']:.1f} / {v['LOADLIN_total']:.1f} / {v['F0unit_total']:.1f} / {v['F0unit_forward_only']:.1f}" for k, v in R["C1"].items()) + "\n")
    P("## C2: totals for Q load cases (ms)\n")
    P("| structure | Q | LOADLIN unbatched | LOADLIN batched (forward_multi) | LOADLIN influence (setup + matvec) | F0 basis (setup + matvec) | FE (setup + Q solves) | FE influence |")
    P("|---|---|---|---|---|---|---|---|")
    for R in Cc["results"]:
        c2 = R["C2"]
        for Q, r in c2["Q"].items():
            P(f"| {R['name']} | {Q} | {g(r['LOADLIN_unbatched'])}{'*' if Q == '1000' else ''} | {g(r['LOADLIN_batched'])} | {g(c2['LOADLIN_infl_setup'] + r['matvec'])} | {g(c2['F0_basis_setup'] + r['matvec'])} | "
              f"{g(c2['FE_setup'] + r['FE_cases'])} | {g(c2['FE_setup'] + c2['FE_infl_extra_setup'] + r['matvec'])} |")
    P("\n\\* extrapolated from Q = 100.\n")
    P("## Set-up / per-case (ms) and break-even Q\n")
    P("| structure | " + " | ".join(Cc["results"][0]["routes_setup_percase_ms"]) + " |"); P("|---|" + "---|" * len(Cc["results"][0]["routes_setup_percase_ms"]))
    for R in Cc["results"]:
        P(f"| {R['name']} | " + " | ".join(f"{g(s)} / {g(p)}" for s, p in R["routes_setup_percase_ms"].values()) + " |")
    P("")
    for R in Cc["results"]:
        P(f"- {R['name']}: break-even Q " + ", ".join(f"{k}: {g(v)}" for k, v in R["break_even_Q"].items()) +
          f"; full 3n influence() set-up {g(R['C2']['LOADLIN_influence_full3n_setup'])} ms; checks infl-vs-direct LOADLIN {g(R['C2']['check_LOADLIN_infl_vs_direct_maxrel'])}, FE {g(R['C2']['check_FE_infl_vs_direct_maxrel'])}; "
          f"rel. F error vs FE on 10 cases: LOADLIN {g(R['C2']['acc_LOADLIN_vs_FE_relF'])}, F0 basis {g(R['C2']['acc_F0basis_vs_FE_relF'])}")
    P("\n## C3: structure / load stream split (ms)\n")
    P("| structure | collate | structure() | loads(C=1) | loads(C=1000) | per case at C=1000 | F0 forward_all (1 graph) |"); P("|---|---|---|---|---|---|---|")
    for R in Cc["results"]:
        c = R["C3"]; P(f"| {R['name']} | {g(c['collate'])} | {g(c['structure'])} | {g(c['loads_C1'])} | {g(c['loads_C1000'])} | {g(c['loads_per_case_C1000'])} | {g(c['F0_forward_one_graph'])} |")
    P("")

if os.path.exists(f"{OUT}/C_train.json"):
    T = json.load(open(f"{OUT}/C_train.json"))["results"]
    P("# C-train: one optimiser step, mini-batch 16 items (ms median / peak RSS increase MB)\n")
    names = list(dict.fromkeys(r["name"] for r in T))
    for nm in names:
        rr = [r for r in T if r["name"] == nm]; ks = sorted(set(r["k"] for r in rr))
        P(f"**{nm}** (n = {rr[0]['n']}, n_ld = {rr[0]['n_ld']})\n"); P("| route | " + " | ".join(f"k={k}" for k in ks) + " |"); P("|---|" + "---|" * len(ks))
        for route in ("LOADLIN", "F0unit"):
            d = {r["k"]: r for r in rr if r["route"] == route}
            P(f"| {route} | " + " | ".join(f"{d[k]['step_ms_median']:.0f} / {d[k]['peak_minus_before_MB']:.0f}" if k in d else "–" for k in ks) + " |")
        P("")
open(f"{OUT}/tables.md", "w").write("\n".join(L)); print("\n".join(L))
