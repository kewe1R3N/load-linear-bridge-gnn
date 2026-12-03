"""diag10: collect pilot_L/diag10/*.json into markdown tables (printed; the notes file copies them).
  python code/diag10_table_L.py > pilot_L/diag10/tables.md
"""
import glob, json, os
import numpy as np

Y2R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = f"{Y2R}/pilot_L/diag10"
KINDS = ("sw_patch", "sw_axle2", "rand_full", "rand_patch", "rand_axles", "rand_deadlive", "single")
GR = ("homog_all", "het_all")
UNIT = [f"model_F0_het_d256_aug3_e75_la1unit_lr3e-4_seed{s}" for s in (0, 1, 2)]
MIX = ["model_F0_het_d256_aug3_e75_la1_seed0", "model_F0_het_d256_aug3_e75_la1_lr3e-4_seed1", "model_F0_het_d256_aug3_e75_la1_seed2"]
LLN = [f"model_LOADLIN_het_d256_aug3_e75_la1_seed{s}" for s in (0, 1, 2)]
NGO = ["model_NGO_het_d256_aug3_e75_la1_seed0"]


def J(p):
    return json.load(open(p)) if os.path.exists(p) else None


def ms(vals, f="{:.4f}"):
    v = [x for x in vals if x is not None and np.isfinite(x)]
    if not v: return "-"
    return f.format(np.mean(v)) + ("" if len(v) == 1 else " [" + f.format(min(v)) + "–" + f.format(max(v)) + "]")


# ---------------------------------------------------------------- D0
print("## D0 direct vs superposed, single-node loads (state edit)\n")
print("(a) max|model(alpha e_j) - alpha model(e_j)| / max|model(alpha e_j)|, all 6 sets pooled (max / median)\n")
print("| model | " + " | ".join(f"alpha {a}" for a in ("0.25", "1.0", "4.0", "30000.0", "100000.0", "250000.0", "-1.0")) + " |\n" + "|---" * 8 + "|")
for grp, names in (("unit F0", UNIT), ("mixture F0", MIX), ("LOADLIN", LLN)):
    for n in names:
        o = J(f"{D}/d0_{n}.json")
        if o is None: continue
        a = o["summary"]["all"]["a"]
        print(f"| {grp} {n[-14:]} | " + " | ".join(f"{a[k]['max']:.1e} / {a[k]['median']:.1e}" for k in ("0.25", "1.0", "4.0", "30000.0", "100000.0", "250000.0", "-1.0")) + " |")
print("\n(b) test cases with exactly one loaded node: gn P90 direct / super, max vector diff\n")
print("| model | set | n | kinds | gn P90 direct | gn P90 super | vdiff max | vdiff median |\n|---|---|---|---|---|---|---|---|")
for grp, names in (("unit F0", UNIT), ("mixture F0", MIX), ("LOADLIN", LLN)):
    for n in names:
        o = J(f"{D}/d0_{n}.json")
        if o is None: continue
        for g in GR + ("all",):
            b = o["summary"][g]["b"]
            print(f"| {grp} {n[-14:]} | {g} | {b['n']} | {b['kinds']} | {b['gn_direct_P90']:.4f} | {b['gn_super_P90']:.4f} | {b['vdiff_max']:.1e} | {b['vdiff_median']:.1e} |")
print("\n(c) axle cases (rand_axles + sw_axle2), gn P90 direct / super by number of loaded nodes; mean over seeds [min–max]\n")
for g in GR:
    print(f"\n{g}\n\n| model | " + " | ".join(f"nl {b}" for b in ("1", "2", "3-4", "5-8", ">8")) + " |\n" + "|---" * 6 + "|")
    for grp, names in (("unit F0", UNIT), ("mixture F0", MIX), ("LOADLIN", LLN)):
        os_ = [J(f"{D}/d0_{n}.json") for n in names]; os_ = [o for o in os_ if o]
        if not os_: continue
        cells = []
        for bn in ("1", "2", "3-4", "5-8", ">8"):
            c = [o["summary"][g]["c_axles"][bn] for o in os_]
            cells.append(f"n {c[0]['n']}: {ms([x['gn_direct_P90'] for x in c], '{:.3f}')} / {ms([x['gn_super_P90'] for x in c], '{:.3f}')}")
        print(f"| {grp} ({len(os_)} seeds) | " + " | ".join(cells) + " |")

# ---------------------------------------------------------------- D1, D4
fe = J(f"{D}/d1_d4_fe.json")
if fe:
    S = fe["summary"]
    print("\n## D1 exact unit-load superposition vs stored labels: max rel. discrepancy max / median per case kind\n")
    print("| set | state | n struct | " + " | ".join(KINDS[:-1]) + " | single vs fe() |\n" + "|---" * 10 + "|")
    for g in GR:
        for st in ("edit", "base"):
            o = S[g][f"d1_{st}"]
            print(f"| {g} | {st} | {S[g]['n_structures']} | " + " | ".join(f"{o[k]['max']:.1e} / {o[k]['median']:.1e}" for k in KINDS[:-1]) + f" | {o['single_vs_fe']['max']:.1e} / {o['single_vs_fe']['median']:.1e} |")
    print("\n## D4a spectrum of utilisation-weighted H(G) (state edit)\n")
    print("| set | n | n_loadable min/med/max | num. rank median (min) | sigma_k/sigma_1 median k=2,4,8,16,32 | rank for 99% / 99.9% energy (median, P90, max) |\n|---|---|---|---|---|---|")
    for g in [*fe["summary"].keys()]:
        o = S[g]; nl = o["n_loadable"]
        print(f"| {g} | {o['n_structures']} | {nl['min']}/{nl['median']:.0f}/{nl['max']} | {o['num_rank']['median']:.0f} ({o['num_rank']['min']}) | "
              + ", ".join(f"{o['sv_rel_median'][str(k)]:.3f}" for k in (2, 4, 8, 16, 32)) + " | "
              + " ; ".join(f"{o[f'rank_energy_{e}']['median']:.0f}, {o[f'rank_energy_{e}']['P90']:.0f}, {o[f'rank_energy_{e}']['max']}" for e in (0.99, 0.999)) + " |")
    print("\nD4a metric (P90 of normalised governing error) of the best rank-r approximation, exact H (r = n_ld) for reference\n")
    for g in GR:
        o = S[g]
        print(f"\n{g}\n\n| r | frac. structures with n_ld <= r | rel. weighted Frobenius err (median) | " + " | ".join(KINDS) + " |\n" + "|---" * 10 + "|")
        for r in ("4", "8", "16", "32", "64"):
            print(f"| {r} | {o['frac_structures_rank_ge_nld'][r]:.2f} | {o['relF_rank_median'][r]:.3f} | " + " | ".join(f"{o['gn_rank'][r][k]['P90']:.4f}" for k in KINDS) + " |")
        print("| exact H | 1 | 0 | " + " | ".join(f"{o['gn_exactH'][k]['P90']:.1e}" for k in KINDS) + " |")
    print("\n## D4b NGO moment matrix Psi (384 moments x n_ld)\n")
    print("| set | non-zero rows (median) | full column rank (eps tol / 1e-6 tol) | rank median (min) | smin/smax median (min) | cond median / P90 / max | structures with null space | max null-space response | max rel. Frobenius residual of LS M | oracle gn P90 (unrestricted, all kinds max) | oracle rank-64 gn P90 (all kinds max) |\n" + "|---" * 11 + "|")
    for g in fe["summary"]:
        p = S[g]["psi"]
        print(f"| {g} | {p['n_nonzero_rows_median']:.0f} | {p['frac_full_col_rank_eps']:.2f} / {p['frac_full_col_rank_1e6']:.2f} | {p['rank_median']:.0f} ({p['rank_min']}) | "
              f"{p['smin_over_smax_median']:.3f} ({p['smin_over_smax_min']:.3f}) | {p['cond_median']:.2f} / {p['cond_P90']:.2f} / {p['cond_max']:.2f} | {p['n_with_nullspace']} | {p['null_resp_rel_max']:.1e} | "
              f"{S[g]['relF_oracle_max']:.1e} | {max(S[g]['gn_oracle'][k]['P90'] for k in KINDS):.1e} | {max(S[g]['gn_oracle64'][k]['P90'] for k in KINDS):.1e} |")

# ---------------------------------------------------------------- D2, D4c
print("\n## D2 error decomposition (state edit, utilisation-weighted norms); medians over (graph, case); mean over seeds [min–max]\n")
FLD = (("gn_super", "P90", "gn P90 (super)"), ("rel_sup", "median", "rel. superposed err"), ("mean_rel_unit", "median", "mean rel. unit err"),
       ("amp", "median", "ratio (v)"), ("ratio_act_inc", "median", "act/incoh"), ("ratio_act_coh", "median", "act/coh"),
       ("cos_e", "median", "cos eps (unw.)"), ("cos_e_w", "median", "cos eps (norm-w.)"), ("cos_q", "median", "cos q (unw.)"), ("cos_q_w", "median", "cos q (norm-w.)"), ("q_cancel", "median", "|sum a q| / sum a|q|"))
for grp, names in (("unit-load F0 (superposed)", UNIT), ("LOADLIN", LLN), ("NGO seed 0", NGO)):
    os_ = [J(f"{D}/d2_{n}.json") for n in names]; os_ = [o for o in os_ if o]
    if not os_: continue
    for g in GR:
        print(f"\n{grp}, {g} ({len(os_)} seeds)\n\n| kind | n | " + " | ".join(x[2] for x in FLD) + " |\n" + "|---" * (len(FLD) + 2) + "|")
        for kd in KINDS:
            print(f"| {kd} | {os_[0]['summary'][g][kd]['n']} | " + " | ".join(ms([o['summary'][g][kd][f][st] for o in os_], "{:.3f}") for f, st, _ in FLD) + " |")
        u = [o["summary"][g]["unit_rel"] for o in os_]
        print(f"\n(iv) per-node ||eps_j||/||q_j|| over graphs x loadable nodes (n {u[0]['n']}): P10 {ms([x['P10'] for x in u], '{:.3f}')}, median {ms([x['median'] for x in u], '{:.3f}')}, "
              f"P90 {ms([x['P90'] for x in u], '{:.3f}')}, max {ms([x['max'] for x in u], '{:.3f}')}")
        print("\nrelative superposed error vs number of loaded nodes (all kinds pooled): median rel_sup (median mean_rel_unit)\n")
        print("| " + " | ".join(f"nl {b}" for b in ("1", "2", "3-4", "5-8", ">8")) + " |\n" + "|---" * 5 + "|")
        print("| " + " | ".join(f"n {os_[0]['summary'][g]['by_nloaded_all'][b]['n']}: {ms([o['summary'][g]['by_nloaded_all'][b]['rel_sup_median'] for o in os_], '{:.3f}')} "
                                 f"({ms([o['summary'][g]['by_nloaded_all'][b]['mean_rel_unit_median'] for o in os_], '{:.3f}')})" for b in ("1", "2", "3-4", "5-8", ">8")) + " |")

print("\n## D4c trained models on the D1 sample (all 600 test structures, edit): gn P90 per kind\n")
print("| model | set | " + " | ".join(KINDS) + " |\n" + "|---" * (len(KINDS) + 2) + "|")
for grp, names in (("NGO s0", NGO[:1]), ("LOADLIN s0", LLN[:1])):
    o = J(f"{D}/d2_{names[0]}.json")
    if o is None: continue
    for g in GR:
        print(f"| {grp} | {g} | " + " | ".join(f"{o['summary'][g][k]['gn_super']['P90']:.4f}" for k in KINDS) + " |")

# ---------------------------------------------------------------- D3
print("\n## D3 mixture-trained F0, direct vs post-hoc superposition (eval_multiload_super_L.py), state edit, P90\n")
print("| model | set | mode | env sw_both | rand_axles | rand_patch | rand_deadlive | rand_full | single | lin_check max / median |\n" + "|---" * 10 + "|")
for n in MIX:
    o = J(f"{D}/d3_evalsuper_{n}.json")
    if o is None: continue
    for g in GR:
        for md in ("direct", "super"):
            x = o["summary"][md][g]["edit"]
            print(f"| {n[-14:]} | {g} | {md} | {x['env_sw_both']['P90']:.4f} | {x['rand_axles']['P90']:.4f} | {x['rand_patch']['P90']:.4f} | {x['rand_deadlive']['P90']:.4f} | "
                  f"{x['rand_full']['P90']:.4f} | {x['single']['P90']:.4f} | {o['lin_check']['max']:.2f} / {o['lin_check']['median']:.2f} |")
