"""Markdown cost table from pilot_L/multiload/cost_t{1,4}.json (cost_multiload_L.py). Cells: ms (multiple of row (a))."""
import json, sys, os
Y2R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROWS = [("(a) full analysis: assembly + factorisation + solve + recovery", lambda r: r["a_full"]),
        ("    of which assembly (+ free-DOF slicing)", lambda r: r["t_assemble"]),
        ("    of which sparse LU factorisation (SuperLU, COLAMD)", lambda r: r["t_factor"]),
        ("    of which one back-substitution", lambda r: r["t_solve"]),
        ("    of which member-force recovery (torch element_forces)", lambda r: r["t_recover"]),
        ("    [alt] dense LU factorisation (LAPACK)", lambda r: r.get("t_dense_lu_factor")),
        ("    [one-off] build sparse recovery matrix S", lambda r: r["t_recS_build"]),
        ("(b) +1 load case: back-sub + torch recovery", lambda r: r["b_case"]),
        ("(b) +1 load case: back-sub + S recovery", lambda r: r["b_case_S"]),
        ("(b) 40-pos sweep direct: 40-col back-sub + torch recovery", lambda r: r["b_sweep40_direct"]),
        ("(b) 40-pos sweep direct: 40-col back-sub + S recovery", lambda r: r["b_sweep40_direct_S"]),
        ("(b) 40-pos sweep influence route: setup (unit loads on lane nodes, S)", lambda r: r["t_infl_setup"]),
        ("(b) 40-pos sweep influence route: sweep only (G @ F)", lambda r: r["t_infl_sweep40"]),
        ("(c) SMW edit: setup per edited member (dK_e, r back-subs, capacitance)", lambda r: r["t_smw_setup"]),
        ("(c) SMW edit: 1 case, given base solution (+ S recovery)", lambda r: r["c_case_given_base_S"]),
        ("(c) SMW edit: 1 case incl. base back-sub", lambda r: r["c_case_given_base_S"] + r["t_solve"]),
        ("(c) SMW edit: 40-pos sweep, given base solutions (+ S recovery)", lambda r: r["c_sweep40_given_base_S"]),
        ("(c) SMW edit: 40-pos sweep incl. base 40-col back-sub", lambda r: r["c_sweep40_incl_base_S"]),
        ("(d) surrogate: 1 case forward", lambda r: r["t_sur_forward1"]),
        ("(d) surrogate: 1 case collate (graph -> tensors)", lambda r: r["t_sur_collate1"]),
        ("(d) surrogate: 40 cases batched forward", lambda r: r["t_sur_forward40"]),
        ]


def table(path):
    D = json.load(open(path)); R = D["results"]
    head = "| method | " + " | ".join(f"{r['name']} ({r['free_dof']} free DOF)" for r in R) + " |"
    out = [f"threads = {D['threads']}", "", head, "|" + "---|" * (len(R) + 1)]
    for name, f in ROWS:
        cells = []
        for r in R:
            v = f(r); cells.append("-" if v is None else f"{v:.3g} ({v / r['a_full']:.2g}x)")
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    out.append("| check: SMW vs fresh factorisation, max rel. member-force diff (case / sweep) | " + " | ".join(f"{r['smw_vs_fresh_maxrel_case']:.1e} / {r['smw_vs_fresh_maxrel_sweep']:.1e}" for r in R) + " |")
    out.append("| SMW rank r / cond(capacitance) | " + " | ".join(f"{r['smw_rank']} / {r['smw_cond_C']:.3g}" for r in R) + " |")
    out.append("| lane nodes (influence unit loads) / G size MB / setup extrapolated | " + " | ".join(f"{r['sweep_lane_nodes']} / {r['infl_G_MB']:.3g} / {r['infl_setup_extrapolated']}" for r in R) + " |")
    out.append("| surrogate batch chunk (cases per call) / peak RSS GB | " + " | ".join(f"{r['sur_batch_chunk']} / {r['peak_rss_GB']:.2g}" for r in R) + " |")
    out.append("| ratio surrogate 1 case / (b) +1 case (S) | " + " | ".join(f"{r['t_sur_forward1'] / r['b_case_S']:.3g}" for r in R) + " |")
    out.append("| ratio surrogate 1 case / (c) 1 edited case given base (S) | " + " | ".join(f"{r['t_sur_forward1'] / r['c_case_given_base_S']:.3g}" for r in R) + " |")
    out.append("| ratio surrogate 40 / (b) sweep direct (S) | " + " | ".join(f"{r['t_sur_forward40'] / r['b_sweep40_direct_S']:.3g}" for r in R) + " |")
    out.append("| ratio surrogate 40 / (a) full analysis + (b) sweep direct (S) | " + " | ".join(f"{r['t_sur_forward40'] / (r['a_full'] + r['b_sweep40_direct_S']):.3g}" for r in R) + " |")
    return "\n".join(out)


if __name__ == "__main__":
    for t in (sys.argv[1:] or ["4", "1"]):
        print(table(f"{Y2R}/pilot_L/multiload/cost_t{t}.json")); print()
