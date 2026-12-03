"""nl17 step 2 (DEVELOPMENT SET, EXPLORATORY, arches only, 40 structures, NO training): analysis of pilot_L/nl17/raw/*.pkl.

Items of the nl17 brief:
 1  H_t vs linear H: relative Frobenius difference ||W (H_t - H)^T B||_F / ||W H^T B||_F, W = w_loss or w_util (op16), B = all,
    lengthwise symmetric / antisymmetric (op16 xperm), transverse symmetric / antisymmetric (diag13 mirror perm); along the
    right singular directions v_i of A = W H^T: ||W (H_t - H)^T v_i|| / s_i.
 2  model class: per live case, truth q_NL(D + L); (i) lin = (a_D + a) @ H; (ii) tan = q_NL(D) + a @ H_t; (iii) dsl = q_NL(D) + a @ H.
    Metric gn (normalised governing error). Per structure and family: worst case of that family; sw_both: envelope gn over
    40 positions. Then P90 / median over structures. 'all' = all converged cases; 'stable' = dead state admissible (positive-definite
    tangent and 0.55 level < u_cr, i.e. on the fundamental path before the first critical point) and loaded state with a positive-definite tangent (cases of unstable states dropped; envelope needs all 40 positions stable).
    Also the live-increment error: gn(util(dq_pred), util(q_NL(D+L) - q_NL(D))) for (ii) / (iii).
 3  state dependence: ||H_t(l2) - H_t(l1)|| / ||H_t(l1)|| (util weights, same split).
 4  zero-shot L_R1 seed 0 Hhat: q_NL(D) + a @ Hhat and (a_D + a) @ Hhat vs NL truth; (a_D + a) @ Hhat vs linear truth.
Outputs: pilot_L/nl17/results.json, tables.md, fig/*.png.
"""
import glob, json, os, pickle, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nl17_common_L as N
from op16_analyse_L import sym_bases, xperm

FAMS = ["c15_a0", "c15_a1", "c40_a0", "c40_a1", "c100_a0", "c100_a1", "ax2_a0", "ax2_a1", "sw_both"]
PRED = ["lin", "tan", "dsl", "zs_dsl", "zs_lin"]
LEVKEYS = [("abs", 0.2), ("abs", 0.3), ("abs", 0.6), ("abs", 0.8), ("abs", 1.0), ("rel", 0.25), ("rel", 0.5), ("rel", 0.75)]
SUBS = ["all", "long_s", "long_a", "trans_s", "trans_a"]


def lk(k): return f"{k[0]}{k[1]}"


def q90(x): x = np.asarray(x, float); x = x[np.isfinite(x)]; return float(np.quantile(x, .9)) if len(x) else np.nan
def med(x): x = np.asarray(x, float); x = x[np.isfinite(x)]; return float(np.median(x)) if len(x) else np.nan


def relF(Hd, H, W, B):
    if B is not None and B.shape[1] == 0: return np.nan
    X = (Hd * W).T; Y = (H * W).T
    if B is not None: X, Y = X @ B, Y @ B
    return float(np.linalg.norm(X) / np.linalg.norm(Y))


def main():
    recs = {(r["ts"], r["gi"]): r for r in N.arch_recs()}
    raws = [pickle.load(open(f, "rb")) for f in sorted(glob.glob(f"{N.OUT}/raw/*.pkl"))]
    print("structures", len(raws))
    S = []              # per structure x level records
    struct_info = []
    for R in raws:
        r = recs[(R["ts"], R["gi"])]; b, be, ld = N.struct(r); H = r["H"]; Hh = r["Hh"]["L_R1"]; n = len(ld)
        Ps, Pa = sym_bases(r["perm"]); xp = xperm(r["file"], n); Xs, Xa = sym_bases(xp) if xp is not None else (None, None)
        Bs = dict(all=None, long_s=Xs, long_a=Xa, trans_s=Ps, trans_a=Pa)
        Wd = dict(loss=r["w_loss"], util=r["w_util"])
        cr = R["crit"]
        struct_info.append(dict(ts=R["ts"], gi=R["gi"], u_cr=cr["u_cr"], kind=cr["kind"], comp=None if cr["comp"] is None else [float(x) for x in cr["comp"]],
                                lin_check=R["lin_check"], t_crit=cr["time"], zero_emin=R.get("stab_zero_load", (None, np.nan))[1]))
        f = N.D11.util_w(be)
        _, s_, Vt = np.linalg.svd((H * Wd["util"]).T, full_matrices=False)
        Hts = {}
        for L in R["levels"]:
            key = (L["kind"], L["val"]); rec = dict(ts=R["ts"], gi=R["gi"], key=lk(key), level=L["level"], u_cr=cr["u_cr"],
                                                     dead_ok=L["dead_ok"], dead_frac=L["dead_frac"], t_dead=L["t_dead"])
            if not L["dead_ok"]:
                S.append(rec); continue
            Ht = L["Ht"]; qD = L["qD"]; A = L["A"]; Q = L["Q"]; ok = L["case_ok"]; fams = np.array(L["fams"])
            negD = L["dead_stab"][0]; negC = L["case_stab"][:, 0]
            adm = (negD == 0) and (0.55 * L["level"] < cr["u_cr"])   # dead state on the fundamental path before the first critical point
            stable = ok & adm & (negC == 0)
            if adm: Hts[key] = Ht
            rec.update(dead_neg=negD, dead_adm=bool(adm), n_amp3=int(np.nansum(f(Q[ok]).max(1) / f((L["aD"][None] + A[ok]) @ H).max(1) > 3)), Ht_ok=L["Ht_ok"], n_rebuild=L["n_rebuild"], n_case=len(ok), n_case_ok=int(ok.sum()), n_case_stable=int(stable.sum()),
                       t_Ht=L["t_Ht"], t_case=float(np.mean(L["t_case"])), path_check=L["path_check"], delta_check=L.get("delta_check"),
                       dead_amp=float(f(qD[None]).max() / f((L["aD"] @ H)[None]).max()))
            # item 1
            for wn, W in Wd.items():
                for sb, B in Bs.items(): rec[f"op_{wn}_{sb}"] = relF(Ht - H, H, W, B)
            dv = np.linalg.norm(((Ht - H) * Wd["util"]).T @ Vt.T, axis=0) / s_
            rec["sv_ratio"] = dv; rec["sv"] = s_ / s_[0]
            # item 2 / 4
            AD = L["aD"][None] + A
            P = dict(lin=AD @ H, tan=qD[None] + A @ Ht, dsl=qD[None] + A @ H, zs_dsl=qD[None] + A @ Hh, zs_lin=AD @ Hh)
            Qlin = AD @ H
            G = {p: np.full(len(A), np.nan) for p in PRED}
            for p in PRED:
                G[p][ok] = N.gn(be, P[p][ok], Q[ok])
            G["zs_vs_lin"] = N.gn(be, P["zs_lin"], Qlin)
            Ginc = {p: np.full(len(A), np.nan) for p in ("tan", "dsl")}
            dQ = Q - qD[None]
            for p, M_ in (("tan", Ht), ("dsl", H)):
                Ginc[p][ok] = N.gn(be, A[ok] @ M_, dQ[ok])
            amp = np.full(len(A), np.nan); amp[ok] = f(Q[ok]).max(1) / f(Qlin[ok]).max(1)
            for sel_name, sel in (("all", ok), ("stable", stable)):
                for fm in FAMS:
                    ii = np.flatnonzero(fams == fm)
                    if fm == "sw_both":
                        good = sel[ii].all()
                        for p in PRED:
                            rec[f"{sel_name}|{fm}|{p}"] = N.gn_env(be, P[p][ii], Q[ii]) if good else np.nan
                        rec[f"{sel_name}|{fm}|zs_vs_lin"] = N.gn_env(be, P["zs_lin"][ii], Qlin[ii])
                        for p in ("tan", "dsl"):
                            rec[f"{sel_name}|{fm}|inc_{p}"] = float(np.max(Ginc[p][ii])) if good else np.nan
                        rec[f"{sel_name}|{fm}|amp"] = float(f(Q[ii]).max() / f(Qlin[ii]).max()) if good else np.nan
                    else:
                        jj = ii[sel[ii]]
                        for p in PRED:
                            rec[f"{sel_name}|{fm}|{p}"] = float(G[p][jj].max()) if len(jj) else np.nan
                        rec[f"{sel_name}|{fm}|zs_vs_lin"] = float(G["zs_vs_lin"][ii].max())
                        for p in ("tan", "dsl"):
                            rec[f"{sel_name}|{fm}|inc_{p}"] = float(Ginc[p][jj].max()) if len(jj) else np.nan
                        rec[f"{sel_name}|{fm}|amp"] = float(np.max(amp[jj])) if len(jj) else np.nan
                    rec[f"{sel_name}|{fm}|n"] = int(sel[ii].sum()); rec[f"{sel_name}|{fm}|ntot"] = len(ii)
            S.append(rec)
        # item 3
        for (k1, k2) in [(("abs", 0.2), ("abs", 0.3)), (("abs", 0.3), ("abs", 0.6)), (("abs", 0.6), ("abs", 0.8)), (("abs", 0.6), ("abs", 1.0)),
                         (("abs", 0.8), ("abs", 1.0)), (("rel", 0.25), ("rel", 0.5)), (("rel", 0.5), ("rel", 0.75))]:
            if k1 in Hts and k2 in Hts:
                row = dict(ts=R["ts"], gi=R["gi"], pair=f"{lk(k1)}->{lk(k2)}")
                for sb, B in Bs.items(): row[sb] = relF(Hts[k2] - Hts[k1], Hts[k1], Wd["util"], B)
                struct_info[-1].setdefault("state", []).append(row)
    pickle.dump(dict(S=S, info=struct_info), open(f"{N.OUT}/analysis.pkl", "wb"))
    tables(S, struct_info)


def grp(rows, g): return [r for r in rows if r["ts"] == g]


def tables(S, info):
    out = []; res = {}
    W = out.append
    W("# nl17 tables (DEVELOPMENT SET, EXPLORATORY, arches only, 40 structures, no training)\n")
    # critical levels
    W("## Elastic critical level u_cr (linear max utilisation of uniform dead + full live at first loss of tangent positive definiteness)\n")
    W("| group | n | min | P10 | median | P90 | max | kind counts | n u_cr<0.6 | n u_cr<1.0 | dead-only buckles below level 0.6 (u_cr<0.33) / 1.0 (u_cr<0.55) | mode: median share uy |")
    W("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for g in N.GROUPS:
        I = [i for i in info if i["ts"] == g]; u = np.array([i["u_cr"] for i in I])
        if not I: continue
        kinds = {k: sum(i["kind"] == k for i in I) for k in ("bifurcation", "fail", "none")}
        uy = med([i["comp"][1] for i in I if i["comp"] is not None])
        W(f"| {g} | {len(I)} | {np.min(u):.2f} | {np.quantile(u, .1):.2f} | {np.median(u):.2f} | {np.quantile(u, .9):.2f} | {np.max(u):.2f} | {kinds} | {(u < 0.6).sum()} | {(u < 1.0).sum()} | {(u < 0.33).sum()} / {(u < 0.55).sum()} | {uy:.2f} |")
        res[f"ucr_{g}"] = dict(values=u.tolist(), kinds=kinds)
    W(f"\nlinear OpenSees rebuild (supports variant B) vs cached H (stored supports): max rel {max(i['lin_check'] for i in info):.1e}; "
      f"smallest tangent eigenvalue / max at zero load (variant B): min over structures {min(i['zero_emin'] for i in info):.1e}\n")
    # convergence
    W("## Convergence and stability per level\n")
    W("| level | group | dead converged | dead stable | dead admissible (stable and 0.55 level < u_cr) | cases converged / total | cases stable / total | envelope complete (all 40 stable) | rebuilds | median dead amplification max u_NL(D)/max u_lin(D) | converged cases with max u_NL / max u_lin > 3 |")
    W("|---|---|---|---|---|---|---|---|---|---|---|")
    for k in LEVKEYS:
        for g in N.GROUPS:
            R = [r for r in grp(S, g) if r["key"] == lk(k)]
            if not R: continue
            dc = [r for r in R if r["dead_ok"]]
            W(f"| {lk(k)} | {g} | {len(dc)}/{len(R)} | {sum(r['dead_neg'] == 0 for r in dc)}/{len(R)} | {sum(r['dead_adm'] for r in dc)}/{len(R)} | {sum(r['n_case_ok'] for r in dc)}/{70 * len(R)} | "
              f"{sum(r['n_case_stable'] for r in dc)}/{70 * len(R)} | {sum(np.isfinite(r['stable|sw_both|tan']) for r in dc)}/{len(R)} | {sum(r['n_rebuild'] for r in dc)} | {med([r['dead_amp'] for r in dc]):.3f} | {sum(r['n_amp3'] for r in dc)} |")
    W("\n(rel levels: level = val x u_cr of each structure; 'dead stable' = no negative tangent eigenvalue at the dead state)\n")
    # checks
    pcs = [p for r in S if r.get("path_check") for p in r["path_check"]]
    rel_ok = [p["rel"] for p in pcs if p["rel"] is not None]
    W(f"Path check (D+L from zero vs from frozen dead state, 3 cases per structure x level): {len(rel_ok)}/{len(pcs)} comparable, max rel diff {max(rel_ok):.1e}, median {med(rel_ok):.1e}; from-zero failures {sum(not p['ok'] for p in pcs)}.\n")
    # path check split by stability not needed
    dcs = [(r["ts"], r["key"], r["delta_check"]) for r in S if r.get("delta_check")]
    W("Finite-difference increment check (||H_t(delta) - H_t(1e-3)|| / ||H_t(1e-3)||, delta relative to dead nodal load):\n")
    for ts, key, dc in dcs:
        W(f"- {ts} {key}: " + ", ".join(f"{d:g}: {v[0]:.1e}{'' if v[1] else ' (step failed)'}" for d, v in dc.items()))
    W("")
    # item 1
    W("## Item 1: H_t vs linear H, relative Frobenius difference (median [P90] over structures with converged dead state)\n")
    for wn in ("util", "loss"):
        W(f"\n### weights: {wn}\n")
        W("| level | group | n | all | long sym | long anti | trans sym | trans anti | admissible-dead only: all (n) |")
        W("|---|---|---|---|---|---|---|---|---|")
        for k in LEVKEYS:
            for g in N.GROUPS:
                R = [r for r in grp(S, g) if r["key"] == lk(k) and r["dead_ok"]]
                if not R: continue
                cells = [f"{med([r[f'op_{wn}_{sb}'] for r in R]):.3f} [{q90([r[f'op_{wn}_{sb}'] for r in R]):.3f}]" for sb in SUBS]
                Rs = [r for r in R if r["dead_adm"]]
                W(f"| {lk(k)} | {g} | {len(R)} | " + " | ".join(cells) + f" | {med([r[f'op_{wn}_all'] for r in Rs]):.3f} ({len(Rs)}) |")
                res[f"op|{wn}|{lk(k)}|{g}"] = {sb: med([r[f'op_{wn}_{sb}'] for r in R]) for sb in SUBS}
    W("\nAlong singular directions of H (util weights): median over structures of ||W(H_t-H)^T v_i|| / s_i for i = 1, 2, 3 and the median over i of the last half\n")
    W("| level | group | v1 | v2 | v3 | lower half (median) |")
    W("|---|---|---|---|---|---|")
    for k in LEVKEYS:
        for g in N.GROUPS:
            R = [r for r in grp(S, g) if r["key"] == lk(k) and r["dead_ok"]]
            if not R: continue
            W(f"| {lk(k)} | {g} | {med([r['sv_ratio'][0] for r in R]):.3f} | {med([r['sv_ratio'][1] for r in R]):.3f} | {med([r['sv_ratio'][2] for r in R]):.3f} | "
              f"{med([np.median(r['sv_ratio'][len(r['sv_ratio']) // 2:]) for r in R]):.3f} |")
    # item 2 + 4
    for sel in ("stable", "all"):
        W(f"\n## Item 2 / 4: governing error against the nonlinear truth, P90 / median over structures ({sel} cases)\n")
        W("Columns: (i) lin = H (D+L); (ii) tan = q_NL(D) + H_t L; (iii) dsl = q_NL(D) + H L; zero-shot zs_dsl = q_NL(D) + Hhat L, zs_lin = Hhat (D+L); "
          "zs_vs_lin = Hhat (D+L) vs LINEAR truth (all cases); amp = median of max u_NL / max u_lin; inc_* = live-increment error (normalised by the live response). n = structures with a value.\n")
        W("| level | group | family | n | (i) lin | (ii) tan | (iii) dsl | zs_dsl | zs_lin | zs_vs_lin | amp | inc tan | inc dsl |")
        W("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for k in LEVKEYS:
            for g in N.GROUPS:
                R = [r for r in grp(S, g) if r["key"] == lk(k) and r["dead_ok"]]
                if not R: continue
                for fm in FAMS:
                    v = {p: [r[f"{sel}|{fm}|{p}"] for r in R] for p in PRED + ["zs_vs_lin", "amp", "inc_tan", "inc_dsl"]}
                    nn = int(np.isfinite(v["tan"]).sum())
                    W(f"| {lk(k)} | {g} | {fm} | {nn}/{len(grp([r for r in S if r['key'] == lk(k)], g))} | " +
                      " | ".join(f"{q90(v[p]):.3f} / {med(v[p]):.3f}" for p in PRED + ["zs_vs_lin"]) + f" | {med(v['amp']):.3f} | " +
                      " | ".join(f"{q90(v[p]):.3f} / {med(v[p]):.3f}" for p in ("inc_tan", "inc_dsl")) + " |")
                    res[f"m|{sel}|{lk(k)}|{g}|{fm}"] = {p: [q90(v[p]), med(v[p])] for p in PRED + ["zs_vs_lin", "inc_tan", "inc_dsl"]} | dict(n=nn, amp=med(v["amp"]))
    # item 3
    W("\n## Item 3: state dependence ||H_t(l2) - H_t(l1)|| / ||H_t(l1)|| (util weights), median [P90]; only structures with BOTH dead states admissible\n")
    W("| pair | group | n | all | long sym | long anti | trans sym | trans anti |")
    W("|---|---|---|---|---|---|---|---|")
    pairs = sorted({row["pair"] for i in info for row in i.get("state", [])}, key=lambda s: (s[0], s))
    for pr in pairs:
        for g in N.GROUPS:
            rows = [row for i in info if i["ts"] == g for row in i.get("state", []) if row["pair"] == pr]
            if not rows: continue
            W(f"| {pr} | {g} | {len(rows)} | " + " | ".join(f"{med([x[sb] for x in rows]):.3f} [{q90([x[sb] for x in rows]):.3f}]" for sb in SUBS) + " |")
            res[f"state|{pr}|{g}"] = {sb: med([x[sb] for x in rows]) for sb in SUBS}
    if os.path.exists(f"{N.OUT}/cost.json"):
        C_ = json.load(open(f"{N.OUT}/cost.json"))
        W("\n## Item 5: wall time per structure (ms; 1 process, 1 thread, UmfPack, supports variant B; median [P90]; other jobs on the machine)\n")
        W("| level | n | dead conv | lin_os | lin_superlu | feH (full linear H) | nl_dead | nl_Ht | nl_case_dead (from dead state) | nl_case_zero (from zero) |")
        W("|---|---|---|---|---|---|---|---|---|---|")
        for lev in (0.3, 0.6):
            rr = [r for r in C_ if r["level"] == lev]
            cell = lambda k: f"{1e3 * med([r[k] for r in rr if k in r]):.0f} [{1e3 * q90([r[k] for r in rr if k in r]):.0f}]"
            W(f"| {lev} | {len(rr)} | {sum(r['dead_ok'] for r in rr)} | " + " | ".join(cell(k) for k in ("lin_os", "lin_superlu", "feH", "nl_dead", "nl_Ht", "nl_case_dead", "nl_case_zero")) + " |")
    open(f"{N.OUT}/tables.md", "w").write("\n".join(out) + "\n")
    json.dump(res, open(f"{N.OUT}/results.json", "w"), indent=1, default=float)
    figs(S, info)


def figs(S, info):
    os.makedirs(N.FIG, exist_ok=True)
    # u_cr histogram
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for g, c in zip(N.GROUPS, ("C0", "C1")):
        u = [i["u_cr"] for i in info if i["ts"] == g]; ax.hist(np.minimum(u, 3), bins=np.arange(0, 3.05, 0.1), alpha=.6, color=c, label=g)
    for x in (0.6, 1.0): ax.axvline(x, color="k", ls="--", lw=1)
    ax.set_xlabel("u_cr: linear max utilisation (dead + full live) at first tangent instability"); ax.set_ylabel("structures"); ax.legend()
    fig.tight_layout(); fig.savefig(f"{N.FIG}/ucr_hist.png", dpi=150); plt.close(fig)
    # errors vs level / u_cr (envelope and c40_a1, all converged; open = unstable states)
    for fm in ("sw_both", "c40_a1", "c100_a0"):
        fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
        for ax, p, nm in zip(axs, ("lin", "tan", "dsl"), ("(i) linear H(D+L)", "(ii) q_NL(D) + H_t L", "(iii) q_NL(D) + H L")):
            for g, c in zip(N.GROUPS, ("C0", "C1")):
                R = [r for r in S if r["ts"] == g and r["dead_ok"] and np.isfinite(r["u_cr"])]
                x = np.array([r["level"] / r["u_cr"] for r in R]); y = np.array([r[f"all|{fm}|{p}"] for r in R])
                st = np.array([np.isfinite(r[f"stable|{fm}|{p}"]) for r in R], dtype=bool)
                ax.scatter(x[st], y[st], s=10, color=c, label=f"{g} stable"); ax.scatter(x[~st], y[~st], s=10, facecolors="none", edgecolors=c, label=f"{g} unstable state")
            ax.axvline(1, color="k", lw=.8, ls="--"); ax.set_yscale("log"); ax.set_xlabel("level / u_cr"); ax.set_title(nm, fontsize=9)
        axs[0].set_ylabel(f"gn vs NL truth ({fm})"); axs[0].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(f"{N.FIG}/err_vs_level_{fm}.png", dpi=150); plt.close(fig)
    # operator difference vs level / u_cr
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for g, c in zip(N.GROUPS, ("C0", "C1")):
        R = [r for r in S if r["ts"] == g and r["dead_ok"] and np.isfinite(r["u_cr"])]
        x = np.array([0.55 * r["level"] / r["u_cr"] for r in R]); y = np.array([r["op_util_all"] for r in R])
        st = np.array([r["dead_neg"] == 0 for r in R], dtype=bool)
        ax.scatter(x[st], y[st], s=10, color=c, label=f"{g} dead state stable"); ax.scatter(x[~st], y[~st], s=10, facecolors="none", edgecolors=c, label=f"{g} dead state unstable")
    ax.axvline(1, color="k", lw=.8, ls="--"); ax.set_yscale("log"); ax.set_xlabel("dead load / critical load (0.55 level / u_cr)"); ax.set_ylabel("||H_t - H|| / ||H|| (util weights)")
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(f"{N.FIG}/Ht_vs_level.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
