"""diag10 D1 + D4(a, b): exact-FE diagnostics of the load basis (no model).
  python code/diag10_fe_L.py [--n 100] [--threads 6]
Per test structure (first --n graphs of every test_{homog,het}_{fam}.pkl):
 D1  exact FE responses to a downward unit load (-1 N) at every loadable deck node (SuperLU, float64), superposed with the
     stored case loads a = -Fz[:, loadable] (asserting Fz is zero off the loadable set), compared with the stored FE labels of
     all 50 cases (float32 in the pickle) and with real_force_L.fe of the stored single pattern. Discrepancy per case =
     max |q_super - q_label| / max |q_label| over all members and components. States edit and base.
 D4a (state edit) H(G) = unit-response matrix (members' end forces x loadable nodes). Utilisation-weighted Hw = W H (see
     diag10_common_L). Singular values of Hw; best rank-r approximation in the weighted Frobenius norm (Eckart-Young),
     r = 4, 8, 16, 32, 64; metric (normalised governing error vs stored labels) of the rank-r responses for the 51 cases.
 D4b NGO input representation: fixed spline test basis of models_ngo_L.spline_basis (nx 16, ny 4, 2 in z = 128 functions x
     3 load components = 384 moments). For vertical loads only the z-component block (128 rows) is non-zero, so
     Psi (384 x n_ld) = [0; 0; Psi_z] up to the component interleaving. Rank / condition number of Psi; least-squares best
     M with H ~ M Psi (unrestricted: H Psi^+ Psi), and restricted to rank(M) <= 64 (reduced-rank regression in the weighted
     norm: truncate W H Psi^+ Psi to rank 64); metric of M Psi f for the 51 cases.
Outputs: pilot_L/diag10/d1_d4_fe.json (summaries + per-structure raw), pilot_L/diag10/feH_edit.pkl (cache of H for D2/D4c).
"""
import argparse, json, pickle, time
import numpy as np
import diag10_common_L as C
import models_ngo_L as NG

ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=100); ap.add_argument("--threads", type=int, default=6)
A = ap.parse_args(); C.set_threads(A.threads); torch = C.torch
OUT = f"{C.Y2R}/pilot_L/diag10"; RANKS = (4, 8, 16, 32, 64)
t0 = time.time(); raw = {}; cache = {}


def trunc(Hw, r):
    U, s, Vt = np.linalg.svd(Hw, full_matrices=False); return (U[:, :r] * s[:r]) @ Vt[:r]


for ts in C.TESTSETS:
    R = dict(d1={"edit": [], "base": []}, d1_single={"edit": [], "base": []}, kinds=[], n_ld=[], n_rows=[], sv=[], gn_rank={r: [] for r in RANKS},
             gn_exactH=[], psi=[], gn_oracle=[], gn_oracle64=[], relF_oracle=[], relF_rank={r: [] for r in RANKS}); cache[ts] = []
    for gi, G, b, be, ld in C.iter_testset(ts, A.n):
        R["n_ld"].append(len(ld))
        for st, s in (("edit", be), ("base", b)):
            H = C.fe_unit(s, ld)                                   # (n_ld, D)
            a, kinds = C.case_matrix(G, s, st, ld); Y = C.labels(G, s, st)
            Q = a @ H; d = np.abs(Q - Y).max(1) / np.abs(Y).max(1)
            R["d1"][st].append(d[:50].tolist()); R["d1_single"][st].append(float(d[50]))
            if st != "edit":
                continue
            R["kinds"].append(kinds.tolist()); Mt = s.member_index.shape[1]
            cache[ts].append(dict(file=G["file"], e=G["e"], ld=ld, H=H))
            w = C.weights(s); keep = w > 0; Hw = (H * w).T[keep]          # (D', n_ld)
            R["n_rows"].append(int(keep.sum()))
            sv = np.linalg.svd(Hw, compute_uv=False); R["sv"].append(sv.tolist())
            uF = [C.u_of(s, Y[k], Mt) for k in range(51)]
            R["gn_exactH"].append([C.gn(C.u_of(s, Q[k], Mt), uF[k]) for k in range(51)])

            def metric(Hhat_w, Hfull):
                """Hhat_w: weighted approximation on kept rows (D', n_ld); torsion rows from Hfull (irrelevant to util)."""
                Hh = Hfull.T.copy(); Hh[keep] = Hhat_w / w[keep, None]; P = a @ Hh.T
                return [C.gn(C.u_of(s, P[k], Mt), uF[k]) for k in range(51)]
            nF = np.linalg.norm(Hw)
            for r in RANKS:
                Hr = trunc(Hw, r); R["gn_rank"][r].append(metric(Hr, H)); R["relF_rank"][r].append(float(np.linalg.norm(Hw - Hr) / nF))
            # ---- D4b: NGO fixed moment representation
            pos = s.pos.float(); batch = torch.zeros(pos.shape[0], dtype=torch.long)
            Bs = NG.spline_basis(pos, batch, 1).double().numpy()          # (n, 128) exactly as the model (float32 then cast)
            # full moment matrix as in GNNGreenNGO.loads: dn = einsum('nb,nk->nbk').reshape(n, 384) -> row index b*3 + k
            Psi = np.zeros((Bs.shape[1] * 3, len(ld))); Psi[2::3] = Bs[ld].T  # z-component (k = 2) loads only
            _, sp, Vt = np.linalg.svd(Psi, full_matrices=True)
            # null-space directions of Psi in load space (n_ld - rank, tolerance 1e-6 sigma_1): member response they produce
            nsv = np.r_[sp, np.zeros(max(0, len(ld) - len(sp)))]; Nul = Vt[nsv <= 1e-6 * sp[0]]
            null_resp = float(np.linalg.norm(Hw @ Nul.T, 2) / np.linalg.norm(Hw, 2)) if len(Nul) else 0.0
            rk_eps = int((sp > sp[0] * max(Psi.shape) * np.finfo(float).eps).sum()); rk_6 = int((sp > 1e-6 * sp[0]).sum())
            Pr = np.linalg.pinv(Psi) @ Psi                                  # projector on the row space of Psi (n_ld x n_ld)
            Ho = Hw @ Pr
            R["gn_oracle"].append(metric(Ho, H)); R["gn_oracle64"].append(metric(trunc(Ho, 64), H))
            R["relF_oracle"].append(float(np.linalg.norm(Hw - Ho) / nF))
            R["psi"].append(dict(n_moments=int(Psi.shape[0]), n_nonzero_rows=int((np.abs(Psi).sum(1) > 0).sum()), rank_eps=rk_eps, rank_1e6=rk_6,
                                 cond=float(sp[0] / sp[min(Psi.shape) - 1]) if sp[min(Psi.shape) - 1] > 0 else float("inf"),
                                 smin_rel=float(sp[min(Psi.shape) - 1] / sp[0]), nullity=int(len(Nul)), null_resp_rel=null_resp))
    raw[ts] = R; print(ts, len(R["n_ld"]), f"{time.time() - t0:.0f}s", flush=True)

pickle.dump(cache, open(f"{OUT}/feH_edit.pkl", "wb"))


# ------------------------------------------------------------------ summaries
def q(x, p): return float(np.quantile(np.asarray(x, dtype=float), p))


def groups():
    return [(ts, [ts]) for ts in C.TESTSETS] + [("homog_all", C.TESTSETS[:3]), ("het_all", C.TESTSETS[3:])]


summ = {}
for gname, sets in groups():
    o = {}
    kinds = np.concatenate([np.array(raw[t]["kinds"]) for t in sets])          # (n_graph, 51) (edit)
    # D1
    for st in ("edit", "base"):
        d = np.concatenate([np.array(raw[t]["d1"][st]) for t in sets]); kk = kinds[:, :50]
        o[f"d1_{st}"] = {kd: dict(n=int((kk == kd).sum()), max=float(d[kk == kd].max()), median=float(np.median(d[kk == kd]))) for kd in C.KINDS[:-1]}
        sg = np.concatenate([raw[t]["d1_single"][st] for t in sets])
        o[f"d1_{st}"]["single_vs_fe"] = dict(n=len(sg), max=float(sg.max()), median=float(np.median(sg)))
    nld = np.concatenate([raw[t]["n_ld"] for t in sets]); o["n_structures"] = int(len(nld))
    o["n_loadable"] = dict(min=int(nld.min()), median=float(np.median(nld)), max=int(nld.max()))
    # D4a spectrum
    svs = [np.array(s) / s[0] for t in sets for s in raw[t]["sv"]]
    o["sv_rel_median"] = {k: q([s[k - 1] if len(s) >= k else 0.0 for s in svs], .5) for k in (2, 4, 8, 16, 32)}
    o["sv_rel_P90"] = {k: q([s[k - 1] if len(s) >= k else 0.0 for s in svs], .9) for k in (2, 4, 8, 16, 32)}
    o["num_rank"] = dict(median=q([int((s > 1e-10).sum()) for s in svs], .5), min=int(min((s > 1e-10).sum() for s in svs)),
                         frac_full=float(np.mean([int((s > 1e-10).sum()) == len(s) for s in svs])))
    for e in (0.99, 0.999):
        rr = [int(np.searchsorted(np.cumsum(s ** 2) / np.sum(s ** 2), e) + 1) for s in svs]
        o[f"rank_energy_{e}"] = dict(median=q(rr, .5), P90=q(rr, .9), max=int(max(rr)))

    def gtab(arrs):
        g = np.concatenate([np.array(x) for x in arrs])
        return {kd: dict(P90=q(g[kinds == kd], .9), median=q(g[kinds == kd], .5)) for kd in C.KINDS}
    o["gn_exactH"] = gtab([raw[t]["gn_exactH"] for t in sets])
    o["gn_rank"] = {r: gtab([raw[t]["gn_rank"][r] for t in sets]) for r in RANKS}
    o["relF_rank_median"] = {r: q(np.concatenate([raw[t]["relF_rank"][r] for t in sets]), .5) for r in RANKS}
    o["frac_structures_rank_ge_nld"] = {r: float(np.mean(nld <= r)) for r in RANKS}
    # D4b
    ps = [p for t in sets for p in raw[t]["psi"]]
    o["psi"] = dict(n_moments=ps[0]["n_moments"], n_nonzero_rows_median=q([p["n_nonzero_rows"] for p in ps], .5),
                    frac_full_col_rank_eps=float(np.mean([p["rank_eps"] == n for p, n in zip(ps, nld)])),
                    frac_full_col_rank_1e6=float(np.mean([p["rank_1e6"] == n for p, n in zip(ps, nld)])),
                    cond_median=q([p["cond"] for p in ps], .5), cond_P90=q([p["cond"] for p in ps], .9), cond_max=float(max(p["cond"] for p in ps)),
                    rank_median=q([p["rank_eps"] for p in ps], .5), rank_min=int(min(p["rank_eps"] for p in ps)),
                    smin_over_smax_min=float(min(p["smin_rel"] for p in ps)), smin_over_smax_median=q([p["smin_rel"] for p in ps], .5),
                    n_with_nullspace=int(sum(p["nullity"] > 0 for p in ps)), null_resp_rel_max=float(max(p["null_resp_rel"] for p in ps)))
    o["gn_oracle"] = gtab([raw[t]["gn_oracle"] for t in sets]); o["gn_oracle64"] = gtab([raw[t]["gn_oracle64"] for t in sets])
    o["relF_oracle_max"] = float(np.max(np.concatenate([raw[t]["relF_oracle"] for t in sets])))
    summ[gname] = o

json.dump(dict(args=vars(A), doc=__doc__, summary=summ, raw=raw), open(f"{OUT}/d1_d4_fe.json", "w"))
for g, o in summ.items():
    print(g, "D1 edit", {k: f"{v['max']:.1e}/{v['median']:.1e}" for k, v in o["d1_edit"].items()})
    print("   psi", o["psi"], "relF_oracle_max", o["relF_oracle_max"])
    print("   rank r gn P90 rand_axles", {r: round(o["gn_rank"][r]["rand_axles"]["P90"], 4) for r in RANKS}, "exactH", round(o["gn_exactH"]["rand_axles"]["P90"], 6))
print(f"done {time.time() - t0:.0f}s")
