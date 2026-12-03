"""diag10 D2 (error decomposition of superposed unit responses) and D4c (trained-model metric on the D1 sample).
  python code/diag10_models_L.py MODEL.pt [--out pilot_L/diag10/d2_<model>.json] [--threads 6]
Needs pilot_L/diag10/feH_edit.pkl from diag10_fe_L.py (exact FE unit responses H, state edit).
Model type from the checkpoint: GNNLoadLin ('lift.weight'), GNNGreenNGO ('phi_t.0...' keys; launched config psi=spline, r 64,
a_hid 8, A mlp, out direct), else L.GNNForceL (F0, vnode).
Per test structure (state edit) the model's response to a downward unit load (-1 N) at every loadable node is computed in
one batched call (as eval_multiload_super_L.unit_responses): q_hat_j. True q_j from FE. eps_j = q_hat_j - q_j.
All norms in utilisation-weighted units (diag10_common_L.weights; torsion weight 0). For each (graph, case) with
coefficients a_j = -Fz_j >= 0 (50 test cases + the stored single pattern):
  (i)   e_act = ||sum a_j eps_j||            (ii) e_inc = sqrt(sum a_j^2 ||eps_j||^2)       (iii) e_coh = sum a_j ||eps_j||
  (iv)  per node: ||eps_j|| / ||q_j||  (distribution over graphs x loadable nodes)
  (v)   rel_sup = ||sum a_j eps_j|| / ||sum a_j q_j||  vs  mean_rel_unit = mean over loaded j of ||eps_j||/||q_j||
        (also the a-weighted version  sum a_j ||eps_j|| / sum a_j ||q_j||)
  (vi)  pairwise cosines over loaded nodes (a_j > 0): unweighted mean of cos(eps_j, eps_k), j < k, and the norm-weighted
        mean c_w = sum_{j!=k} v_j.v_k / sum_{j!=k} |v_j||v_k| with v_j = a_j eps_j (= (e_act^2 - e_inc^2)/(e_coh^2 - e_inc^2));
        the same two for the true responses q_j (response cancellation).
  gn_super: normalised governing error of the superposed prediction sum a_j q_hat_j vs the stored labels (D4c metric;
        for LOADLIN / NGO identical to direct prediction up to float32 round-off).
"""
import argparse, json, os, pickle, time, types
import numpy as np
import diag10_common_L as C

ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("--out", default=""); ap.add_argument("--threads", type=int, default=6)
A = ap.parse_args(); C.set_threads(A.threads); torch = C.torch
sd = torch.load(A.model, map_location="cpu")
if "lift.weight" in sd:
    import models_loadlin_L as LL
    MTYPE = "LOADLIN"; m = LL.GNNLoadLin(d=256); assert "nl_bias" not in sd
elif any(k.startswith("phi_t") for k in sd):
    import models_ngo_L as NG
    MTYPE = "NGO"; m = NG.GNNGreenNGO(d=256, r=64, d_t=128, a_hid=8, psi="spline", A_mode="mlp", out="direct")
else:
    MTYPE = "F0"; m = C.L.GNNForceL(d=256, global_mode="vnode")
m.load_state_dict(sd); m.eval(); print("model", A.model, MTYPE, flush=True)
OUT = A.out or f"{C.Y2R}/pilot_L/diag10/d2_" + os.path.basename(A.model).replace(".pt", ".json")
cache = pickle.load(open(f"{C.Y2R}/pilot_L/diag10/feH_edit.pkl", "rb"))


def unit_responses(s, ld):
    items = []
    for j in ld:
        c = types.SimpleNamespace(**vars(s)); X = np.zeros((s.pos.shape[0], 3)); X[j, 2] = -1.0; c.load_vec = torch.tensor(X); items.append(c)
    with torch.no_grad():
        o = m.forward_all(C.collate(items))
    n, mt, mb = len(items), s.member_index.shape[1], s.beam_index.shape[1]
    return C.flat(o["truss"].double().reshape(n, mt).numpy(), o["beam"].double().reshape(n, mb, 6).numpy())


def mean_offdiag(Cm, J):
    if len(J) < 2: return np.nan
    S = Cm[np.ix_(J, J)]; iu = np.triu_indices(len(J), 1); return float(S[iu].mean())


FIELDS = ("e_act", "e_inc", "e_coh", "q_norm", "q_coh", "rel_sup", "mean_rel_unit", "aw_rel_unit", "cos_e", "cos_e_w", "cos_q", "cos_q_w", "n_loaded", "gn_super")
t0 = time.time(); raw = {}
for ts in C.TESTSETS:
    R = {k: [] for k in FIELDS}; R["kinds"] = []; R["unit_rel"] = []; R["lin_check_note"] = MTYPE
    for (gi, G, b, be, ld), ch in zip(C.iter_testset(ts, len(cache[ts])), cache[ts]):
        assert ch["file"] == G["file"] and np.array_equal(ch["ld"], ld)
        s = be; H = ch["H"]; Hm = unit_responses(s, ld); Mt = s.member_index.shape[1]
        w = C.weights(s); E = (Hm - H) * w; Q = H * w
        Ge, Gq = E @ E.T, Q @ Q.T; ne, nq = np.sqrt(np.diag(Ge)), np.sqrt(np.diag(Gq))
        Ce, Cq = Ge / np.outer(ne, ne), Gq / np.outer(nq, nq)
        R["unit_rel"].append((ne / nq).tolist())
        a, kinds = C.case_matrix(G, s, "edit", ld); Y = C.labels(G, s, "edit"); P = a @ Hm
        row = {k: [] for k in FIELDS}
        for k in range(len(a)):
            ak = a[k]; J = np.flatnonzero(ak > 0)
            e_act = np.sqrt(max(ak @ Ge @ ak, 0)); e_inc = np.sqrt(np.sum(ak ** 2 * ne ** 2)); e_coh = float(ak @ ne)
            qn = np.sqrt(max(ak @ Gq @ ak, 0)); q_inc2 = np.sum(ak ** 2 * nq ** 2); q_coh = float(ak @ nq)
            vals = dict(e_act=e_act, e_inc=e_inc, e_coh=e_coh, q_norm=qn, q_coh=q_coh, rel_sup=e_act / qn,
                        mean_rel_unit=float(np.mean(ne[J] / nq[J])), aw_rel_unit=e_coh / q_coh,
                        cos_e=mean_offdiag(Ce, J), cos_e_w=(e_act ** 2 - e_inc ** 2) / (e_coh ** 2 - e_inc ** 2) if len(J) > 1 else np.nan,
                        cos_q=mean_offdiag(Cq, J), cos_q_w=(qn ** 2 - q_inc2) / (q_coh ** 2 - q_inc2) if len(J) > 1 else np.nan,
                        n_loaded=len(J), gn_super=C.gn(C.u_of(s, P[k], Mt), C.u_of(s, Y[k], Mt)))
            for f in FIELDS: row[f].append(float(vals[f]))
        for f in FIELDS: R[f].append(row[f])
        R["kinds"].append(kinds.tolist())
    raw[ts] = R; print(ts, len(R["kinds"]), f"{time.time() - t0:.0f}s", flush=True)


def q(x, p):
    x = np.asarray(x, dtype=float); x = x[np.isfinite(x)]; return float(np.quantile(x, p)) if len(x) else float("nan")


summ = {}
for gname, sets in [(t, [t]) for t in C.TESTSETS] + [("homog_all", C.TESTSETS[:3]), ("het_all", C.TESTSETS[3:])]:
    kinds = np.concatenate([np.array(raw[t]["kinds"]) for t in sets]); o = {}
    F = {f: np.concatenate([np.array(raw[t][f]) for t in sets]) for f in FIELDS}
    F["ratio_act_inc"] = F["e_act"] / F["e_inc"]; F["ratio_act_coh"] = F["e_act"] / F["e_coh"]
    F["amp"] = F["rel_sup"] / F["mean_rel_unit"]; F["amp_aw"] = F["rel_sup"] / F["aw_rel_unit"]; F["q_cancel"] = F["q_norm"] / F["q_coh"]
    for kd in C.KINDS:
        mk = kinds == kd
        o[kd] = {f: dict(median=q(v[mk], .5), P90=q(v[mk], .9)) for f, v in F.items() if f not in ("e_act", "e_inc", "e_coh", "q_norm", "q_coh")}
        o[kd]["n"] = int(mk.sum())
    # relative superposed error (normalised by the case's own response norm, so total load magnitude is factored out)
    # versus the number of loaded nodes; all kinds pooled, and axle kinds (rand_axles + sw_axle2) only
    nl = F["n_loaded"]; BINS = (("1", 1, 1), ("2", 2, 2), ("3-4", 3, 4), ("5-8", 5, 8), (">8", 9, 10 ** 9))
    for tag, mk0 in (("by_nloaded_all", np.ones_like(nl, bool)), ("by_nloaded_axles", np.isin(kinds, ("rand_axles", "sw_axle2")))):
        o[tag] = {}
        for bn, lo, hi in BINS:
            mk = mk0 & (nl >= lo) & (nl <= hi)
            o[tag][bn] = dict(n=int(mk.sum()), rel_sup_median=q(F["rel_sup"][mk], .5), rel_sup_P90=q(F["rel_sup"][mk], .9),
                              mean_rel_unit_median=q(F["mean_rel_unit"][mk], .5), amp_median=q(F["amp"][mk], .5), gn_P90=q(F["gn_super"][mk], .9))
    ur = np.concatenate([np.array(x) for t in sets for x in raw[t]["unit_rel"]])
    o["unit_rel"] = dict(n=len(ur), P10=q(ur, .1), median=q(ur, .5), P90=q(ur, .9), max=float(ur.max()), mean=float(ur.mean()))
    summ[gname] = o

json.dump(dict(model=A.model, mtype=MTYPE, doc=__doc__, summary=summ, raw=raw), open(OUT, "w"))
for g in ("homog_all", "het_all"):
    o = summ[g]; print(g, "unit_rel", {k: round(v, 4) for k, v in o["unit_rel"].items()})
    for kd in C.KINDS:
        x = o[kd]; print(f"  {kd:14s} gn P90 {x['gn_super']['P90']:.4f} | rel_sup {x['rel_sup']['median']:.4f} mean_rel_unit {x['mean_rel_unit']['median']:.4f} "
                         f"amp {x['amp']['median']:.3f} | act/inc {x['ratio_act_inc']['median']:.3f} act/coh {x['ratio_act_coh']['median']:.3f} | "
                         f"cos_e {x['cos_e']['median']:.3f} cos_e_w {x['cos_e_w']['median']:.3f} cos_q {x['cos_q']['median']:.3f} cos_q_w {x['cos_q_w']['median']:.3f} q_cancel {x['q_cancel']['median']:.3f}")
print("saved", OUT, f"{time.time() - t0:.0f}s")
