"""diag13 validity check: the unit-response matrices H_hat of diag13 (pilot_L/diag13/H/<TAG>.pkl) applied to the stored
dev test cases (edit state, 50 cases + stored pattern) reproduce the per-case gn of eaai_v1/predictions/dev/test_<K>_s<seed>.npz,
and the envelope sw_both P90 (homog_all / het_all). Output pilot_L/diag13/repro.json. Development set."""
import json, os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import diag13_common_L as M
C = M.C
PRED = {"L0": "test_L_s0", "L1": "test_L_s1", "L2": "test_L_s2", "Jft0": "test_Jft_s0", "Jft1": "test_Jft_s1", "Jft2": "test_Jft_s2",
        "U0": "test_U_s0", "U1": "test_U_s1", "U2": "test_U_s2"}
tags = [t for t in PRED if os.path.exists(f"{M.OUT}/H/{t}.pkl")]
Hh = {t: pickle.load(open(f"{M.OUT}/H/{t}.pkl", "rb"))["H"] for t in tags}
Z = {}
for t in tags:
    z = np.load(f"{M.Y2R}/eaai_v1/predictions/dev/{PRED[t]}.npz")
    Z[t] = {k: z[k] for k in ("blk_src", "blk_gidx", "blk_state", "blk_case0", "blk_ncase", "case_u0", "case_kind", "u_pred", "u_true", "blk_Mt", "blk_Mb")}
res = {t: dict(max_abs_gn_diff=0.0, n_cases=0, env={}, rand_full={}) for t in tags}
env = {t: {} for t in tags}; full = {t: {} for t in tags}; envF = {t: {} for t in tags}
for ts, gi, G, b, be, ld, H in M.iter_structs():
    a, kinds = C.case_matrix(G, be, "edit", ld); Y = C.labels(G, be, "edit"); f = M.D11.util_w(be)
    uF = f(Y); sw = np.isin(kinds, ["sw_patch", "sw_axle2"])
    for t in tags:
        z = Z[t]; bi = np.flatnonzero((z["blk_src"] == f"test_{ts}.pkl") & (z["blk_gidx"] == gi) & (z["blk_state"] == "edit"))
        assert len(bi) == 1; bi = bi[0]; c0, nc = z["blk_case0"][bi], z["blk_ncase"][bi]; nu = z["blk_Mt"][bi] + z["blk_Mb"][bi]
        assert nc == 51 and list(z["case_kind"][c0:c0 + nc]) == list(kinds)
        uP_file = np.array([z["u_pred"][z["case_u0"][c]:z["case_u0"][c] + nu] for c in range(c0, c0 + nc)])
        uT_file = np.array([z["u_true"][z["case_u0"][c]:z["case_u0"][c] + nu] for c in range(c0, c0 + nc)])
        g_file, _ = M.D11.gn_batch(uP_file, uT_file)
        uP = f(a @ Hh[t][ts][gi].astype(np.float64)); g_me, _ = M.D11.gn_batch(uP, uF)
        res[t]["max_abs_gn_diff"] = max(res[t]["max_abs_gn_diff"], float(np.abs(g_me - g_file).max())); res[t]["n_cases"] += int(nc)
        st = ts.split("_")[0]
        eP, eF = uP[sw].max(0), uF[sw].max(0); env[t].setdefault(st, []).append(M.D11.gn_batch(eP[None], eF[None])[0][0])
        ePf, eFf = uP_file[sw].max(0), uT_file[sw].max(0); envF[t].setdefault(st, []).append(M.D11.gn_batch(ePf[None], eFf[None])[0][0])
        full[t].setdefault(st, []).append(float(g_me[list(kinds).index("rand_full")]))
for t in tags:
    for st in ("homog", "het"):
        res[t]["env"][st] = dict(P90_from_Hhat=float(np.quantile(env[t][st], 0.9)), P90_from_predfile=float(np.quantile(envF[t][st], 0.9)))
        res[t]["rand_full"][st] = dict(P90=float(np.quantile(full[t][st], 0.9)), median=float(np.median(full[t][st])))
json.dump(res, open(f"{M.OUT}/repro.json", "w"), indent=1); print(json.dumps(res, indent=1))
