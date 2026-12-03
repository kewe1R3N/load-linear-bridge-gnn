"""diag13 step 2: one model run on the diag13 load family, edit state, all 600 dev test structures (inference only, CPU).

  python code/diag13_eval_L.py TAG          TAG in {L0..L2, Jft0..Jft2, U0..U2, J0, N0..N2}

Linear models (L, Jft, U, J): unit responses H_hat (rows = loadable nodes, load -1 N, as eval_multiload_super_L /
eaai_evalcore_L.Predictor.unit_responses), predictions q(a) = a @ H_hat for every row of the load set (alpha rows and the
signed f_a rows). For L additionally a direct forward of 3 alpha vectors on every 10th structure (linearity check).
N: direct forward on the alpha rows only (f_a rows NaN; N is not linear).
Truth: a @ H (exact FE unit responses, pilot_L/diag10/feH_edit.pkl). Metrics: diag13_common_L.metrics.
Output: pilot_L/diag13/rows/<TAG>.pkl (row keys + metrics per structure), pilot_L/diag13/H/<TAG>.pkl (H_hat, linear only).
Development set, exploratory.
"""
import json, os, pickle, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import diag13_common_L as M
import eaai_evalcore_L as E
C = M.C
TAG = sys.argv[1]
kind = {"L": "L", "Jft": "J", "U": "U", "J": "J", "N": "N"}[TAG.rstrip("0123456789")]
seed = int(TAG[-1])
CK = {"L": f"hist_L_R0_e75_s{seed}", "Jft": f"Jft_R0_e36_lr0.0001_s{seed}", "U": f"hist_U_unit_e75_s{seed}",
      "J": f"J_R0_e75_lr0.0003_s{seed}", "N": f"hist_N_R0_e75_s{seed}"}[TAG.rstrip("0123456789")]
val = json.load(open(f"{M.Y2R}/eaai_v1/checkpoints/{CK}/validation.json")); ckpt = val["selected"]["ckpt"]
assert E.sha256_file(ckpt) == val["selected"]["sha256"]
E.torch.set_num_threads(int(os.environ.get("DIAG13_THREADS", "3")))
linear = kind != "N"
P = E.Predictor(kind, ckpt, route="super" if linear else "direct")
os.makedirs(f"{M.OUT}/rows", exist_ok=True); os.makedirs(f"{M.OUT}/H", exist_ok=True)
out = dict(tag=TAG, kind=kind, ckpt=ckpt, sha256=val["selected"]["sha256"], selected=val["selected"], data={}, lin_check=[])
Hs = {}; t0 = time.time()
for ts, gi, G, b, be, ld, H in M.iter_structs():
    mir = M.Mirror(b, ld)
    if not mir.valid:
        continue
    F = 0.4 * len(ld) * G["P_ref"]; rows, A = M.load_set(mir, F)
    al = np.array([r["comp"] == "alpha" for r in rows])
    Qt = A @ H; aref = M.ref_load(mir, F); U_ref = float(M.D11.util_w(be)(aref @ H).max())
    if linear:
        tN, qb = P.unit_responses(be, ld); Hh = C.flat(tN.numpy(), qb.numpy()); Hs.setdefault(ts, []).append(Hh.astype(np.float32))
        Qp = A @ Hh
        if kind == "L" and gi % 10 == 0:
            ks = np.flatnonzero(al)[[4, 37, 92]]; Fz = np.zeros((3, be.pos.shape[0])); Fz[:, ld] = -A[ks]
            tD, bD = P.forward(be, Fz); Qd = C.flat(tD.numpy(), bD.numpy())
            out["lin_check"].append(float(np.abs(Qd - Qp[ks]).max() / np.abs(Qp[ks]).max()))
    else:
        Qp = np.full_like(Qt, np.nan); Fz = np.zeros((al.sum(), be.pos.shape[0])); Fz[:, ld] = -A[al]
        tD, bD = P.forward(be, Fz); Qp[al] = C.flat(tD.numpy(), bD.numpy())
    m = M.metrics(be, np.where(np.isnan(Qp), 0.0, Qp), Qt, U_ref)
    if not linear:
        for k in m:
            if k != "umax": m[k] = np.where(al, m[k], np.nan)
    out["data"].setdefault(ts, []).append(dict(gi=gi, U_ref=U_ref, F_tot=F, **{k: v.astype(np.float64) for k, v in m.items()}))
    if "rows" not in out: out["rows"] = rows
    if gi == 99: print(TAG, ts, f"{time.time() - t0:.0f}s", flush=True)
out["wall_s"] = time.time() - t0
pickle.dump(out, open(f"{M.OUT}/rows/{TAG}.pkl", "wb"))
if linear: pickle.dump(dict(tag=TAG, ckpt=ckpt, H=Hs), open(f"{M.OUT}/H/{TAG}.pkl", "wb"))
print("done", TAG, f"{out['wall_s']:.0f}s", "lin_check max", max(out["lin_check"]) if out["lin_check"] else None, flush=True)
