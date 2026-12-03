"""Per-placement member utilisations of selected development frames (new file, 2026-12-02, exploratory, development
structures 100-199, existing 150-epoch checkpoints, inference only), added for the revised figures requested by an external
review: (i) the moving-load response of single members, FE against L and N, over the 40 sweep placements; (ii) a decision
figure that marks the FE and the predicted governing member.

Selection rule unchanged from eaai2_cases_L.py (fixed 2026-11-29 before any picture): per family, the frame with the largest
endpoint error of L, the frame with the largest endpoint error of N, and the frame whose error of L is the family median.
Stored per selected frame, in addition to eaai2_cases_L.py: per-case utilisation (40 x members) for FE, L and N, the
case kinds, and the governing members (argmax of the FE / predicted envelopes over main members).

  python code/eaai2_cases2_L.py --models L=L:<ckpt>,N=N:<ckpt> --group het --out eaai_v2/logs/r_20261202/cases2_dev_het.npz --device cuda
"""
import argparse, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eaai2_common_L as EC  # noqa: E402
import eaai2_evalcore_L as C  # noqa: E402
import eaai2_validate_L as EV  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--models", required=True); ap.add_argument("--out", required=True); ap.add_argument("--group", default="het")
ap.add_argument("--dir", default=EC.V2_DEV); ap.add_argument("--skip", type=int, default=100); ap.add_argument("--n", type=int, default=100)
ap.add_argument("--device", default="cpu"); ap.add_argument("--threads", type=int, default=8)
A = ap.parse_args()
ev = EV.Evaluator(A.device, A.threads, A.dir, A.skip + A.n, "true", "main"); torch = C.torch
names, P = [], {}
for item in A.models.split(","):
    name, spec = item.split("=", 1); kind, ck = spec.split(":", 1)
    m = EC.build_model(kind, "sqrt_rin"); m.load_state_dict(torch.load(ck, map_location="cpu"))
    p = C.Predictor.__new__(C.Predictor); p.m = m.to(A.device).eval(); p.route = "direct"; p.device = A.device; P[name] = p; names.append(name)
a, b = names; out = {}
for sname, G_ in ev.sets:
    if not sname.startswith(A.group + "_"): continue
    fam = sname.split("_", 1)[1]; R = []
    for G in G_[A.skip:]:
        s, uF, mk, kinds = G["s"], G["uF"], G["mask"], G["kinds"]; Fz = np.asarray(G["Fz"], dtype=np.float64); ii = np.flatnonzero(np.isin(kinds, EV.SWEEP_KINDS))
        EF = uF[ii].max(0).values; r = dict(G=G, EF=EF, uF=uF[ii], kinds=np.asarray(kinds)[ii])
        for n_ in names:
            t, q = P[n_].forward(s, Fz[ii]); u = C.util_batch(s, t, q); r["u_" + n_] = u; r[n_] = u.max(0).values; r["e_" + n_] = C.gn(r[n_], EF, mk)
        R.append(r)
    ea = np.array([r["e_" + a] for r in R]); eb = np.array([r["e_" + b] for r in R])
    pick = dict(typical=int(np.argsort(ea)[len(ea) // 2]), **{"worst_" + a: int(ea.argmax()), "worst_" + b: int(eb.argmax())})
    print(fam, "n", len(R), {k: (v, round(float(ea[v]), 4), round(float(eb[v]), 4)) for k, v in pick.items()}, flush=True)
    for k, v in pick.items():
        r = R[v]; s = r["G"]["s"]; key = f"{fam}|{k}"; mkk = r["G"]["mask"].numpy() > 0.5
        out[key + "|pos"] = s.pos.numpy(); out[key + "|beam"] = s.beam_index.numpy(); out[key + "|truss"] = s.member_index.numpy(); out[key + "|mask"] = r["G"]["mask"].numpy()
        out[key + "|FE"] = r["EF"].numpy(); out[key + "|err"] = np.array([r["e_" + a], r["e_" + b]]); out[key + "|kinds"] = r["kinds"].astype(str)
        out[key + "|uFE"] = r["uF"].numpy(); out[key + "|idx"] = np.array(v)
        gov = lambda E: int(np.flatnonzero(mkk)[np.argmax(np.asarray(E)[mkk])])  # noqa: E731
        out[key + "|gov_FE"] = np.array(gov(r["EF"].numpy()))
        for n_ in names:
            out[key + "|" + n_] = r[n_].numpy(); out[key + "|u" + n_] = r["u_" + n_].numpy(); out[key + "|gov_" + n_] = np.array(gov(r[n_].numpy()))
        out[key + "|file"] = np.array(os.path.basename(str(r["G"]["file"])))
os.makedirs(os.path.dirname(A.out), exist_ok=True); np.savez(A.out, **out); print("written", A.out)
