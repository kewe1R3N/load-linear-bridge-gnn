"""Per-member envelopes of selected development frames for a qualitative comparison figure (new file, post-freeze,
exploratory, development structures 100-199, existing checkpoints, inference only; written 2026-11-29).

For every frame of a set: FE envelope and predicted envelope (40 sweep cases, edit state, true utilisation) of two models,
the endpoint error E_s of each. Selection rule fixed here, before looking at any picture: per family, the frame with the
LARGEST endpoint error of model A and the frame with the LARGEST endpoint error of model B (worst cases), and the frame
whose error of model A is the median of the family (typical case). Stored per selected frame: node coordinates, member
connectivity, main-member mask, the three envelopes.

  python code/eaai2_cases_L.py --models L=L:<ckpt>,N=N:<ckpt> --group het --out eaai_v2/logs/y_20261126/cases_dev_het.npz [--device cpu]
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
        EF = uF[ii].max(0).values; r = dict(G=G, EF=EF)
        for n_ in names:
            t, q = P[n_].forward(s, Fz[ii]); r[n_] = C.util_batch(s, t, q).max(0).values; r["e_" + n_] = C.gn(r[n_], EF, mk)
        R.append(r)
    ea = np.array([r["e_" + a] for r in R]); eb = np.array([r["e_" + b] for r in R])
    pick = dict(typical=int(np.argsort(ea)[len(ea) // 2]), **{"worst_" + a: int(ea.argmax()), "worst_" + b: int(eb.argmax())})
    print(fam, "n", len(R), {k: (v, round(float(ea[v]), 4), round(float(eb[v]), 4)) for k, v in pick.items()}, "P90", round(float(np.quantile(ea, .9)), 4), round(float(np.quantile(eb, .9)), 4), flush=True)
    for k, v in pick.items():
        r = R[v]; s = r["G"]["s"]; key = f"{fam}|{k}"
        out[key + "|pos"] = s.pos.numpy(); out[key + "|beam"] = s.beam_index.numpy(); out[key + "|truss"] = s.member_index.numpy(); out[key + "|mask"] = r["G"]["mask"].numpy()
        out[key + "|FE"] = r["EF"].numpy(); out[key + "|" + a] = r[a].numpy(); out[key + "|" + b] = r[b].numpy(); out[key + "|err"] = np.array([r["e_" + a], r["e_" + b]])
        out[key + "|file"] = np.array(os.path.basename(str(r["G"]["file"])))
np.savez(A.out, **out); print("written", A.out)
