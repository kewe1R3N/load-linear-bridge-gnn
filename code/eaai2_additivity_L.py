"""Additivity defect of a surrogate (new file; exploratory, development set, no training; 2026-11-26).
For every structure (edit state) and each of the 40 stored sweep cases f, the loaded nodes are split by a random mask (seed =
crc32 of the file name) into f = f_a + f_b and the model is asked for q(f), q(f_a), q(f_b).
    rel   = | q(f_a) + q(f_b) - q(f) |_2 / | q(f) |_2 over all force components scaled as utilisation terms is avoided:
            computed on the utilisation of the residual forces, U(r) with r = q(f_a) + q(f_b) - q(f): max over main members
            and cases of U(r) / max U_FE envelope           -> "add"
    env   = gn of the envelope of U(q(f_a) + q(f_b)) against the envelope of U(q(f))                 -> "add_env"
P90 over structures per set group (homog / het). An exactly load-linear model gives 0 up to round-off.
  python code/eaai2_additivity_L.py --models name=KIND:ckpt,... --out x.json [--skip 100 --n 100]"""
import argparse, json, os, sys, zlib
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import eaai2_common_L as EC, eaai2_evalcore_L as C, eaai2_validate_L as EV  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--models", required=True); ap.add_argument("--out", required=True); ap.add_argument("--dir", default=EC.V2_DEV)
ap.add_argument("--skip", type=int, default=100); ap.add_argument("--n", type=int, default=100); ap.add_argument("--device", default="cuda")
A = ap.parse_args(); ev = EV.Evaluator(A.device, 3, A.dir, A.skip + A.n, "true", "main"); torch = C.torch; ev.sets = [(n, g[A.skip:]) for n, g in ev.sets]
res = {}
for item in A.models.split(","):
    name, spec = item.split("=", 1); kind, ck = spec.split(":", 1)
    m = EC.build_model(kind, "sqrt_rin"); m.load_state_dict(torch.load(ck, map_location="cpu")); P = C.Predictor.__new__(C.Predictor); P.m = m.to(A.device).eval(); P.route = "direct"; P.device = A.device
    rows = {}
    for sname, G_ in ev.sets:
        R = []
        for G in G_:
            s, uF, mk, kinds = G["s"], G["uF"], G["mask"], G["kinds"]; ii = np.flatnonzero(np.isin(kinds, EV.SWEEP_KINDS)); F = np.asarray(G["Fz"], dtype=np.float64)[ii]
            rs = np.random.default_rng(zlib.crc32(str(G["file"]).encode())); msk = rs.random(F.shape) < 0.5
            t, b = P.forward(s, np.concatenate([F, F * msk, F * ~msk])); n = len(F); EF = uF[ii].max(0).values; M = float((EF * mk).max())
            ts, bs = t[n:2 * n] + t[2 * n:], b[n:2 * n] + b[2 * n:]
            add = float((C.util_batch(s, ts - t[:n], bs - b[:n]) * mk).max() / M)
            R.append(dict(add=add, add_env=C.gn(C.util_batch(s, ts, bs).max(0).values, C.util_batch(s, t[:n], b[:n]).max(0).values, mk)))
        rows[sname] = R
    o = {}
    for grp in ("homog", "het"):
        R = [r for n_, rr in rows.items() if n_.startswith(grp + "_") for r in rr]
        o[grp] = {k: dict(median=float(np.median([r[k] for r in R])), P90=float(np.quantile([r[k] for r in R], .9))) for k in ("add", "add_env")}
    res[name] = dict(ckpt=ck, summary=o); json.dump(res, open(A.out, "w"), indent=1)
    print(name, {g: {k: round(v["P90"], 4) for k, v in o[g].items()} for g in o}, flush=True)
