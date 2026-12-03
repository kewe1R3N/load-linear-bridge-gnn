"""Direct envelope error of selected checkpoints on the development structures NOT used for checkpoint selection (new file,
post-freeze, exploratory, no training; written 2026-11-28 to complete the comparison of the AGNO-derived baseline in
PLAN_Y_20261126.md). Same structures, metric and code path as "err_direct" in eaai2_linwrap_fit_L.py (edit state, main
members, true utilisation, envelope over the stored sweep cases, gn against FE; P90 over structures for homog_all / het_all
and per family); no probes and no wrapper, so a model of any class can be evaluated.

  python code/eaai2_y_direct_L.py --models name=KIND:ckpt,... --out x.json [--skip 100 --n 100 --chunk 8]
KIND = L or N (eaai2_common_L.build_model) or a dotted class such as models_agno_L.GNNAgno (built as CLS(d=256), as in
eaai2_k_validate_L.py).
"""
import argparse, importlib, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eaai2_common_L as EC  # noqa: E402
import eaai2_evalcore_L as C  # noqa: E402
import eaai2_validate_L as EV  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--models", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--dir", default=EC.V2_DEV); ap.add_argument("--skip", type=int, default=100); ap.add_argument("--n", type=int, default=100)
ap.add_argument("--device", default="cuda"); ap.add_argument("--chunk", type=int, default=8)
A = ap.parse_args()
ev = EV.Evaluator(A.device, 3, A.dir, A.skip + A.n, "true", "main"); torch = C.torch
ev.sets = [(n, g[A.skip:]) for n, g in ev.sets]


def build(kind):
    if "." not in kind: return EC.build_model(kind, "sqrt_rin")
    mod, cls = kind.rsplit(".", 1); return getattr(importlib.import_module(mod), cls)(d=256)


res = {}
for item in A.models.split(","):
    name, spec = item.split("=", 1); kind, ck = spec.split(":", 1)
    m = build(kind); m.load_state_dict(torch.load(ck, map_location="cpu")); m = m.to(A.device).eval()
    P = C.Predictor.__new__(C.Predictor); P.m = m; P.route = "direct"; P.device = A.device; rows = {}
    for sname, G_ in ev.sets:
        R = []
        for G in G_:
            s, uF, mk, kinds = G["s"], G["uF"], G["mask"], G["kinds"]; Fz = np.asarray(G["Fz"], dtype=np.float64)
            ii = np.flatnonzero(np.isin(kinds, EV.SWEEP_KINDS)); EF = uF[ii].max(0).values; T, B = [], []
            for k in range(0, len(ii), A.chunk):
                t, b = P.forward(s, Fz[ii][k:k + A.chunk]); T.append(t); B.append(b)
            Ed = C.util_batch(s, torch.cat(T), torch.cat(B)).max(0).values
            R.append(C.gn(Ed, EF, mk))
        rows[sname] = R
    q = lambda R: float(np.quantile(R, .9))  # noqa: E731
    out = {f: dict(n=len(R), err_direct=q(R)) for f, R in rows.items()}
    for grp in ("homog", "het"):
        R = [r for n_, rr in rows.items() if n_.startswith(grp + "_") for r in rr]; out[grp + "_all"] = dict(n=len(R), err_direct=q(R))
    res[name] = dict(kind=kind, ckpt=ck, summary=out, rows=rows); json.dump(res, open(A.out, "w"), indent=1)
    print(name, {g: round(out[g]["err_direct"], 4) for g in ("homog_all", "het_all")}, "n", out["homog_all"]["n"], flush=True)
