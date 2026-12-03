"""Evaluation on the extended girder development set (ds3), stratified by the two structural variations (new file; exploratory,
development data, no training; 2026-11-25). Metric = eaai2_validate_L: env_sw_both gn, edit state, main members, true
utilisation. Strata from the structure files' ds2_meta: bracing present / absent; panel-length ratio between spans
(<= 1.02, 1.02-1.15, > 1.15); number of spans.
  python code/eaai2_x_eval_L.py --dir eaai_v2/data/dev_ds3 --models name=KIND:ckpt,... --out x.json [--n 200]"""
import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import eaai2_common_L as EC, eaai2_evalcore_L as C, eaai2_validate_L as EV  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--models", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=200); ap.add_argument("--device", default="cuda"); A = ap.parse_args()
ev = EV.Evaluator(A.device, 3, A.dir, A.n, "true", "main"); torch = C.torch


def strata(f):
    p = json.loads(str(np.load(f, allow_pickle=True)["ds2_meta"]))["params"]; pr = p.get("panel_ratio", 1.0)
    return dict(brace=bool(p.get("brace", True)), panel="le1.02" if pr <= 1.02 else ("1.02-1.15" if pr <= 1.15 else "gt1.15"), n_spans=int(p["n_spans"]), panel_ratio=float(pr))


res = {}
for item in A.models.split(","):
    name, spec = item.split("=", 1); kind, ck = spec.split(":", 1)
    m = EC.build_model(kind, "sqrt_rin"); m.load_state_dict(torch.load(ck, map_location="cpu")); P = C.Predictor.__new__(C.Predictor); P.m = m.to(A.device).eval(); P.route = "direct"; P.device = A.device
    out = {}
    for sname, G_ in ev.sets:
        R = []
        for G in G_:
            ii = np.flatnonzero(np.isin(G["kinds"], EV.SWEEP_KINDS)); EF = G["uF"][ii].max(0).values
            t, b = P.forward(G["s"], np.asarray(G["Fz"])[ii]); R.append(dict(err=C.gn(C.util_batch(G["s"], t, b).max(0).values, EF, G["mask"]), **strata(C.resolve_file(G["file"], None))))
        q = lambda sel: (float(np.quantile([r["err"] for r in R if sel(r)], .9)), int(sum(sel(r) for r in R)))  # noqa: E731
        out[sname] = dict(all=q(lambda r: True), brace=q(lambda r: r["brace"]), nobrace=q(lambda r: not r["brace"]),
                          **{"panel_" + k: q(lambda r, k=k: r["panel"] == k) for k in ("le1.02", "1.02-1.15", "gt1.15")},
                          **{f"spans{k}": q(lambda r, k=k: r["n_spans"] == k) for k in (1, 2, 3)}, rows=R)
        print(name, sname, {k: (round(v[0], 4), v[1]) for k, v in out[sname].items() if k != "rows"}, flush=True)
    res[name] = dict(ckpt=ck, **out); json.dump(res, open(A.out, "w"), indent=1)
