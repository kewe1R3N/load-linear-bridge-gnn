"""Untaught symmetry test (PLAN_X_20261125 T5; new file, development data, no training): reflection of the structure in the
vertical plane through the bridge axis (y -> -y; node loads, sections, supports unchanged). The FE utilisations are identical
member by member (checked here on --n_fe structures per set by a fresh FE solve: 'fe_check'). Per structure (edit state,
main members, envelope sw_both): inc = gn of the envelope predicted on the reflected structure against the envelope predicted
on the original; err / err_m = gn against FE, original / reflected. P90 over structures per set.
  python code/eaai2_mirror_L.py --models name=KIND:ckpt,... --out x.json [--dir eaai_v2/data/dev --skip 100 --n 100]"""
import argparse, json, os, sys, types
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, scipy.sparse.linalg as spla  # noqa: E402
import eaai2_common_L as EC, eaai2_evalcore_L as C, eaai2_validate_L as EV  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--models", required=True); ap.add_argument("--out", required=True); ap.add_argument("--dir", default=EC.V2_DEV)
ap.add_argument("--skip", type=int, default=100); ap.add_argument("--n", type=int, default=100); ap.add_argument("--n_fe", type=int, default=3); ap.add_argument("--device", default="cuda")
A = ap.parse_args(); ev = EV.Evaluator(A.device, 3, A.dir, A.skip + A.n, "true", "main"); torch = C.torch; ev.sets = [(n, g[A.skip:]) for n, g in ev.sets]


def mirror(s):
    c = types.SimpleNamespace(**vars(s)); p = s.pos.clone(); p[:, 1] = -p[:, 1]; c.pos = p; assert getattr(s, "beam_vecxz", None) is None; return c


def fe_env(s, F):
    fr = C.BL.free_dofs(s); lu = spla.splu(C.BL.assemble(s)[fr][:, fr].tocsc()); n = s.pos.shape[0]; T, B = [], []
    for fz in F:
        c = types.SimpleNamespace(**vars(s)); X = np.zeros((n, 3)); X[:, 2] = fz; c.load_vec = torch.tensor(X)
        u = np.zeros(6 * n); u[fr] = lu.solve(C.BL.load_vector(c)[fr]); ef = C.L.element_forces(torch.tensor(u.reshape(-1, 6)), c)
        T.append(ef["truss_N"].double().reshape(-1)); B.append(C.L.basic_from_local_torch(ef["beam_local"]).double())
    return C.util_batch(s, torch.stack(T), torch.stack(B)).max(0).values


res = {"fe_check": {}}
for sname, G_ in ev.sets:
    v = []
    for G in G_[:A.n_fe]:
        ii = np.flatnonzero(np.isin(G["kinds"], EV.SWEEP_KINDS)); v.append(C.gn(fe_env(mirror(G["s"]), np.asarray(G["Fz"], dtype=np.float64)[ii]), G["uF"][ii].max(0).values, G["mask"]))
    res["fe_check"][sname] = max(v)
print("fe_check (max gn of reflected FE envelope vs stored)", res["fe_check"], flush=True)
for item in A.models.split(","):
    name, spec = item.split("=", 1); kind, ck = spec.split(":", 1)
    m = EC.build_model(kind, "sqrt_rin"); m.load_state_dict(torch.load(ck, map_location="cpu")); P = C.Predictor.__new__(C.Predictor); P.m = m.to(A.device).eval(); P.route = "direct"; P.device = A.device
    out = {}
    for sname, G_ in ev.sets:
        R = []
        for G in G_:
            s, mk = G["s"], G["mask"]; ii = np.flatnonzero(np.isin(G["kinds"], EV.SWEEP_KINDS)); EF = G["uF"][ii].max(0).values; F = np.asarray(G["Fz"])[ii]
            E0 = C.util_batch(s, *P.forward(s, F)).max(0).values; E1 = C.util_batch(s, *P.forward(mirror(s), F)).max(0).values
            R.append(dict(inc=C.gn(E1, E0, mk), err=C.gn(E0, EF, mk), err_m=C.gn(E1, EF, mk)))
        out[sname] = {k: float(np.quantile([r[k] for r in R], .9)) for k in R[0]}
    res[name] = dict(ckpt=ck, **out); json.dump(res, open(A.out, "w"), indent=1)
    print(name, {s: {k: round(v, 4) for k, v in o.items()} for s, o in out.items()}, flush=True)
