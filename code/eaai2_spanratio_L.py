"""Controlled test of the second structural-generalisation hypothesis: unequal spans / panel length varying within one
structure (new file; exploratory, development set, frozen checkpoints, no training; written 2026-11-25 before the run).

Motivation: on the external example the spans with longer panels are under-estimated (RESIDUAL_PROFILE_20261125.md). In the
generator every bridge has equal spans and one panel length.
Structures: development girder bridges with 2 or 3 spans (interior supports found from the restrained-uz nodes), edit state.
Transformation T_rho: piecewise-linear map of the x coordinate with kinks at the piers, total length kept, sections, topology
and supports unchanged, so that the span lengths become (a, rho a) for 2 spans and (a, rho a, a) for 3 spans; within a span
all panels are stretched equally, so the panel-length ratio between spans equals rho. rho = 1 is the identity (control).
Everything geometric is recomputed from the new coordinates: FE (one factorisation, unit loads, superposition), the deck and
the two 20-position sweeps (Deck.sweep_patch / sweep_axles), the model inputs.
Per structure and rho (main members, true utilisation, envelope of the 40 sweep cases):
    err      gn of the model envelope against the FE envelope
    s_long   mean signed error (prediction - FE) / max FE over main members of the LENGTHENED span(s) with FE >= 0.5 max
    s_short  the same for the shortened span(s)
Reported: P90 of err and medians of s_long, s_short over structures, per model.
Reading rule written before the run: the hypothesis is supported if, for L (mean over seeds), the P90 error at rho = 1.3 is
at least twice that at rho = 1 in both sets AND the median s_long is negative with s_long < s_short at rho = 1.3; it is
rejected if the P90 error at rho = 1.3 is below 1.3 times that at rho = 1.

  python code/eaai2_spanratio_L.py --models L_s0=L:<ckpt>,... --out x.json [--n 200]
"""
import argparse, json, os, sys, types

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import scipy.sparse.linalg as spla  # noqa: E402
import eaai2_common_L as EC  # noqa: E402
import eaai2_evalcore_L as C  # noqa: E402
import eaai2_validate_L as EV  # noqa: E402
import loadcases_L as LC  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--models", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--dir", default=EC.V2_DEV); ap.add_argument("--n", type=int, default=200); ap.add_argument("--device", default="cuda")
ap.add_argument("--rhos", default="1.0,1.1,1.2,1.3"); ap.add_argument("--chunk", type=int, default=256)
A = ap.parse_args(); RHOS = [float(x) for x in A.rhos.split(",")]
ev = EV.Evaluator(A.device, 3, A.dir, A.n, "true", "main"); torch = C.torch; P_REF = 1.0e5


def piers(s):
    pos = s.pos.numpy(); bc = s.bc_mask_dof.numpy(); span = np.ptp(pos[:, 0]); x = pos[bc[:, 2] > 0.5, 0]
    return np.unique(np.round((x - pos[:, 0].min()) / span, 4)) * span + pos[:, 0].min()


def warp(s, xp, rho):
    n = len(xp) - 1; w = np.array([1.0, rho] if n == 2 else [1.0, rho, 1.0]); L = xp[-1] - xp[0]; xn = xp[0] + np.r_[0.0, np.cumsum(w / w.sum() * L)]
    c = types.SimpleNamespace(**vars(s)); p = s.pos.clone(); p[:, 0] = torch.tensor(np.interp(s.pos[:, 0].numpy(), xp, xn), dtype=p.dtype); c.pos = p
    return c, xn, w


def fe_columns(s, ld):
    fr = C.BL.free_dofs(s); lu = spla.splu(C.BL.assemble(s)[fr][:, fr].tocsc()); n = s.pos.shape[0]; T, B = [], []
    for i in ld:
        c = types.SimpleNamespace(**vars(s)); X = np.zeros((n, 3)); X[i, 2] = -1.0; c.load_vec = torch.tensor(X)
        u = np.zeros(6 * n); u[fr] = lu.solve(C.BL.load_vector(c)[fr]); ef = C.L.element_forces(torch.tensor(u.reshape(-1, 6)), c)
        T.append(ef["truss_N"].double().reshape(-1)); B.append(C.L.basic_from_local_torch(ef["beam_local"]).double())
    return torch.stack(T), torch.stack(B)


def forward(P, s, Fz):
    T, B = [], []
    for k in range(0, len(Fz), A.chunk):
        t, b = P.forward(s, Fz[k:k + A.chunk]); T.append(t); B.append(b)
    return torch.cat(T), torch.cat(B)


models = {}
for item in A.models.split(","):
    name, spec = item.split("=", 1); kind, ck = spec.split(":", 1)
    m = EC.build_model(kind, "sqrt_rin"); m.load_state_dict(torch.load(ck, map_location="cpu"))
    P = C.Predictor.__new__(C.Predictor); P.m = m.to(A.device).eval(); P.route = "direct"; P.device = A.device; models[name] = P
rows = {}
for sname, G_ in ev.sets:
    if not sname.endswith("_girder"): continue
    R = []
    for G in G_:
        s0, mk, kinds = G["s"], G["mask"], G["kinds"]; xp = piers(s0)
        if len(xp) - 1 not in (2, 3): continue
        r = dict(file=str(G["file"]), n_spans=len(xp) - 1); Mb = s0.beam_index.shape[1]; mkn = mk.numpy()
        for rho in RHOS:
            s, xn, w = warp(s0, xp, rho); dk = LC.Deck(s.pos.numpy(), s.bc_mask_dof.numpy()); ld = np.flatnonzero(dk.loadable)
            F = np.array([o[0] for o in dk.sweep_patch(P_REF, 0.2, 20) + dk.sweep_axles(P_REF, 20)]); c = torch.tensor(-F[:, ld])
            Ht, Hb = fe_columns(s, ld); EF = C.util_batch(s, c @ Ht, torch.einsum("ck,kbj->cbj", c, Hb)).max(0).values
            if rho == 1.0:                                                   # control: the stored FE envelope is reproduced (up to the load scale)
                ii = np.flatnonzero(np.isin(kinds, EV.SWEEP_KINDS)); E0 = G["uF"][ii].max(0).values
                r["repro"] = C.gn(EF * float((E0 * mk).max() / (EF * mk).max()), E0, mk)
            pos = s.pos.numpy(); bi = s.beam_index.numpy(); xm = 0.5 * (pos[bi[0], 0] + pos[bi[1], 0]); sp = np.clip(np.searchsorted(xn, xm) - 1, 0, len(w) - 1)
            M = float((EF * mk).max()); gov = (mkn[:Mb] > 0.5) & (EF.numpy()[:Mb] >= 0.5 * M); lg = gov & (w[sp] > 1); sh = gov & (w[sp] == 1)
            for name, P in models.items():
                t, b = forward(P, s, F); EP = C.util_batch(s, t, b).max(0).values; d = (EP - EF).numpy()[:Mb] / M
                r[f"err_{name}_{rho}"] = C.gn(EP, EF, mk)
                if rho > 1: r[f"slong_{name}_{rho}"] = float(d[lg].mean()) if lg.any() else None; r[f"sshort_{name}_{rho}"] = float(d[sh].mean()) if sh.any() else None
        R.append(r)
    rows[sname] = R; print(sname, len(R), "structures; spans", {k: sum(r["n_spans"] == k for r in R) for k in (2, 3)}, "repro max", max(r["repro"] for r in R), flush=True)
out = {}
for sname, R in rows.items():
    o = dict(n=len(R))
    for k in R[0]:
        v = [r[k] for r in R if r.get(k) is not None]
        if k.startswith("err_"): o[k + "_P90"] = float(np.quantile(v, .9))
        if k.startswith(("slong_", "sshort_")): o[k + "_median"] = float(np.median(v))
    out[sname] = o
json.dump(dict(summary=out, rows=rows), open(A.out, "w"), indent=1)
names = list(models)
for sname, o in out.items():
    for rho in RHOS:
        print(sname, "rho", rho, {n_: round(o[f"err_{n_}_{rho}_P90"], 4) for n_ in names},
              ({n_: (round(o[f"slong_{n_}_{rho}_median"], 3), round(o[f"sshort_{n_}_{rho}_median"], 3)) for n_ in names} if rho > 1 else ""), flush=True)
