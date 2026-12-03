"""Does the 40-position moving-load sweep resolve the envelope? (new file; exploratory, development set, frozen checkpoints,
no training; written 2026-11-25 before the run.)

The primary endpoint uses 20 patch positions + 20 two-axle positions (Deck.sweep_patch / sweep_axles). Here the same two
sweeps are regenerated with npos = 20, 40, 80, 160 positions each. FE reference: one factorisation of the edited structure,
unit loads at the loadable nodes, superposition (linear FE; checked against the stored 40 cases: 'repro'). Per structure
(edit state, main members, true utilisation):
    fe_gap[n]    gn of the FE envelope with n positions against the FE envelope with 160 (what the coarse sweep misses)
    fe_max[n]    structure maximum of the FE envelope with n positions / that with 160
    err[m][n]    gn of model m's envelope against the FE envelope, both with n positions (direct route)
P90 over structures for homog / het; relative reduction of L against N at every n. The load magnitude is arbitrary (FE and L
are linear, N is positively homogeneous, gn is normalised).
Reading rule written before the run: the 40-position endpoint is called adequate if the P90 of fe_gap[20] is below 0.02 and
the L-vs-N reduction at n = 160 differs from that at n = 20 by less than 5 percentage points in both sets.

  python code/eaai2_sweepref_L.py --models L_s0=L:<ckpt>,N_s0=N:<ckpt> --out x.json [--skip 100 --n 30]
"""
import argparse, json, os, sys, types

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import scipy.sparse.linalg as spla  # noqa: E402
import eaai2_common_L as EC  # noqa: E402
import eaai2_evalcore_L as C  # noqa: E402
import eaai2_validate_L as EV  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--models", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--dir", default=EC.V2_DEV); ap.add_argument("--skip", type=int, default=100); ap.add_argument("--n", type=int, default=30)
ap.add_argument("--device", default="cuda"); ap.add_argument("--chunk", type=int, default=256)
A = ap.parse_args()
ev = EV.Evaluator(A.device, 3, A.dir, A.skip + A.n, "true", "main"); torch = C.torch
ev.sets = [(n, g[A.skip:]) for n, g in ev.sets]
NP = (20, 40, 80, 160); P_REF = 1.0e5


def fe_columns(s, ld):
    """FE member forces for a unit downward load at every node of ld: (n_ld, Mt), (n_ld, Mb, 6)."""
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
    R = []
    for G in G_:
        s, uF, mk, kinds = G["s"], G["uF"], G["mask"], G["kinds"]; dk = C.deck(G["b"]); ld = np.flatnonzero(dk.loadable)
        ii = np.flatnonzero(np.isin(kinds, EV.SWEEP_KINDS)); EF0 = uF[ii].max(0).values; Ht, Hb = fe_columns(s, ld)
        r = dict(file=str(G["file"])); EFn = {}; F = {}
        for n in NP:
            F[n] = np.array([o[0] for o in dk.sweep_patch(P_REF, 0.2, n) + dk.sweep_axles(P_REF, n)]); c = torch.tensor(-F[n][:, ld])
            assert np.abs(np.delete(F[n], ld, axis=1)).max(initial=0) == 0
            EFn[n] = C.util_batch(s, c @ Ht, torch.einsum("ck,kbj->cbj", c, Hb)).max(0).values
        sc = float((EF0 * (mk if mk is not None else 1)).max() / (EFn[20] * (mk if mk is not None else 1)).max())   # stored P_ref / P_REF
        r["repro"] = C.gn(EFn[20] * sc, EF0, mk)
        for n in NP:
            r[f"fe_gap_{n}"] = C.gn(EFn[n], EFn[160], mk); mm = mk if mk is not None else 1
            r[f"fe_max_{n}"] = float((EFn[n] * mm).max() / (EFn[160] * mm).max())
            for name, P in models.items():
                t, b = forward(P, s, F[n]); r[f"err_{name}_{n}"] = C.gn(C.util_batch(s, t, b).max(0).values, EFn[n], mk)
        R.append(r)
    rows[sname] = R; print(sname, len(R), "repro max", max(r["repro"] for r in R), flush=True)
out = {}
for grp in ("homog", "het"):
    R = [r for n_, rr in rows.items() if n_.startswith(grp + "_") for r in rr]
    o = dict(n=len(R), repro_max=max(r["repro"] for r in R))
    for k in R[0]:
        if k.startswith(("fe_gap", "err_")): o[k + "_P90"] = float(np.quantile([r[k] for r in R], .9))
        if k.startswith("fe_max"): o[k + "_min"] = float(min(r[k] for r in R)); o[k + "_P10"] = float(np.quantile([r[k] for r in R], .1))
    out[grp] = o; print(grp, {k: round(v, 4) for k, v in o.items()}, flush=True)
json.dump(dict(summary=out, rows=rows), open(A.out, "w"), indent=1)
