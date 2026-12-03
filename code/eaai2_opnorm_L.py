"""Worst-case scaled member-force error of influence operators over the load subspace spanned by the wrapper's probes (new
file; exploratory, development set, existing checkpoints, no training; written 2026-11-29 BEFORE the run; plan and reading
rule in eaai_v2/logs/y_20261126/PLAN_OPNORM_20261129.md, where H_FE, H_L, H_fit, Q, W, r_max and r_rms are defined).
FE columns, probes and the least-squares fit are those of eaai2_opeval_L.py / eaai2_linwrap_fit_L.py.

  python code/eaai2_opnorm_L.py --models L_s0=L:<ckpt>,N_s0=N:<ckpt>,... --out x.json [--skip 100 --n 100 --device cuda]
KIND L: the operator is read from the n unit loads (exact for a load-linear model); any other KIND: fitted operator.
"""
import argparse, json, os, sys, types, zlib
import numpy as np
import scipy.sparse.linalg as spla

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eaai2_common_L as EC  # noqa: E402
import eaai2_evalcore_L as C  # noqa: E402
import eaai2_validate_L as EV  # noqa: E402
import loadcases_L as LC  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--models", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--dir", default=EC.V2_DEV); ap.add_argument("--skip", type=int, default=100); ap.add_argument("--n", type=int, default=100)
ap.add_argument("--device", default="cuda"); ap.add_argument("--threads", type=int, default=8); ap.add_argument("--chunk", type=int, default=256)
ap.add_argument("--mult", type=int, default=5)
A = ap.parse_args()
ev = EV.Evaluator(A.device, A.threads, A.dir, A.skip + A.n, "true", "main"); torch = C.torch
ev.sets = [(n, g[A.skip:]) for n, g in ev.sets]
KINDS, PK = ("axles", "patch", "full"), (0.50, 0.35, 0.15)


def probes(G, fam):                                                          # identical to eaai2_linwrap_fit_L.probes
    dk = C.deck(G["b"]); ld = np.flatnonzero(dk.loadable); rs = np.random.default_rng(zlib.crc32(str(G["file"]).encode()))
    F = []
    for _ in range((A.mult + 1) * len(ld)):
        fz, _m = dk.draw(KINDS[int(rs.choice(3, p=PK))], rs, LC.P_RANGE[fam]); F.append(fz / np.abs(fz).max())
    return dk, ld, np.array(F)[:A.mult * len(ld)]


def fe_columns(s, ld):                                                       # as eaai2_spanratio_L.fe_columns
    fr = C.BL.free_dofs(s); lu = spla.splu(C.BL.assemble(s)[fr][:, fr].tocsc()); n = s.pos.shape[0]; T, B = [], []
    for i in ld:
        c = types.SimpleNamespace(**vars(s)); X = np.zeros((n, 3)); X[i, 2] = -1.0; c.load_vec = torch.tensor(X)
        u = np.zeros(6 * n); u[fr] = lu.solve(C.BL.load_vector(c)[fr]); ef = C.L.element_forces(torch.tensor(u.reshape(-1, 6)), c)
        T.append(ef["truss_N"].double().reshape(-1)); B.append(C.L.basic_from_local_torch(ef["beam_local"]).double())
    return torch.stack(T), torch.stack(B)


def flat(P, s, Fz):
    T, B = [], []
    for k in range(0, len(Fz), A.chunk):
        t, b = P.forward(s, Fz[k:k + A.chunk]); T.append(t); B.append(b)
    return torch.cat([torch.cat(T), torch.cat(B).reshape(len(Fz), -1)], 1)


def weights(s, mk):
    """Linear scaling of [truss N (Mt), beam basic forces (Mb x 6)] by the resistances used in util_batch; main members."""
    Ar, Iy, Iz = s.beam_A.double(), s.beam_Iy.double(), s.beam_Iz.double(); Mb = Ar.shape[0]; mk = mk.double()
    if C.RF["UTIL_TRUE"] and getattr(s, "beam_Wy", None) is not None: Sy, Sz = s.beam_Wy.double(), s.beam_Wz.double()
    else: Sy, Sz = Iy / (0.5 * torch.sqrt(12 * Iy / Ar)), Iz / (0.5 * torch.sqrt(12 * Iz / Ar))
    z = torch.zeros_like(Ar); wb = torch.stack([1 / (C.FY * Ar), z, 1 / (C.FY * Sy), 1 / (C.FY * Sy), 1 / (C.FY * Sz), 1 / (C.FY * Sz)], 1) * mk[:Mb, None]
    return torch.cat([mk[Mb:] / (C.FY * s.member_A.double()), wb.reshape(-1)])


models = {}
for item in A.models.split(","):
    name, spec = item.split("=", 1); kind, ck = spec.split(":", 1)
    m = EC.build_model(kind, "sqrt_rin"); m.load_state_dict(torch.load(ck, map_location="cpu"))
    P = C.Predictor.__new__(C.Predictor); P.m = m.to(A.device).eval(); P.route = "direct"; P.device = A.device; models[name] = (kind, P)
sn = lambda M: float(torch.linalg.matrix_norm(M, 2)); fn = lambda M: float(torch.linalg.matrix_norm(M))  # noqa: E731
rows = {}
for sname, G_ in ev.sets:
    fam = sname.split("_", 1)[1]; R = []
    for G in G_:
        s, mk = G["s"], G["mask"]; dk, ld, Fp = probes(G, fam); Ht, Hb = fe_columns(s, ld); W = weights(s, mk)
        HF = torch.cat([Ht, Hb.reshape(len(ld), -1)], 1) * W; X = torch.tensor(-Fp[:, ld])
        _u, sv, Vh = torch.linalg.svd(X, full_matrices=False); rank = int((sv > sv[0] * 1e-10).sum()); Q = Vh[:rank].T      # (n_ld, rank)
        d0, d1 = sn(Q.T @ HF), fn(Q.T @ HF); U = np.zeros((len(ld), dk.n)); U[np.arange(len(ld)), ld] = -1.0
        r = dict(file=str(G["file"]), n_ld=len(ld), rank=rank)
        for name, (kind, P) in models.items():
            H = flat(P, s, U) if kind == "L" else torch.linalg.lstsq(X, flat(P, s, Fp), driver="gelsd").solution
            E = Q.T @ (H * W - HF); r[name] = dict(r_max=sn(E) / d0, r_rms=fn(E) / d1)
        R.append(r)
    rows[sname] = R; print(sname, len(R), "structures | rank-deficient", sum(r["rank"] < r["n_ld"] for r in R), flush=True)
out = {}
for grp in ("homog", "het"):
    R = [r for n_, rr in rows.items() if n_.startswith(grp + "_") for r in rr]; o = dict(n=len(R))
    for name in models:
        o[name] = {k: dict(P90=float(np.quantile([r[name][k] for r in R], .9)), median=float(np.median([r[name][k] for r in R]))) for k in ("r_max", "r_rms")}
    out[grp] = o
json.dump(dict(summary=out, rows=rows), open(A.out, "w"), indent=1)
for grp, o in out.items():
    for k in ("r_max", "r_rms"): print(grp, k, "P90", {n_: round(o[n_][k]["P90"], 4) for n_ in models}, flush=True)
