"""Variant of eaai2_opeval_L.py with a CHOICE OF FITTING LOADS (new file, 2026-11-29, written before the run; plan and reading rule
in eaai_v2/logs/y_20261126/PLAN_FULLRANK_FIT_20261129.md): --probes mixed | R2 | unitR2. Everything else as in the original:

FE-referenced accuracy of the reusable influence operator on independent loads (new file; exploratory, development set,
existing checkpoints, no training; written 2026-11-28 BEFORE the run, plan in eaai_v2/logs/y_20261126/PLAN_OPEVAL_20261128.md).

Gap addressed: the envelope endpoint and eaai2_linwrap_fit_L.py score FE accuracy only on the 40 sweep cases; the held-out
probes there test the wrapper against the model, not against FE. Here member FORCES are scored against FE, case by case,
before any maximum over load positions.

Per structure S (edit state; n = loadable deck nodes):
    FE operator   one factorisation, unit vertical load at every loadable node (as eaai2_spanratio_L.fe_columns); the FE
                  answer to any vertical deck load is exact by superposition. Control: the stored sweep envelope is reproduced.
    wrapper       H = least-squares fit to the model's answers on 5 n probes of kinds axles / patch / full, EXACTLY the
                  probes of eaai2_linwrap_fit_L.py (same generator, same seed); rank and condition of the probe matrix reported.
    test loads    none of them is used in the fit (own random stream):
        sweep     the 40 stored sweep cases (reference set of the endpoint)
        in        40 fresh draws of the probe kinds (axles 50 %, patch 35 %, full 15 %)
        deadlive  20 draws of the training kind 'deadlive' (not among the probe kinds)
        axle1     20 single axles on ONE side of the deck at a random position (inside the training kind 'axles', but the
                  most concentrated physical load it contains)
        unit      a unit load at every loadable node = the columns of the operator (never produced by the training sampler)
    cover         share of the test-load norm inside the row space of the probe matrix (1 = spanned by the probes)
Per case c and predictor p (direct model output; fitted operator), main members only:
    f_c = max_m U(q_p - q_FE) / max_m U(q_FE)     utilisation of the force residual: all six beam components and the truss
                                                   force, signed difference, no maximum over cases
    u_c = gn of U(q_p) against U(q_FE)             the endpoint's error measure applied to the single case
Per structure: median and P90 of f_c over the cases of a set, median of u_c. Reported: P90 (and median) over structures of
the per-structure MEDIAN f (key f_med), of the per-structure P90 f (f_p90) and of u (u_med), for homog / het.

  python code/eaai2_opeval_L.py --models L_s0=L:<ckpt>,N_s0=N:<ckpt>,... --out x.json [--skip 100 --n 100 --device cpu]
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
ap.add_argument("--device", default="cpu"); ap.add_argument("--threads", type=int, default=8); ap.add_argument("--chunk", type=int, default=256)
ap.add_argument("--mult", type=int, default=5); ap.add_argument("--probes", default="mixed", choices=["mixed", "R2", "unitR2"])
A = ap.parse_args()
ev = EV.Evaluator(A.device, A.threads, A.dir, A.skip + A.n, "true", "main"); torch = C.torch
ev.sets = [(n, g[A.skip:]) for n, g in ev.sets]
KINDS, PK = ("axles", "patch", "full"), (0.50, 0.35, 0.15)
SETS = ("sweep", "in", "deadlive", "axle1", "unit")


def probes_mixed(G, fam):                                                          # identical to eaai2_linwrap_fit_L.probes
    dk = C.deck(G["b"]); ld = np.flatnonzero(dk.loadable); rs = np.random.default_rng(zlib.crc32(str(G["file"]).encode()))
    F = []
    for _ in range((A.mult + 1) * len(ld)):
        fz, _m = dk.draw(KINDS[int(rs.choice(3, p=PK))], rs, LC.P_RANGE[fam]); F.append(fz / np.abs(fz).max())
    return dk, ld, np.array(F)[:A.mult * len(ld)]


def probes(G, fam):
    """mixed = the original set; R2 = 5 n draws of the training mixture R2 (no dead load, stored-pattern draws skipped);
    unitR2 = the n unit loads + 4 n draws of R2. Own random stream for R2; every load scaled to unit maximum."""
    dk, ld, Fm = probes_mixed(G, fam)
    if A.probes == "mixed": return dk, ld, Fm
    import eaai2_loads_L as EL2
    rs = np.random.default_rng(zlib.crc32(("fit2|" + str(G["file"])).encode())); F = []; n = len(ld); need = A.mult * n - (n if A.probes == "unitR2" else 0)
    while len(F) < need:
        fz, _m = EL2.sample_train(dk, rs, LC.P_RANGE[fam], sampler="R2", dead=None)
        if fz is None or np.abs(fz).max() == 0 or np.abs(np.delete(fz, ld)).max(initial=0) > 0: continue
        F.append(fz / np.abs(fz).max())
    F = np.array(F)
    if A.probes == "unitR2":
        U = np.zeros((n, dk.n)); U[np.arange(n), ld] = -1.0; F = np.concatenate([U, F])
    return dk, ld, F


def tests(G, dk, ld, fam, Fsw):
    rs = np.random.default_rng(zlib.crc32(("opeval|" + str(G["file"])).encode())); pr = LC.P_RANGE[fam]; T = dict(sweep=Fsw)
    T["in"] = np.array([dk.draw(KINDS[int(rs.choice(3, p=PK))], rs, pr)[0] for _ in range(40)])
    T["deadlive"] = np.array([dk.draw("deadlive", rs, pr)[0] for _ in range(20)])
    ax = []
    while len(ax) < 20:
        fz = dk.axles([rs.uniform(dk.x0, dk.x1)], [rs.uniform(*pr)], sides=("L", "R")[int(rs.integers(2))])
        if np.abs(fz).max() > 0: ax.append(fz)
    T["axle1"] = np.array(ax); U = np.zeros((len(ld), dk.n)); U[np.arange(len(ld)), ld] = -1.0; T["unit"] = U
    for k, F in T.items(): assert np.abs(np.delete(F, ld, axis=1)).max(initial=0) == 0, k
    return T


def fe_columns(s, ld):                                                       # as eaai2_spanratio_L.fe_columns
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


def score(s, mk, t, b, tF, bF):
    uF = C.util_batch(s, tF, bF); f = ((C.util_batch(s, t - tF, b - bF) * mk).max(1).values / (uF * mk).max(1).values).numpy()
    u = C.gn_batch(C.util_batch(s, t, b), uF, mk)
    return dict(f_med=float(np.median(f)), f_p90=float(np.quantile(f, .9)), u_med=float(np.median(u)))


models = {}
for item in A.models.split(","):
    name, spec = item.split("=", 1); kind, ck = spec.split(":", 1)
    m = EC.build_model(kind, "sqrt_rin"); m.load_state_dict(torch.load(ck, map_location="cpu"))
    P = C.Predictor.__new__(C.Predictor); P.m = m.to(A.device).eval(); P.route = "direct"; P.device = A.device; models[name] = P
rows = {}
for sname, G_ in ev.sets:
    fam = sname.split("_", 1)[1]; R = []
    for G in G_:
        s, uF, mk, kinds = G["s"], G["uF"], G["mask"], G["kinds"]; Fz = np.asarray(G["Fz"], dtype=np.float64)
        ii = np.flatnonzero(np.isin(kinds, EV.SWEEP_KINDS)); dk, ld, Fp = probes(G, fam); T = tests(G, dk, ld, fam, Fz[ii])
        Ht, Hb = fe_columns(s, ld); Mt, Mb = Ht.shape[1], Hb.shape[1]
        fe = lambda F: ((c := torch.tensor(-F[:, ld])) @ Ht, torch.einsum("ck,kbj->cbj", c, Hb))  # noqa: E731
        E0 = uF[ii].max(0).values; EF = C.util_batch(s, *fe(T["sweep"])).max(0).values
        X = torch.tensor(-Fp[:, ld]); sv = torch.linalg.svdvals(X); rank = int((sv > sv[0] * 1e-10).sum()); Pr = torch.linalg.pinv(X) @ X
        r = dict(file=str(G["file"]), n_ld=len(ld), rank=rank, cond=float(sv[0] / sv[rank - 1]), repro=C.gn(EF, E0, mk),
                 cover={k: float(1 - torch.linalg.norm((c := torch.tensor(-F[:, ld])) - c @ Pr) / torch.linalg.norm(c)) for k, F in T.items()})
        FE = {k: fe(F) for k, F in T.items()}
        for name, P in models.items():
            t, b = forward(P, s, Fp); H = torch.linalg.lstsq(X, torch.cat([t, b.reshape(len(Fp), -1)], 1), driver="gelsd").solution
            for k, F in T.items():
                td, bd = forward(P, s, F); y = torch.tensor(-F[:, ld]) @ H
                r[f"{name}|direct|{k}"] = score(s, mk, td, bd, *FE[k]); r[f"{name}|fit|{k}"] = score(s, mk, y[:, :Mt], y[:, Mt:].reshape(len(F), Mb, 6), *FE[k])
                if k == "sweep":
                    r[f"{name}|direct|env"] = C.gn(C.util_batch(s, td, bd).max(0).values, E0, mk); r[f"{name}|fit|env"] = C.gn(C.util_batch(s, y[:, :Mt], y[:, Mt:].reshape(len(F), Mb, 6)).max(0).values, E0, mk)
        R.append(r)
    rows[sname] = R; print(sname, len(R), "structures | repro max", round(max(r["repro"] for r in R), 5), "| rank-deficient", sum(r["rank"] < r["n_ld"] for r in R), flush=True)
out = {}
for grp in ("homog", "het"):
    R = [r for n_, rr in rows.items() if n_.startswith(grp + "_") for r in rr]; o = dict(n=len(R), rank_deficient=int(sum(r["rank"] < r["n_ld"] for r in R)),
        cond_median=float(np.median([r["cond"] for r in R])), cover={k: float(np.quantile([r["cover"][k] for r in R], .1)) for k in SETS})
    for key in R[0]:
        if key.endswith("|env"): o[key] = dict(P90=float(np.quantile([r[key] for r in R], .9)))
        elif "|" in key: o[key] = {m_: dict(P90=float(np.quantile([r[key][m_] for r in R], .9)), median=float(np.median([r[key][m_] for r in R]))) for m_ in ("f_med", "f_p90", "u_med")}
    out[grp] = o
json.dump(dict(summary=out, rows=rows), open(A.out, "w"), indent=1)
for grp, o in out.items():
    print(grp, "n", o["n"], "rank-deficient", o["rank_deficient"], "cond median", round(o["cond_median"], 1), "cover P10", {k: round(v, 3) for k, v in o["cover"].items()})
    for k in SETS:
        print(" ", k, {key.rsplit("|", 1)[0]: round(o[key]["f_med"]["P90"], 4) for key in o if key.endswith("|" + k)}, flush=True)
    print("  env", {key.rsplit("|", 1)[0]: round(o[key]["P90"], 4) for key in o if key.endswith("|env")}, flush=True)
