"""Second linear wrapper of a non-linear surrogate: least-squares influence operator fitted on loads of the training kinds
(new file; exploratory, development set, frozen checkpoints, no training; written 2026-11-25 before the run).

eaai2_linwrap_L.py extracted columns from single-node forces, which the training sampler never produces. Here the wrapper
only queries the model with load patterns of the kinds it was trained on. Per structure S, with n = loadable deck nodes:
    probes  f_k, k = 1 .. 5 n : Deck.draw of kind axles (50 %), patch (35 %), full (15 %), each scaled to max |f| = 1
            (the non-linear twin is positively homogeneous, so the scale carries no information); fixed seed per structure
    fit     H = argmin sum_k | m(S, f_k) - H f_k |^2        (minimum-norm least squares, float64)
    reuse   every sweep case is predicted as H f
    hold    n further probes, not used in the fit
Reported per structure (edit state, main members, true utilisation, envelope sw_both, as in eaai2_validate_L):
    err_direct / err_fit   env_gn against FE of the direct prediction / of the fitted operator
    inc_fit                env_gn of the fitted operator against the model's own direct envelope
    hold                   median over held-out probes of max |u_fit - u_model| / max u_model  (quality of the linear fit)
P90 over structures for homog_all / het_all and per family.
Reading rule written BEFORE the run (same as eaai2_linwrap_L): the wrapper is a sufficient substitute if wrapped N has a P90
error not more than 10 % above L's direct error in both sets on average over the seeds; inc_fit below 0.01 = negligible.
Not covered: 'lines' and dead-load kinds of sampler R2; other fitting sets or regularisation.

Added 2026-11-25 after the development run (defaults unchanged): --sealed reads a sealed test directory (post hoc analysis on
the final test set, approved by the author 2026-11-25; wrapper, probes and reading rule frozen as above); "cover" = relative
part of the sweep loads outside the row space of the fit probes, | C (I - X^+ X) |_F / | C |_F; --dump stores per-structure rows.

  python code/eaai2_linwrap_fit_L.py --models L_s0=L:<ckpt>,N_s0=N:<ckpt>,... --out x.json [--skip 100 --n 100]
"""
import argparse, json, os, sys, zlib

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import eaai2_common_L as EC  # noqa: E402
import eaai2_evalcore_L as C  # noqa: E402
import eaai2_validate_L as EV  # noqa: E402
import loadcases_L as LC  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--models", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--dir", default=EC.V2_DEV); ap.add_argument("--skip", type=int, default=100); ap.add_argument("--n", type=int, default=100)
ap.add_argument("--device", default="cuda"); ap.add_argument("--chunk", type=int, default=256); ap.add_argument("--mult", type=int, default=5)
ap.add_argument("--sealed", action="store_true"); ap.add_argument("--dump", default="")
A = ap.parse_args()
ev = EV.Evaluator(A.device, 3, A.dir, A.skip + A.n, "true", "main", sealed=A.sealed); torch = C.torch
ev.sets = [(n, g[A.skip:]) for n, g in ev.sets]
KINDS, PK = ("axles", "patch", "full"), (0.50, 0.35, 0.15)


def probes(G, fam):
    dk = C.deck(G["b"]); ld = np.flatnonzero(dk.loadable); rs = np.random.default_rng(zlib.crc32(str(G["file"]).encode()))
    F = []
    for _ in range((A.mult + 1) * len(ld)):
        fz, _m = dk.draw(KINDS[int(rs.choice(3, p=PK))], rs, LC.P_RANGE[fam]); F.append(fz / np.abs(fz).max())
    return ld, np.array(F)


def forward(P, s, Fz):
    T, B = [], []
    for k in range(0, len(Fz), A.chunk):
        t, b = P.forward(s, Fz[k:k + A.chunk]); T.append(t); B.append(b)
    return torch.cat(T), torch.cat(B)


res = {}
for item in A.models.split(","):
    name, spec = item.split("=", 1); kind, ck = spec.split(":", 1)
    m = EC.build_model(kind, "sqrt_rin"); m.load_state_dict(torch.load(ck, map_location="cpu")); m = m.to(A.device).eval()
    P = C.Predictor.__new__(C.Predictor); P.m = m; P.route = "direct"; P.device = A.device; rows = {}
    for sname, G_ in ev.sets:
        fam = sname.split("_", 1)[1]; R = []
        for G in G_:
            s, uF, mk, kinds = G["s"], G["uF"], G["mask"], G["kinds"]; Fz = np.asarray(G["Fz"], dtype=np.float64)
            ii = np.flatnonzero(np.isin(kinds, EV.SWEEP_KINDS)); EF = uF[ii].max(0).values
            ld, F = probes(G, fam); nf = A.mult * len(ld)
            assert np.abs(np.delete(Fz[ii], ld, axis=1)).max(initial=0) == 0
            tN, qb = forward(P, s, Fz[ii]); Ed = C.util_batch(s, tN, qb).max(0).values
            t, b = forward(P, s, F); Mt, Mb = t.shape[1], b.shape[1]
            X = torch.tensor(-F[:, ld]); Y = torch.cat([t, b.reshape(len(F), -1)], 1)
            sol = torch.linalg.lstsq(X[:nf], Y[:nf], driver="gelsd"); H = sol.solution                     # (n_ld, Mt + 6 Mb)

            def apply(c):
                y = c @ H; return C.util_batch(s, y[:, :Mt], y[:, Mt:].reshape(len(c), Mb, 6))
            Cs = torch.tensor(-Fz[ii][:, ld]); Ef = apply(Cs).max(0).values
            cover = float(torch.linalg.norm(Cs - Cs @ torch.linalg.pinv(X[:nf]) @ X[:nf]) / torch.linalg.norm(Cs))
            uh, um = apply(X[nf:]), C.util_batch(s, t[nf:], b[nf:])
            hold = float(np.median(((uh - um).abs().max(1).values / um.max(1).values).numpy()))
            R.append(dict(file=str(G["file"]), cover=cover, n_ld=len(ld), rank=int(sol.rank), err_direct=C.gn(Ed, EF, mk), err_fit=C.gn(Ef, EF, mk), inc_fit=C.gn(Ef, Ed, mk), hold=hold))
        rows[sname] = R
    Q = lambda R: {k: float(np.quantile([r[k] for r in R], .9)) for k in ("err_direct", "err_fit", "inc_fit", "hold", "cover")}  # noqa: E731
    out = {}
    for grp in ("homog", "het"):
        R = [r for n_, rr in rows.items() if n_.startswith(grp + "_") for r in rr]
        out[grp + "_all"] = dict(n=len(R), rank_deficient=int(sum(r["rank"] < r["n_ld"] for r in R)), **Q(R))
    for f_ in rows: out[f_] = Q(rows[f_])
    res[name] = dict(ckpt=ck, summary=out); json.dump(res, open(A.out, "w"), indent=1)
    if A.dump: json.dump(rows, open(f"{A.dump}_{name}.json", "w"))
    for g in ("homog_all", "het_all"): print(name, g, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out[g].items()}, flush=True)
