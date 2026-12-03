"""Can a non-linear surrogate be turned into a usable influence operator by a simple linear wrapper? (new file; exploratory,
development set, frozen checkpoints, no training; written 2026-11-24 after the sealed analysis.)

For a model m and a structure S, influence columns are extracted at amplitude a with the zero-load response removed:
    H^(a) e_i = [ m(S, -a e_i) - m(S, 0) ] / a           for every loadable deck node i (eaai2_loads_L.eval_unit_nodes)
and every stored load case is reconstructed by superposition, s = sum_i (-F_i) H^(a) e_i.
Amplitudes: "unit" = 1 (force unit of the data; the convention of eaai2_infl_L.py) and 0.5 a_t, a_t, 2 a_t, with
a_t = median non-zero nodal force of the structure's sweep cases (a magnitude the models saw in training).
Per structure (edit state, main members, true utilisation, envelope sw_both as in eaai2_validate_L):
    err[v]    env_gn of variant v against FE              v in direct, unit, 0.5a, a, 2a
    inc[v]    env_gn of variant v against the model's own direct prediction (reuse inconsistency)
    amp       env_gn between the 0.5 a_t and the 2 a_t reconstruction (dependence on the extraction convention)
Reported: P90 over structures for homog_all / het_all, per seed.
Reading rule written BEFORE the run: the wrapper is a sufficient substitute if, for one fixed amplitude, wrapped N has a P90
error not more than 10 % above L's direct error in both sets on average over the seeds; otherwise it is not. A reuse
inconsistency below 0.01 (1 % of the maximum utilisation) is called negligible.

  python code/eaai2_linwrap_L.py --models L_s0=L:<ckpt>,N_s0=N:<ckpt>,... --out x.json [--skip 100 --n 100]
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import eaai2_common_L as EC  # noqa: E402
import eaai2_evalcore_L as C  # noqa: E402
import eaai2_validate_L as EV  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--models", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--dir", default=EC.V2_DEV); ap.add_argument("--skip", type=int, default=100); ap.add_argument("--n", type=int, default=100)
ap.add_argument("--device", default="cuda"); ap.add_argument("--chunk", type=int, default=256)
A = ap.parse_args()
ev = EV.Evaluator(A.device, 3, A.dir, A.skip + A.n, "true", "main"); torch = C.torch
ev.sets = [(n, g[A.skip:]) for n, g in ev.sets]                              # structures skip .. skip + n - 1 (not the selection subset)
VARS = ("direct", "unit", "0.5a", "a", "2a")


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
        R = []
        for G in G_:
            s, uF, mk, kinds, ld = G["s"], G["uF"], G["mask"], G["kinds"], G["ld"]; Fz = np.asarray(G["Fz"], dtype=np.float64); n = s.pos.shape[0]
            ii = np.flatnonzero(np.isin(kinds, EV.SWEEP_KINDS)); EF = uF[ii].max(0).values
            nz = np.abs(Fz[ii]); a_t = float(np.median(nz[nz > 0])); amps = {"unit": 1.0, "0.5a": 0.5 * a_t, "a": a_t, "2a": 2.0 * a_t}
            assert np.abs(np.delete(Fz[ii], ld, axis=1)).max(initial=0) == 0
            tN, qb = forward(P, s, Fz[ii]); E = {"direct": C.util_batch(s, tN, qb).max(0).values}
            U = np.zeros((1 + 4 * len(ld), n))
            for j, a in enumerate(amps.values()): U[1 + j * len(ld) + np.arange(len(ld)), ld] = -a
            t, b = forward(P, s, U); c = torch.tensor(-Fz[ii][:, ld])
            for j, (v, a) in enumerate(amps.items()):
                sl = slice(1 + j * len(ld), 1 + (j + 1) * len(ld)); Ht, Hb = (t[sl] - t[:1]) / a, (b[sl] - b[:1]) / a
                E[v] = C.util_batch(s, c @ Ht, torch.einsum("ck,kbj->cbj", c, Hb)).max(0).values
            r = dict(a_t=a_t, n_ld=len(ld), zero=float(C.util_batch(s, t[:1], b[:1]).max() / EF.max()), amp=C.gn(E["0.5a"], E["2a"], mk))
            for v in VARS: r["err_" + v] = C.gn(E[v], EF, mk); r["inc_" + v] = C.gn(E[v], E["direct"], mk)
            R.append(r)
        rows[sname] = R
    out = {}
    for grp in ("homog", "het"):
        R = [r for n_, rr in rows.items() if n_.startswith(grp + "_") for r in rr]
        out[grp + "_all"] = dict(n=len(R), a_t_median=float(np.median([r["a_t"] for r in R])), **{k: float(np.quantile([r[k] for r in R], .9)) for k in R[0] if k not in ("a_t", "n_ld")})
    for fam in rows: out[fam] = {k: float(np.quantile([r[k] for r in rows[fam]], .9)) for k in rows[fam][0] if k not in ("a_t", "n_ld")}
    res[name] = dict(ckpt=ck, summary=out); json.dump(res, open(A.out, "w"), indent=1)
    for g in ("homog_all", "het_all"):
        o = out[g]; print(name, g, "err", {v: round(o["err_" + v], 4) for v in VARS}, "| inc", {v: round(o["inc_" + v], 4) for v in VARS[1:]},
                          "| amp", round(o["amp"], 4), "| zero-load", round(o["zero"], 4), "| a_t", round(o["a_t_median"], 1), flush=True)
