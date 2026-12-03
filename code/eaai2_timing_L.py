"""Timing reference (new file; development structures, frozen checkpoints, no training; 2026-11-25). Per structure, for the
40 stored sweep cases: FE (sparse factorisation once + 40 solves + element forces, CPU, scipy splu); L and N direct (one batch
of 40 load cases; wall time incl. transfer; after warm-up); least-squares wrapper of N (5 n probe queries + solve).
Medians over structures. No speed claim against FE is made from these numbers.
  python code/eaai2_timing_L.py --L <ckpt> --N <ckpt> --out x.json [--device cuda|cpu]"""
import argparse, json, os, sys, time, types
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, scipy.sparse.linalg as spla  # noqa: E402
import eaai2_common_L as EC, eaai2_evalcore_L as C, eaai2_validate_L as EV  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--L", required=True); ap.add_argument("--N", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--device", default="cuda"); ap.add_argument("--skip", type=int, default=100); ap.add_argument("--n", type=int, default=10); A = ap.parse_args()
ev = EV.Evaluator(A.device, 3, EC.V2_DEV, A.skip + A.n, "true", "main"); torch = C.torch
def mk(kind, ck):
    m = EC.build_model(kind, "sqrt_rin"); m.load_state_dict(torch.load(ck, map_location="cpu")); P = C.Predictor.__new__(C.Predictor); P.m = m.to(A.device).eval(); P.route = "direct"; P.device = A.device; return P
PL, PN = mk("L", A.L), mk("N", A.N)
def sync():
    if A.device == "cuda": torch.cuda.synchronize()
def tm(f):
    sync(); t = time.perf_counter(); f(); sync(); return time.perf_counter() - t
R = []
for sname, G_ in ev.sets:
    for G in G_[A.skip:]:
        s = G["s"]; Fz = np.asarray(G["Fz"], dtype=np.float64); ii = np.flatnonzero(np.isin(G["kinds"], EV.SWEEP_KINDS)); F = Fz[ii]; n = s.pos.shape[0]
        ld = np.flatnonzero(C.deck(G["b"]).loadable)
        def fe():
            fr = C.BL.free_dofs(s); lu = spla.splu(C.BL.assemble(s)[fr][:, fr].tocsc())
            for fz in F:
                c = types.SimpleNamespace(**vars(s)); X = np.zeros((n, 3)); X[:, 2] = fz; c.load_vec = torch.tensor(X)
                u = np.zeros(6 * n); u[fr] = lu.solve(C.BL.load_vector(c)[fr]); C.L.element_forces(torch.tensor(u.reshape(-1, 6)), c)
        def fe_fact():
            fr = C.BL.free_dofs(s); spla.splu(C.BL.assemble(s)[fr][:, fr].tocsc())
        Pr = np.random.default_rng(0).random((5 * len(ld), n)) * 0; Pr[:, ld] = -np.random.default_rng(0).random((5 * len(ld), len(ld)))
        def wrap():
            Y = []
            for k in range(0, len(Pr), 256):
                t, b = PN.forward(s, Pr[k:k + 256]); Y.append(torch.cat([t, b.reshape(len(t), -1)], 1))
            torch.linalg.lstsq(torch.tensor(-Pr[:, ld]), torch.cat(Y), driver="gelsd")
        PL.forward(s, F); PN.forward(s, F)                                    # warm-up
        R.append(dict(set=sname, n_nodes=n, n_members=int(s.beam_index.shape[1] + s.member_index.shape[1]), n_ld=len(ld), fe=tm(fe), fe_fact=tm(fe_fact),
                      L=min(tm(lambda: PL.forward(s, F)) for _ in range(3)), N=min(tm(lambda: PN.forward(s, F)) for _ in range(3)), wrap=tm(wrap)))
med = {k: float(np.median([r[k] for r in R])) for k in R[0] if k != "set"}; print(A.device, len(R), {k: round(v, 4) for k, v in med.items()})
json.dump(dict(device=A.device, n=len(R), median=med, rows=R), open(A.out, "w"), indent=1)
