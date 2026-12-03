"""Mechanics check (no learning): can geometric nonlinearity be reached by a linear force-method solve repeated on the
updated geometry? Synthetic arches of pilot_nl_L. Reference: OpenSees Corotational.
  LIN  linear FE on the initial geometry (reference without nonlinearity)
  A    u_{k+1} = argmin-complementary-energy solve on geometry x0 + u_k (symmetric; kinematics on the updated geometry)
  B    equilibrium on x0 + u_k, kinematics on x0: B_k C^-1 B_0^T u = p (classical second-order theory, unsymmetric)
Also: residual of B(x0 + u_NL) q_NL - p (is the corotational solution in the updated-geometry equilibrium set?).
Metric: P90 over members of |util - util_NL| / max util_NL; median and P90 over graphs, by amplification bin."""
import sys, os, types, json
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pilot_nl_L as NL, forcemethod_L as FM, models_L as L
import openseespy.opensees as ops


def nl_disp(b):
    q = NL.fe(b, True)
    if q is None: return None, None
    u = np.array([ops.nodeDisp(k + 1) for k in range(b.pos.shape[0])])
    return q, u


def mats(b, pos):
    c = types.SimpleNamespace(**vars(b)); c.pos = torch.tensor(pos)
    Bm, free = FM.equilibrium_matrix(c)
    return Bm[free], free


def solve(b, variant, iters=8):
    x0 = b.pos.numpy(); n = x0.shape[0]
    C = FM.flexibility(b); Ci = np.linalg.inv(C)
    B0, free = mats(b, x0)
    p = np.zeros((n, 6)); p[:, :3] = b.load_vec.numpy()[:, :3]; pf = p.ravel()[free]
    u = np.zeros(6 * n); q = None
    for _ in range(iters + 1):
        Bk, _ = mats(b, x0 + u.reshape(n, 6)[:, :3])
        Bt = Bk if variant == "A" else B0
        uf = np.linalg.solve(Bk @ Ci @ Bt.T, pf)
        q = Ci @ (Bt.T @ uf)
        if variant == "LIN": break
        u = np.zeros(6 * n); u[free] = uf
    return torch.tensor(q.reshape(-1, 6))


rows = []
s = 900_000
while len(rows) < 150:
    s += 1
    b = NL.structure(s)
    if not NL.solve_both(b): continue
    qn, un = nl_disp(b); ut = NL.utilisation(b, qn); mx = float(ut.max())
    Bn, free = mats(b, b.pos.numpy() + un[:, :3])
    p = np.zeros((b.pos.shape[0], 6)); p[:, :3] = b.load_vec.numpy()[:, :3]; pf = p.ravel()[free]
    eq = float(np.abs(Bn @ qn.numpy().ravel() - pf).max() / np.abs(pf).max())
    r = dict(amp=b.amp, rho=float(b.rho), eq_nl=eq)
    for v in ("LIN", "A", "B"):
        r[v] = float(((NL.utilisation(b, solve(b, v)) - ut).abs() / mx).quantile(0.9))
    rows.append(r)
amp = np.array([r["amp"] for r in rows])
print(f"n {len(rows)}; equilibrium residual of corotational solution on updated geometry: median {np.median([r['eq_nl'] for r in rows]):.1e} max {max(r['eq_nl'] for r in rows):.1e}")
for lo, hi in ((0, 1.1), (1.1, 1.5), (1.5, 6), (0, 6)):
    m = (amp >= lo) & (amp < hi)
    if m.sum() == 0: continue
    line = f"amp [{lo},{hi}) n={m.sum():3d} "
    for v in ("LIN", "A", "B"):
        x = np.array([r[v] for r in rows])[m]; line += f"| {v} median {np.median(x):.4f} P90 {np.quantile(x, .9):.4f} "
    print(line)
json.dump(rows, open("../pilot_L/force/check_nl_force.json", "w"))
