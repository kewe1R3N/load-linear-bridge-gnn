"""nl17 (DEVELOPMENT SET, EXPLORATORY, arches only, 40 structures, NO training): shared helpers. New file.

Geometric nonlinearity on the op16 arch selection (pilot_L/op16/ops.pkl, groups homog_arch / het_arch, 20 each, edit state
= diag13/op16: one beam with I_y, I_z, J x 2). OpenSees rebuild as code/real_nl_L.py (elasticBeamColumn + truss, Linear or
Corotational + corotTruss), but kept alive so that a nonlinear dead-load state can be reused for many live-load increments.

Conventions (op16 / diag13): a (n_ld,) coefficients on the loadable nodes, a_j > 0 = downward load a_j [N];
q = [truss N (Mt) | beam basic (Mb, 6) row-major], linear q(a) = a @ H (H = pilot_L/diag10/feH_edit.pkl, via ops.pkl).

Dead / live definition (from loadcases_L.Deck.draw('deadlive'): full pattern P (1 - rho) + patch with q = rho P,
rho ~ U(0.2, 0.7)): we take the mean live fraction rho = 0.45 and the mean full pattern (g = 0, asym = 1):
  dead      a_D = 0.55 lam 1         (Deck.full(0.55 lam, 0, 1) = 0.55 lam on every loadable node)
  full live a_Lf = 0.45 lam 1        (Deck.patch over the whole span, both sides, asym 1)
  lam = level / u_lin_max(1 @ H)     so that the LINEAR max utilisation of dead + full live equals `level`.
  q_L = 0.45 lam = design live intensity [N per loadable node].
Live cases at design magnitude (all on top of the dead load):
  diag13 families (diag13_common_L.load_set, alpha in {0, 1}; alpha = 0 rows of sides L and R are identical -> side L only):
     c15 / c40 / c100: total = cov * n_ld * q_L ; ax2: total = 2 axles * n_lines * q_L (= sw_axle2 with Q = q_L at alpha = 0)
  sw_both envelope: Deck.sweep_patch(q_L, 0.2, 20) + Deck.sweep_axles(q_L, 20) (the stored dev sweeps with P_ref -> q_L).
"""
import os, pickle, sys, time, types
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import diag10_common_L as C
import diag11_common_L as D11
import diag13_common_L as M
import openseespy.opensees as ops

Y2R = C.Y2R; OUT = f"{Y2R}/pilot_L/nl17"; FIG = f"{OUT}/fig"
RHO = 0.45
LEVELS = (0.6, 0.8, 1.0)
GROUPS = ("homog_arch", "het_arch")
TOL, MAXIT = 1e-10, 30
DT_MIN = 1.0 / 512
NEG_TOL = 1e-11      # eigenvalue counted negative below -NEG_TOL * max eigenvalue (zero-energy support mode sits at ~1e-16)


def arch_recs():
    D = pickle.load(open(f"{Y2R}/pilot_L/op16/ops.pkl", "rb"))
    return [r for r in D["recs"] if r["ts"] in GROUPS]


def lateral_fix(be):
    """Variant B (used for ALL nonlinear runs): the stored supports restrain u_y only at the x = x_min end, so a rigid rotation
    about the vertical axis is a zero-energy mode (tangent eigenvalue ~1e-16 relative). It is invisible to the linear vertical-load
    solves but pollutes the tangent-stability test (+-1e-10 eigenvalue) and Newton. One extra u_y restraint at the x = x_max
    bearing of the lower-y line removes it; it is statically determinate for vertical loads, so the linear H is unchanged
    (checked per structure in nl17_run_L, lin_check_B)."""
    s = types.SimpleNamespace(**vars(be)); bc = be.bc_mask_dof.clone(); p = be.pos.numpy()
    sup = np.flatnonzero(bc.numpy().any(1)); xL = sup[np.abs(p[sup, 0] - p[:, 0].max()) < 1e-6 * (p[:, 0].max() - p[:, 0].min())]
    k = xL[np.argmin(p[xL, 1])]; bc[k, 1] = 1.0; s.bc_mask_dof = bc; return s


def struct(r, variant="B"):
    b = C.load(r["file"]); be = C.edited(b, r["e"]); ld = C.loadable(b); assert len(ld) == r["n_ld"]
    return b, (lateral_fix(be) if variant == "B" else be), ld


def qflat(tN, qb):
    return np.concatenate([np.asarray(tN, float).reshape(-1), np.asarray(qb, float).reshape(-1)])


class OSModel:
    """Live OpenSees model of structure s (edited state). Loads are given as downward coefficients a on the loadable nodes."""

    def __init__(self, s, ld, nonlinear=True, system="UmfPack"):
        self.s, self.ld, self.nl, self.system = s, ld, nonlinear, system
        P = s.pos.numpy(); bi, mi = s.beam_index.numpy(), s.member_index.numpy(); self.nb, self.nt = bi.shape[1], mi.shape[1]
        vxz = C.L.default_vecxz(C.torch.tensor(P[bi[1]] - P[bi[0]])).numpy()
        ops.wipe(); ops.model("basic", "-ndm", 3, "-ndf", 6)
        for k, p in enumerate(P): ops.node(k + 1, *map(float, p))
        for k, f in enumerate(s.bc_mask_dof.numpy()):
            if f.any(): ops.fix(k + 1, *[int(x > 0.5) for x in f])
        for e in range(self.nb):
            ops.geomTransf("Corotational" if nonlinear else "Linear", e + 1, *map(float, vxz[e]))
            ops.element("elasticBeamColumn", e + 1, int(bi[0, e]) + 1, int(bi[1, e]) + 1, float(s.beam_A[e]), float(s.beam_E[e]),
                        float(s.beam_G[e]), float(s.beam_J[e]), float(s.beam_Iy[e]), float(s.beam_Iz[e]), e + 1)
        for t in range(self.nt):
            ops.uniaxialMaterial("Elastic", t + 1, float(s.member_E[t]))
            ops.element("corotTruss" if nonlinear else "truss", self.nb + t + 1, int(mi[0, t]) + 1, int(mi[1, t]) + 1, float(s.member_A[t]), t + 1)
        ops.system(system); ops.numberer("RCM"); ops.constraints("Plain")
        ops.test("NormDispIncr", TOL, MAXIT); ops.algorithm("Newton" if nonlinear else "Linear")
        ops.integrator("LoadControl", 0.1); ops.analysis("Static")
        self.tag = 0; self.n_iter = 0

    def add_pattern(self, a):
        self.tag += 1; t = self.tag
        ops.timeSeries("Linear", t); ops.pattern("Plain", t, t)
        for j, v in zip(self.ld, a):
            if v != 0: ops.load(int(j) + 1, 0.0, 0.0, float(-v), 0.0, 0.0, 0.0)
        return t

    def remove_pattern(self, t):
        ops.remove("loadPattern", t)

    def advance(self, t_target, n0):
        """Load control from the current pseudo time to t_target, n0 initial steps, step halving on failure.
        Returns (ok, reached fraction of the way)."""
        t_start = ops.getTime(); span = t_target - t_start
        if span == 0: return True, 1.0
        dt = span / n0; dmin = abs(span) * DT_MIN
        while True:
            t = ops.getTime(); rem = t_target - t
            if abs(rem) <= 1e-12 * max(1.0, abs(t_target)): return True, 1.0
            step = np.sign(span) * min(abs(dt), abs(rem))
            ops.integrator("LoadControl", float(step))
            if ops.analyze(1) == 0:
                if abs(dt) < abs(span / n0): dt *= 1.5
                continue
            dt /= 2
            if abs(dt) < dmin: return False, float((ops.getTime() - t_start) / span)

    def q(self):
        fl = np.array([ops.eleResponse(e + 1, "localForce") for e in range(self.nb)]).reshape(self.nb, 12)
        tN = np.array([ops.eleResponse(self.nb + t + 1, "axialForce") for t in range(self.nt)], dtype=float).reshape(-1)
        qb = C.L.basic_from_local_torch(C.torch.tensor(fl)).numpy()
        return qflat(tN, qb)

    def solve_dead(self, aD, n0=10):
        """Applies aD from zero and freezes it (loadConst, time 0). Returns ok, frac."""
        t = self.add_pattern(aD); ok, fr = self.advance(1.0, n0)
        if ok: ops.loadConst("-time", 0.0)
        return ok, fr

    def stab(self):
        """Stability of the current state (needs system FullGeneral): number of eigenvalues of the symmetric part of the
        tangent stiffness below -NEG_TOL * max eigenvalue, and the smallest eigenvalue / max."""
        assert self.system == "FullGeneral"
        ops.integrator("LoadControl", 0.0); ops.analyze(1)
        K = np.array(ops.printA("-ret")); nd = int(round(np.sqrt(len(K)))); K = K.reshape(nd, nd)
        ev = np.linalg.eigvalsh(0.5 * (K + K.T)); return int((ev < -NEG_TOL * ev.max()).sum()), float(ev[0] / ev.max())

    def increment(self, a, n0=4, back=True, stab=False):
        """From the frozen base state: apply a, read q, go back to the base state.
        Returns (q or None, ok_back, frac, (n_neg, emin) or None)."""
        t = self.add_pattern(a); ok, fr = self.advance(1.0, n0); qv = self.q() if ok else None
        st = self.stab() if (ok and stab) else None
        okb = False
        if ok and back:
            okb, _ = self.advance(0.0, n0)
        if not ok:   # step back to the base state from wherever it stopped
            okb, _ = self.advance(0.0, n0)
        self.remove_pattern(t); ops.setTime(0.0)
        return qv, okb, fr, st

    def tangent(self, delta):
        """Central-difference tangent operator at the frozen base state: rows = loadable nodes, unit DOWNWARD load."""
        n = len(self.ld); Ht = np.zeros((n, len(self.q()))); ok_all = True
        for k in range(n):
            e = np.zeros(n); e[k] = delta[k] if np.ndim(delta) else delta
            t = self.add_pattern(e)
            o1, _ = self.advance(1.0, 1); qp = self.q()
            o2, _ = self.advance(-1.0, 1); qm = self.q()
            o3, _ = self.advance(0.0, 1)
            self.remove_pattern(t); ops.setTime(0.0); ok_all &= (o1 and o2 and o3)
            Ht[k] = (qp - qm) / (2 * e[k])
        return Ht, ok_all


def live_cases(r, mir, ld, qL):
    """List of (family, tag, a) live cases at design magnitude (see module doc)."""
    dk = mir.dk; n = len(ld); out = []
    nlines = len(dk.lines)
    for cov in ("c15", "c40", "c100", "ax2"):
        F = (2 * nlines * qL) if cov == "ax2" else M.COV[cov] * n * qL
        rows, A = M.load_set(mir, F)
        for rw, a in zip(rows, A):
            if rw["comp"] != "alpha" or rw["cov"] != cov or rw["alpha"] not in (0.0, 1.0): continue
            if rw["alpha"] == 0.0 and rw["side"] == "R": continue
            out.append((f"{cov}_a{int(rw['alpha'])}", f"{rw['layout']}_{rw['side']}", a))
    sw = dk.sweep_patch(qL, 0.2, 20) + dk.sweep_axles(qL, 20)
    for fz, m in sw:
        assert np.abs(np.delete(fz, ld)).max(initial=0) == 0 and fz.max() <= 0
        out.append(("sw_both", m["kind"], -fz[ld]))
    return out


def gn(s, Q_pred, Q_true):
    f = D11.util_w(s); return D11.gn_batch(f(Q_pred), f(Q_true))[0]


def gn_env(s, Q_pred, Q_true):
    """Envelope (per-member max utilisation over the rows) governing error."""
    f = D11.util_w(s); return D11.gn_batch(f(Q_pred).max(0, keepdims=True), f(Q_true).max(0, keepdims=True))[0][0]


def umax(s, Q):
    return D11.util_w(s)(Q).max(1)


def critical_path(s, ld, a_unit_level, dt=0.01, tmax=3.0):
    """Nonlinear fundamental path under the uniform dead + full live pattern; pseudo time = LINEAR max utilisation level
    (a_unit_level = load per unit level). Returns dict(u_cr = midpoint of the first step with a negative tangent eigenvalue,
    or the reached level if Newton fails first (kind 'limit/fail'), or inf (kind 'none' up to tmax); mode dof composition)."""
    m = OSModel(s, ld, True, "FullGeneral"); m.add_pattern(a_unit_level); log = []; nn = s.pos.shape[0]
    while ops.getTime() < tmax - 1e-9:
        t0 = ops.getTime(); ok, _ = m.advance(t0 + dt, 1)
        if not ok:
            return dict(u_cr=float(ops.getTime()), kind="fail", log=log, comp=None)
        ops.integrator("LoadControl", 0.0); ops.analyze(1)
        K = np.array(ops.printA("-ret")); nd = int(round(np.sqrt(len(K)))); K = K.reshape(nd, nd)
        ev, V = np.linalg.eigh(0.5 * (K + K.T)); t = ops.getTime(); log.append((t, float(ev[0] / ev.max()), float(ev[1] / ev.max())))
        if ev[0] < -NEG_TOL * ev.max():
            v = V[:, 0]; comp = np.zeros(6)
            for k in range(nn):
                for d, e_ in enumerate(ops.nodeDOFs(k + 1)):
                    if e_ >= 0: comp[d] += v[e_] ** 2
            return dict(u_cr=float(t - 0.5 * dt), kind="bifurcation", log=log, comp=comp / comp.sum())
    return dict(u_cr=np.inf, kind="none", log=log, comp=None)
