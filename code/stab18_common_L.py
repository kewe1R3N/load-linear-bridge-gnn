"""stab18 (DEVELOPMENT SET, EXPLORATORY; FE only, CPU): linearised (eigenvalue) buckling of the synthetic bridge structures.
New file; nothing existing is modified.

Two independent ways to get the geometric stiffness of the linear pre-buckling state p (loads on the loadable deck nodes):
  M1 (own numpy assembly): elastic 3D frame / truss stiffness K_e; consistent geometric stiffness from the LINEAR axial
     forces only: beams = classical cubic-Hermite Kg (6/5, 1/10, 2/15, -1/30) in both bending planes + Wagner torsion term
     N Ip/(A L); trusses = string term N/L (I - e e^T). No moment terms (so no moment-induced lateral-torsional coupling).
  M2 (OpenSees): same mesh with Corotational transformation + corotTruss; K_g = (K_t(+eps p) - K_t(-eps p)) / (2 eps) by
     central differences of the corotational tangent (contains axial AND moment terms of the corotational formulation plus the
     first-order initial-displacement terms; it is the derivative of the nl17 tangent along the fundamental path).
Both on a mesh where every BEAM member is subdivided into n_sub elements (loads only at original nodes, so linear member
forces are unchanged); with n_sub = 1 the corotational model is the nl17 model, which cannot represent buckling of a member
between its end nodes (the elasticBeamColumn basic stiffness has no internal P-delta).
Eigenproblem: K_e phi = -lambda K_g(p) phi, lambda_cr = smallest positive lambda (via mu = 1/lambda, largest positive mu of
L^-1 (-K_g) L^-T, K_e = L L^T).
Supports: 'B' = nl17_common_L.lateral_fix (one extra u_y at the x_max bearing of the lower-y line); 'S' = stored supports,
whose zero-energy rigid rotation about the vertical axis is removed by a penalty on the null space of K_e (exact if
K_g z = 0 for that null vector z, which is checked and reported).
"""
import os, sys, types, pickle
import numpy as np
import scipy.sparse as sp
import scipy.linalg as sla
import scipy.sparse.linalg as spla
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import diag10_common_L as C
import diag11_common_L as D11
import openseespy.opensees as ops

Y2R = C.Y2R; OUT = f"{Y2R}/pilot_L/stab18"; FIG = f"{OUT}/fig"


# ---------------------------------------------------------------------------------------------------- structures
def lateral_fix(be):
    s = types.SimpleNamespace(**vars(be)); bc = be.bc_mask_dof.clone(); p = be.pos.numpy()
    sup = np.flatnonzero(bc.numpy().any(1)); xL = sup[np.abs(p[sup, 0] - p[:, 0].max()) < 1e-6 * (p[:, 0].max() - p[:, 0].min())]
    k = xL[np.argmin(p[xL, 1])]; bc[k, 1] = 1.0; s.bc_mask_dof = bc; return s


def dev_structs(name, n_max=None):
    """Development test set (truss_test_audit, pilot_L/multiload/test_<name>.pkl), edit state as nl17/op16/diag13."""
    D = pickle.load(open(f"{Y2R}/pilot_L/multiload/test_{name}.pkl", "rb"))
    return D["graphs"][:n_max]


def struct_of(G):
    b = C.load(G["file"]); be = C.edited(b, G["e"]); ld = C.loadable(b); return b, be, ld


# ---------------------------------------------------------------------------------------------------- mesh
class Mesh:
    """Nodes / elements of structure s with every beam split into n_sub elements.
    bc: (N_orig, 6) restraint mask of the original nodes (sub nodes free)."""

    def __init__(self, s, n_sub=4, bc=None, extra_beams=(), extra_trusses=()):
        P = s.pos.numpy().astype(np.float64); self.n0 = len(P); bi = s.beam_index.numpy(); mi = s.member_index.numpy()
        A, E, G, J, Iy, Iz = (getattr(s, k).numpy().astype(np.float64) for k in ("beam_A", "beam_E", "beam_G", "beam_J", "beam_Iy", "beam_Iz"))
        nodes = list(P); self.sub_of = []          # for sub nodes: (orig beam, end i, end j, t)
        beams = []; self.beam_parent = []
        allb = [(int(bi[0, e]), int(bi[1, e]), A[e], E[e], G[e], J[e], Iy[e], Iz[e]) for e in range(bi.shape[1])] + list(extra_beams)
        for e, (i, j, a, ee, g, jj, iy, iz) in enumerate(allb):
            chain = [i]
            for k in range(1, n_sub):
                t = k / n_sub; nodes.append((1 - t) * P[i] + t * P[j]); chain.append(len(nodes) - 1); self.sub_of.append((e, i, j, t))
            chain.append(j)
            for a_, b_ in zip(chain[:-1], chain[1:]):
                beams.append((a_, b_, a, ee, g, jj, iy, iz)); self.beam_parent.append(e)
        self.P = np.array(nodes); self.N = len(self.P); self.beams = beams; self.nb_orig = bi.shape[1]
        mE = s.member_E.numpy().astype(np.float64); mA = s.member_A.numpy().astype(np.float64)
        self.trusses = [(int(mi[0, t]), int(mi[1, t]), mA[t], mE[t]) for t in range(mi.shape[1])] + list(extra_trusses)
        bcm = np.zeros((self.N, 6)); bcm[:self.n0] = (s.bc_mask_dof.numpy() if bc is None else bc) > 0.5
        has_beam = np.zeros(self.N, bool)
        for b_ in beams: has_beam[b_[0]] = has_beam[b_[1]] = True
        bcm[~has_beam, 3:] = 1                      # truss-only nodes: rotations not present
        self.bc = bcm.astype(bool); self.free = np.flatnonzero(~self.bc.reshape(-1)); self.nd = 6 * self.N
        self.T = [self._frame(self.P[b_[0]], self.P[b_[1]]) for b_ in beams]

    @staticmethod
    def _frame(pi, pj):
        d = pj - pi; L = np.linalg.norm(d); lx = d / L; v = np.array([0.0, 0.0, 1.0])
        if abs(lx @ v) > 0.99: v = np.array([0.0, 1.0, 0.0])
        ly = np.cross(v, lx); ly /= np.linalg.norm(ly); lz = np.cross(lx, ly); return np.array([lx, ly, lz]), L, v


def k_beam(L, A, E, G, J, Iy, Iz):
    k = np.zeros((12, 12)); ea, gj = E * A / L, G * J / L
    k[0, 0] = k[6, 6] = ea; k[0, 6] = k[6, 0] = -ea; k[3, 3] = k[9, 9] = gj; k[3, 9] = k[9, 3] = -gj
    for (v1, r1, v2, r2, I, s) in ((1, 5, 7, 11, Iz, 1.0), (2, 4, 8, 10, Iy, -1.0)):
        a, b, c, d = 12 * E * I / L ** 3, 6 * E * I / L ** 2, 4 * E * I / L, 2 * E * I / L
        m = {(v1, v1): a, (v2, v2): a, (v1, v2): -a, (r1, r1): c, (r2, r2): c, (r1, r2): d,
             (v1, r1): s * b, (v1, r2): s * b, (v2, r1): -s * b, (v2, r2): -s * b}
        for (i, j), x in m.items(): k[i, j] = k[j, i] = x
    return k


def kg_beam(L, N, A, Ip):
    """Consistent geometric stiffness, axial force N (tension +), local dofs."""
    k = np.zeros((12, 12))
    for (v1, r1, v2, r2, s) in ((1, 5, 7, 11, 1.0), (2, 4, 8, 10, -1.0)):
        a, b, c, d = 6 / (5 * L), 1 / 10, 2 * L / 15, -L / 30
        m = {(v1, v1): a, (v2, v2): a, (v1, v2): -a, (r1, r1): c, (r2, r2): c, (r1, r2): d,
             (v1, r1): s * b, (v1, r2): s * b, (v2, r1): -s * b, (v2, r2): -s * b}
        for (i, j), x in m.items(): k[i, j] = k[j, i] = x
    t = Ip / (A * L); k[3, 3] = k[9, 9] = t; k[3, 9] = k[9, 3] = -t
    return N * k


def _Tb(R):
    T = np.zeros((12, 12))
    for q in range(4): T[3 * q:3 * q + 3, 3 * q:3 * q + 3] = R
    return T


def assemble(m, Nb=None, Nt=None, kind="consistent"):
    """Ke (Nb None) or Kg for element axial forces Nb (beams of the mesh), Nt (trusses). Full sparse (nd x nd).
    kind 'string': beams get only the string term N/L (I - e e^T) on the translations and trusses no Kg (this is what an
    OpenSees PDelta beam + linear truss model gives; used only as an implementation check)."""
    rows, cols, vals = [], [], []
    for e, b_ in enumerate(m.beams):
        i, j, A, E, G, J, Iy, Iz = b_; R, L, _ = m.T[e]
        if Nb is not None and kind == "string":
            kl = np.zeros((12, 12)); st = Nb[e] / L * np.diag([0.0, 1.0, 1.0])
            kl[:3, :3] = kl[6:9, 6:9] = st; kl[:3, 6:9] = kl[6:9, :3] = -st
        else:
            kl = k_beam(L, A, E, G, J, Iy, Iz) if Nb is None else kg_beam(L, Nb[e], A, Iy + Iz)
        T = _Tb(R); kg = T.T @ kl @ T; dof = np.r_[6 * i:6 * i + 6, 6 * j:6 * j + 6]
        rows.append(np.repeat(dof, 12)); cols.append(np.tile(dof, 12)); vals.append(kg.reshape(-1))
    for t, (i, j, A, E) in enumerate(m.trusses):
        if Nb is not None and kind == "string": continue
        d = m.P[j] - m.P[i]; L = np.linalg.norm(d); e_ = d / L
        k3 = (E * A / L) * np.outer(e_, e_) if Nb is None else (Nt[t] / L) * (np.eye(3) - np.outer(e_, e_))
        kk = np.block([[k3, -k3], [-k3, k3]]); dof = np.r_[6 * i:6 * i + 3, 6 * j:6 * j + 3]
        rows.append(np.repeat(dof, 6)); cols.append(np.tile(dof, 6)); vals.append(kk.reshape(-1))
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(m.nd, m.nd))


def load_vecs(m, ld, A):
    """(K, n_ld) downward coefficients -> (K, nd) global load vectors."""
    A = np.atleast_2d(A); F = np.zeros((len(A), m.nd)); F[:, 6 * np.asarray(ld) + 2] = -A; return F


def linear(m, Ke, F):
    """Displacements (K, nd) and axial forces (beams (K, nb), trusses (K, nt), tension +) for loads F (K, nd)."""
    fr = m.free; lu = spla.splu(Ke[fr][:, fr].tocsc()); U = np.zeros_like(F); U[:, fr] = lu.solve(np.ascontiguousarray(F[:, fr].T)).T
    Nb = np.zeros((len(F), len(m.beams))); Nt = np.zeros((len(F), len(m.trusses)))
    for e, b_ in enumerate(m.beams):
        i, j, A, E = b_[:4]; R, L, _ = m.T[e]; Nb[:, e] = E * A / L * ((U[:, 6 * j:6 * j + 3] - U[:, 6 * i:6 * i + 3]) @ R[0])
    for t, (i, j, A, E) in enumerate(m.trusses):
        d = m.P[j] - m.P[i]; L = np.linalg.norm(d); Nt[:, t] = E * A / L * ((U[:, 6 * j:6 * j + 3] - U[:, 6 * i:6 * i + 3]) @ (d / L))
    return U, Nb, Nt


def beam_end_forces(m, Ke_unused, U):
    """Local end forces (K, nb, 12) of the mesh beams for displacements U (K, nd)."""
    out = np.zeros((len(U), len(m.beams), 12))
    for e, b_ in enumerate(m.beams):
        i, j, A, E, G, J, Iy, Iz = b_; R, L, _ = m.T[e]; T = _Tb(R); kl = k_beam(L, A, E, G, J, Iy, Iz)
        dof = np.r_[6 * i:6 * i + 6, 6 * j:6 * j + 6]; out[:, e] = (U[:, dof] @ T.T) @ kl.T
    return out


# ---------------------------------------------------------------------------------------------------- OpenSees (M2)
class OSMesh:
    def __init__(self, m, corot=True, system="FullGeneral"):
        """corot True: Corotational + corotTruss; False: Linear + truss; 'pdelta': PDelta beams + linear truss."""
        self.m = m; ops.wipe(); ops.model("basic", "-ndm", 3, "-ndf", 6)
        for k, p in enumerate(m.P): ops.node(k + 1, *map(float, p))
        for k in range(m.N):
            if m.bc[k].any(): ops.fix(k + 1, *[int(x) for x in m.bc[k]])
        for e, b_ in enumerate(m.beams):
            i, j, A, E, G, J, Iy, Iz = b_; v = m.T[e][2]
            ops.geomTransf({True: "Corotational", False: "Linear", "pdelta": "PDelta"}[corot], e + 1, *map(float, v))
            ops.element("elasticBeamColumn", e + 1, i + 1, j + 1, float(A), float(E), float(G), float(J), float(Iy), float(Iz), e + 1)
        nb = len(m.beams)
        for t, (i, j, A, E) in enumerate(m.trusses):
            ops.uniaxialMaterial("Elastic", t + 1, float(E))
            ops.element("corotTruss" if corot is True else "truss", nb + t + 1, i + 1, j + 1, float(A), t + 1)
        ops.system(system); ops.numberer("Plain"); ops.constraints("Plain")
        ops.test("NormDispIncr", 1e-14, 50); ops.algorithm("Newton"); ops.integrator("LoadControl", 1.0); ops.analysis("Static")
        self.eq = np.full(m.nd, -1, int); ops.integrator("LoadControl", 0.0); ops.analyze(1); ops.reset(); ops.setTime(0.0)
        for k in range(m.N):
            for d, q in enumerate(ops.nodeDOFs(k + 1)): self.eq[6 * k + d] = q
        self.neq = int(self.eq.max()) + 1; self.tag = 0

    def tangent(self):
        ops.integrator("LoadControl", 0.0); ops.analyze(1)
        K = np.array(ops.printA("-ret")).reshape(self.neq, self.neq); Kf = np.zeros((self.m.nd, self.m.nd))
        idx = np.flatnonzero(self.eq >= 0); Kf[np.ix_(idx, idx)] = K[np.ix_(self.eq[idx], self.eq[idx])]
        return Kf

    def K_at(self, F, uscale=None):
        """Tangent at the equilibrium state under global load F (nd,) (one load step from zero, Newton, displacement-increment
        tolerance 1e-9 x uscale), then reset."""
        if uscale is not None: ops.test("NormDispIncr", 1e-9 * uscale, 50)
        self.tag += 1; t = self.tag; ops.timeSeries("Linear", t); ops.pattern("Plain", t, t)
        for k in range(self.m.N):
            f = F[6 * k:6 * k + 6]
            if np.any(f != 0): ops.load(k + 1, *map(float, f))
        ops.integrator("LoadControl", 1.0); ok = ops.analyze(1) == 0
        K = self.tangent(); ops.remove("loadPattern", t); ops.reset(); ops.setTime(0.0)
        return K, ok

    def Kg_diff(self, F, eps, Ke=None):
        """Central-difference K_g per unit load factor of F: (K(+eps F) - K(-eps F)) / (2 eps). Ke (sparse, full) gives the
        displacement scale for the convergence tolerance."""
        us = None
        if Ke is not None:
            fr = self.m.free; u = spla.spsolve(Ke[fr][:, fr].tocsc(), eps * F[fr]); us = float(np.linalg.norm(u))
        Kp, o1 = self.K_at(eps * F, us); Km, o2 = self.K_at(-eps * F, us); return (Kp - Km) / (2 * eps), (o1 and o2)


# ---------------------------------------------------------------------------------------------------- eigen
class Buckle:
    """Holds the Cholesky factor of K_e on the free dofs (with optional null-space penalty)."""

    def __init__(self, m, Ke, null_tol=1e-9):
        self.m = m; fr = m.free; K = Ke[fr][:, fr].toarray() if sp.issparse(Ke) else Ke[np.ix_(fr, fr)]
        K = 0.5 * (K + K.T); self.null = np.zeros((len(fr), 0))
        try:
            self.L = np.linalg.cholesky(K); self.ke_min = None
        except np.linalg.LinAlgError:
            self.L = None
        # null space check by a dense eigen decomposition of the scaled matrix (cheap for these sizes)
        dsc = 1 / np.sqrt(np.abs(np.diag(K))); Ks = K * dsc[:, None] * dsc[None]
        ev, V = np.linalg.eigh(Ks); self.ke_ev = ev[:4] / ev[-1]
        nz = ev < null_tol * ev[-1]
        if nz.any():
            Z = V[:, nz] * dsc[:, None]; Z /= np.linalg.norm(Z, axis=0); self.null = Z
            K = K + np.abs(np.diag(K)).max() * (Z @ Z.T)
            self.L = np.linalg.cholesky(K)

    def null_leak(self, Kg):
        """||Kg z|| / ||Kg|| for the null vectors (should be ~0 for the penalty to be exact)."""
        if self.null.shape[1] == 0: return 0.0
        fr = self.m.free; G = Kg[fr][:, fr].toarray() if sp.issparse(Kg) else Kg[np.ix_(fr, fr)]
        return float(np.linalg.norm(G @ self.null) / np.linalg.norm(G, 2))

    def solve(self, Kg, k=4, vecs=True):
        """Smallest positive lambdas (ascending) and modes (full nd) of K_e phi = -lambda K_g phi."""
        fr = self.m.free; G = Kg[fr][:, fr].toarray() if sp.issparse(Kg) else Kg[np.ix_(fr, fr)]; G = -0.5 * (G + G.T)
        X = sla.solve_triangular(self.L, G, lower=True); Cm = sla.solve_triangular(self.L, X.T, lower=True); Cm = 0.5 * (Cm + Cm.T)
        n = len(Cm); mu, W = sla.eigh(Cm, subset_by_index=[n - k, n - 1])
        mu, W = mu[::-1], W[:, ::-1]; pos = mu > 0
        lam = np.where(pos, 1 / np.where(pos, mu, 1), np.inf)
        if not vecs: return lam, None
        Phi = sla.solve_triangular(self.L.T, W, lower=False); full = np.zeros((self.m.nd, k)); full[fr] = Phi
        return lam, full


# ---------------------------------------------------------------------------------------------------- modes
def classify(m, phi, span_axis=0):
    """Mode type: shares of out-of-plane (u_y) translation, local (sub-node deviation from the chord), and the symmetry of the
    dominant component about mid-span. Returns dict(type, s_y, s_loc, sym)."""
    U = phi.reshape(-1, 6)[:, :3]; tot = (U ** 2).sum()
    loc = 0.0
    for (e, i, j, t), k in zip(m.sub_of, range(m.n0, m.N)):
        loc += ((U[k] - ((1 - t) * U[i] + t * U[j])) ** 2).sum()
    s_loc = loc / tot; s_y = (U[:, 1] ** 2).sum() / tot
    x = m.P[:, 0]; xm = x.min() + x.max() - x
    # mirror partner by coordinate match
    key = {tuple(np.round(p, 4)): k for k, p in enumerate(m.P)}
    part = np.array([key.get((round(xm[k], 4), round(m.P[k, 1], 4), round(m.P[k, 2], 4)), -1) for k in range(m.N)])
    ok = part >= 0; comp = 1 if s_y > 0.5 else 2
    v = U[:, comp]; sym = float((v[ok] * v[part[ok]]).sum() / max((v[ok] ** 2).sum(), 1e-300))
    if s_loc > 0.5: ty = "local"
    else: ty = ("OOP" if s_y > 0.5 else "IP") + ("-sym" if sym > 0 else "-anti")
    return dict(type=ty, s_y=float(s_y), s_loc=float(s_loc), sym=sym)


def umax(s, Q):
    return D11.util_w(s)(Q).max(1)
