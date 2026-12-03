"""arch19 (pilot of the revised arch generator 'arch2'): sections, vectorised linear FE, linearised buckling. New file.

Sections (thin-walled, centre-line-free exact plate formulas; local axes of OpenSees elasticBeamColumn with the generators'
vecxz rule: for longitudinal / transverse members local z is the in-plane / vertical normal, so
  Iy = bending about local y  = in-plane (vertical) bending -> uses the section DEPTH h,
  Iz = bending about local z  = lateral (out-of-plane, horizontal) bending -> uses the section WIDTH b):
  box(h, b, tf, tw):  two flanges b x tf (horizontal plates), two webs (h - 2 tf) x tw; J by Bredt (thin-walled, mid-line)
  I(h, b, tf, tw):    two flanges b x tf, one web (h - 2 tf) x tw; J = sum b t^3 / 3
  rod(A):             solid round bar / cable (truss only)
  chs(D, t):          circular hollow section (truss only)
Elastic section moduli Wy = Iy / (h/2), Wz = Iz / (b/2).

Utilisation (two definitions, both on member END forces as the existing labels):
  u_code = |N|/(fy A) + max_end( |My|/(fy Sy) + |Mz|/(fy Sz) ),  S = I / (0.5 sqrt(12 I / A))   [exactly real_force_L.util]
  u_true = |N|/(fy A) + amp * max_end( |My|/(fy Wy) + |Mz|/(fy Wz) ),  amp = 1 / (1 - 1/alpha_cr) (second-order amplification
           of the bending part, EN 1993-1-1 5.2.2(5)-style; amp = 1 for u_true_lin)
  trusses: |N| / (fy A) in both.
Linearised buckling: K_e phi = -lambda K_g(p) phi with the stab18 element matrices (stab18_common_L.k_beam / kg_beam,
re-implemented vectorised here and checked equal to them in arch19_selftest), K_g from the LINEAR axial forces, beams
split into n_sub elements (stab18_common_L.Mesh), sparse shift-free Lanczos on Ke^-1 (-Kg) (Ke is positive definite: the
arch2 bearings leave no mechanism).
"""
from __future__ import annotations
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

FY = 355e6
RHO_STEEL = 78.5e3          # N/m^3


# ------------------------------------------------------------------------------------------------ sections
def box(h, b, tf, tw):
    hi, bi = h - 2 * tf, b - 2 * tw
    A = b * h - bi * hi
    Iy = (b * h ** 3 - bi * hi ** 3) / 12.0
    Iz = (h * b ** 3 - hi * bi ** 3) / 12.0
    am = (b - tw) * (h - tf)
    J = 4 * am ** 2 / (2 * (b - tw) / tf + 2 * (h - tf) / tw)
    return dict(A=A, Iy=Iy, Iz=Iz, J=J, Wy=Iy / (h / 2), Wz=Iz / (b / 2), h=h, b=b, tf=tf, tw=tw, kind=1)


def ish(h, b, tf, tw):
    hw = h - 2 * tf
    A = 2 * b * tf + hw * tw
    Iy = (b * h ** 3 - (b - tw) * hw ** 3) / 12.0
    Iz = 2 * tf * b ** 3 / 12.0 + hw * tw ** 3 / 12.0
    J = (2 * b * tf ** 3 + (h - tf) * tw ** 3) / 3.0
    return dict(A=A, Iy=Iy, Iz=Iz, J=J, Wy=Iy / (h / 2), Wz=Iz / (b / 2), h=h, b=b, tf=tf, tw=tw, kind=2)


def chs_area(D, t):
    return np.pi * (D - t) * t


# ------------------------------------------------------------------------------------------------ element matrices
def frame(pi, pj):
    """gen_vierendeel._frame / models_L.default_vecxz rule: vecxz = global Z, or global Y if |local x . Z| > 0.99."""
    d = np.asarray(pj, float) - np.asarray(pi, float); L = np.linalg.norm(d); lx = d / L; v = np.array([0.0, 0.0, 1.0])
    if abs(lx @ v) > 0.99: v = np.array([0.0, 1.0, 0.0])
    ly = np.cross(v, lx); ly /= np.linalg.norm(ly); lz = np.cross(lx, ly)
    return np.array([lx, ly, lz]), L, v


def _bend(k, L, EI, v1, r1, v2, r2, s):
    a, b, c, d = 12 * EI / L ** 3, 6 * EI / L ** 2, 4 * EI / L, 2 * EI / L
    for (i, j, x) in ((v1, v1, a), (v2, v2, a), (v1, v2, -a), (r1, r1, c), (r2, r2, c), (r1, r2, d),
                      (v1, r1, s * b), (v1, r2, s * b), (v2, r1, -s * b), (v2, r2, -s * b)):
        k[:, i, j] = x; k[:, j, i] = x


def k_local(L, A, E, G, J, Iy, Iz):
    """(n, 12, 12) local elastic stiffness, identical to stab18_common_L.k_beam (OpenSees elasticBeamColumn)."""
    n = len(L); k = np.zeros((n, 12, 12)); ea, gj = E * A / L, G * J / L
    k[:, 0, 0] = k[:, 6, 6] = ea; k[:, 0, 6] = k[:, 6, 0] = -ea; k[:, 3, 3] = k[:, 9, 9] = gj; k[:, 3, 9] = k[:, 9, 3] = -gj
    _bend(k, L, E * Iz, 1, 5, 7, 11, 1.0); _bend(k, L, E * Iy, 2, 4, 8, 10, -1.0)
    return k


def kg_local(L, N, A, Ip):
    """(n, 12, 12) consistent geometric stiffness (tension +), identical to stab18_common_L.kg_beam."""
    n = len(L); k = np.zeros((n, 12, 12))
    for (v1, r1, v2, r2, s) in ((1, 5, 7, 11, 1.0), (2, 4, 8, 10, -1.0)):
        a, b, c, d = 6 / (5 * L), 0.1 * np.ones(n), 2 * L / 15, -L / 30
        for (i, j, x) in ((v1, v1, a), (v2, v2, a), (v1, v2, -a), (r1, r1, c), (r2, r2, c), (r1, r2, d),
                          (v1, r1, s * b), (v1, r2, s * b), (v2, r1, -s * b), (v2, r2, -s * b)):
            k[:, i, j] = x; k[:, j, i] = x
    t = Ip / (A * L); k[:, 3, 3] = k[:, 9, 9] = t; k[:, 3, 9] = k[:, 9, 3] = -t
    return N[:, None, None] * k


class FE:
    """Vectorised linear frame/truss model of a node set with beams (i, j, A, E, G, J, Iy, Iz) and trusses (i, j, A, E).
    bc (N, 6) bool restraint mask. Optional sub-division of beams into n_sub elements (as stab18 Mesh; sub-nodes free)."""

    def __init__(self, P, beams, trusses, bc, n_sub=1):
        P = np.asarray(P, float); self.n0 = len(P); nodes = list(P); el = []; self.parent = []; self.sub_of = []
        for e, (i, j, *sec) in enumerate(beams):
            ch = [i]
            for k in range(1, n_sub):
                t = k / n_sub; nodes.append((1 - t) * P[i] + t * P[j]); ch.append(len(nodes) - 1); self.sub_of.append((e, i, j, t))
            ch.append(j)
            for a_, b_ in zip(ch[:-1], ch[1:]):
                el.append((a_, b_, *sec)); self.parent.append(e)
        self.P = np.array(nodes); self.N = len(self.P); self.nd = 6 * self.N; self.parent = np.array(self.parent, int)
        self.nb0 = len(beams); self.n_sub = n_sub
        E_ = np.array(el, dtype=float).reshape(-1, 8)
        self.bi, self.bj = E_[:, 0].astype(int), E_[:, 1].astype(int)
        self.A, self.E, self.G, self.J, self.Iy, self.Iz = (E_[:, k] for k in range(2, 8))
        fr = [frame(self.P[a], self.P[b]) for a, b in zip(self.bi, self.bj)]
        self.R = np.array([f[0] for f in fr]).reshape(-1, 3, 3); self.L = np.array([f[1] for f in fr])
        self.T = np.zeros((len(self.L), 12, 12))
        for q in range(4): self.T[:, 3 * q:3 * q + 3, 3 * q:3 * q + 3] = self.R
        self.dof = np.concatenate([6 * self.bi[:, None] + np.arange(6), 6 * self.bj[:, None] + np.arange(6)], 1)
        tr = np.array(trusses, dtype=float).reshape(-1, 4)
        self.ti, self.tj, self.tA, self.tE = tr[:, 0].astype(int), tr[:, 1].astype(int), tr[:, 2], tr[:, 3]
        d = self.P[self.tj] - self.P[self.ti]; self.tL = np.linalg.norm(d, axis=1); self.te = d / self.tL[:, None]
        self.tdof = np.concatenate([6 * self.ti[:, None] + np.arange(3), 6 * self.tj[:, None] + np.arange(3)], 1)
        bcm = np.zeros((self.N, 6), bool); bcm[:self.n0] = np.asarray(bc) > 0.5
        hasb = np.zeros(self.N, bool); hasb[self.bi] = True; hasb[self.bj] = True; bcm[~hasb, 3:] = True
        self.bc = bcm; self.free = np.flatnonzero(~bcm.reshape(-1))
        self.kl = k_local(self.L, self.A, self.E, self.G, self.J, self.Iy, self.Iz)
        self.KT = self.kl @ self.T                                  # local end forces = KT @ u_global(element dofs)
        self._lu = None

    def _asm(self, kb, kt):
        rows = [np.repeat(self.dof, 12, 1).ravel(), np.repeat(self.tdof, 6, 1).ravel()]
        cols = [np.tile(self.dof, 12).ravel(), np.tile(self.tdof, 6).ravel()]
        vals = [kb.ravel(), kt.ravel()]
        return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(self.nd, self.nd))

    def Ke(self):
        kb = np.transpose(self.T, (0, 2, 1)) @ self.KT
        ee = self.te[:, :, None] * self.te[:, None, :] * (self.tE * self.tA / self.tL)[:, None, None]
        kt = np.block([[ee, -ee], [-ee, ee]])
        return self._asm(kb, kt)

    def Kg(self, Nb, Nt):
        kg = kg_local(self.L, Nb, self.A, self.Iy + self.Iz)
        kb = np.transpose(self.T, (0, 2, 1)) @ kg @ self.T
        I3 = np.eye(3)[None] - self.te[:, :, None] * self.te[:, None, :]
        ee = I3 * (Nt / self.tL)[:, None, None]
        kt = np.block([[ee, -ee], [-ee, ee]])
        return self._asm(kb, kt)

    def factor(self):
        if self._lu is None:
            K = self.Ke(); self._K = K; self._Kff = K[self.free][:, self.free].tocsc(); self._lu = spla.splu(self._Kff)
        return self._lu

    def solve(self, F):
        """F (K, nd) -> U (K, nd)."""
        lu = self.factor(); F = np.atleast_2d(F); U = np.zeros((len(F), self.nd))
        U[:, self.free] = lu.solve(np.ascontiguousarray(F[:, self.free].T)).T
        return U

    def forces(self, U):
        """Element local end forces (K, nel, 12) and truss axial (K, nt), tension +."""
        fl = np.einsum("eij,kej->kei", self.KT, U[:, self.dof])
        du = U[:, self.tdof[:, 3:]] - U[:, self.tdof[:, :3]]
        Nt = (self.tE * self.tA / self.tL)[None] * np.einsum("ket,et->ke", du, self.te)
        return fl, Nt

    def basic_orig(self, fl):
        """Basic forces [N, T, My_i, My_j, Mz_i, Mz_j] of the ORIGINAL beams from the sub-element chain ends (K, nb0, 6)."""
        first = np.searchsorted(self.parent, np.arange(self.nb0), side="left")
        last = np.searchsorted(self.parent, np.arange(self.nb0), side="right") - 1
        fi, fj = fl[:, first], fl[:, last]
        return np.stack([fj[..., 6], fj[..., 9], fi[..., 4], fj[..., 10], fi[..., 5], fj[..., 11]], -1)

    def buckle(self, Nb, Nt, k=4, vecs=False, tol=1e-8):
        """Smallest positive lambdas of K_e phi = -lambda K_g phi (ascending) and modes (nd, k)."""
        lu = self.factor(); G = -self.Kg(Nb, Nt)[self.free][:, self.free]
        G = (0.5 * (G + G.T)).tocsr(); n = G.shape[0]
        op = spla.LinearOperator((n, n), matvec=lambda x: lu.solve(G @ x), dtype=float)
        # eigenvalues mu = 1/lambda of Ke^-1 (-Kg): Ke-symmetric -> use eigsh with M = Ke (generalised, mode 1 via Minv)
        Minv = spla.LinearOperator((n, n), matvec=lambda x: lu.solve(x), dtype=float)
        try:
            mu, W = spla.eigsh(G, k=k, M=self._Kff, Minv=Minv, which="LA", tol=tol, maxiter=20000)
        except spla.ArpackNoConvergence as ex:
            mu, W = ex.eigenvalues, ex.eigenvectors
        o = np.argsort(-mu); mu, W = mu[o], W[:, o]
        lam = np.where(mu > 0, 1 / np.where(mu > 0, mu, 1), np.inf)
        if not vecs: return lam, None
        Phi = np.zeros((self.nd, len(mu))); Phi[self.free] = W
        return lam, Phi

    def classify(self, phi):
        """stab18_common_L.classify (same definition: u_y share > 0.5 -> OOP; sub-node deviation share > 0.5 -> local)."""
        U = phi.reshape(-1, 6)[:, :3]; tot = (U ** 2).sum(); loc = 0.0
        for (e, i, j, t), kk in zip(self.sub_of, range(self.n0, self.N)):
            loc += ((U[kk] - ((1 - t) * U[i] + t * U[j])) ** 2).sum()
        s_loc = loc / tot; s_y = (U[:, 1] ** 2).sum() / tot
        x = self.P[:, 0]; xm = x.min() + x.max() - x
        key = {tuple(np.round(p, 4)): kk for kk, p in enumerate(self.P)}
        part = np.array([key.get((round(xm[kk], 4), round(self.P[kk, 1], 4), round(self.P[kk, 2], 4)), -1) for kk in range(self.N)])
        ok = part >= 0; comp = 1 if s_y > 0.5 else 2
        v = U[:, comp]; sym = float((v[ok] * v[part[ok]]).sum() / max((v[ok] ** 2).sum(), 1e-300))
        if s_loc > 0.5: ty = "local"
        else: ty = ("OOP" if s_y > 0.5 else "IP") + ("-sym" if sym > 0 else "-anti")
        return dict(type=ty, s_y=float(s_y), s_loc=float(s_loc), sym=sym)

    def axial_elements(self, U):
        fl, Nt = self.forces(U)
        return fl[..., 6], Nt


# ------------------------------------------------------------------------------------------------ utilisation
def util_code(qb, tN, A, Iy, Iz, tA):
    """Exactly real_force_L.util, numpy, batched: qb (K, nb, 6), tN (K, nt) -> (K, nb + nt) [beams, trusses]."""
    Sy, Sz = Iy / (0.5 * np.sqrt(12 * Iy / A)), Iz / (0.5 * np.sqrt(12 * Iz / A)); q = np.abs(qb)
    ub = q[..., 0] / (FY * A) + np.maximum(q[..., 2] / (FY * Sy) + q[..., 4] / (FY * Sz), q[..., 3] / (FY * Sy) + q[..., 5] / (FY * Sz))
    return np.concatenate([ub, np.abs(tN) / (FY * tA)], -1)


def util_true(qb, tN, A, Wy, Wz, tA, amp=1.0):
    q = np.abs(qb); amp = np.asarray(amp, float).reshape(-1, *([1] * (q.ndim - 2))) if np.ndim(amp) else amp
    ub = q[..., 0] / (FY * A) + amp * np.maximum(q[..., 2] / (FY * Wy) + q[..., 4] / (FY * Wz), q[..., 3] / (FY * Wy) + q[..., 5] / (FY * Wz))
    return np.concatenate([ub, np.abs(tN) / (FY * tA)], -1)
