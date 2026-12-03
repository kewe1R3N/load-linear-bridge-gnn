"""Force-method pieces for the force-method decoder pilot (idea E, idea-stage/IDEA_REPORT_ARCH.md).

Basic-force vector q (per graph): [truss N (Mt); beam basic forces (Mb x 6, stored order N, T, My_i, My_j, Mz_i, Mz_j)].
- equilibrium matrix B (n_free x n_q): B q = internal nodal forces on the free DOFs; at the FE solution B q* = p.
  Depends on geometry and supports only (not on sections).
- element flexibility C (n_q x n_q, block diagonal): basic deformations v = C q. Depends on sections.
- projection onto the equilibrium set in a geometry-only metric W (forces scaled by s_F, moments by s_F L_ref):
  q = q_hat - P (B q_hat - p),  P = W^-1 B^T (B W^-1 B^T)^+ ; section-independent, so it can be computed once per
  geometry and reused across a sizing loop.
- compatibility residual: Pi_null C q with Pi_null = I - B^+ B (projector onto null(B), i.e. the self-stress space);
  zero exactly at the FE solution (C q* = B^T u*). Basis-free.
- complementary energy U*(q) = 1/2 q^T C q; on the equilibrium set its minimiser is the FE solution.
All dense numpy / torch float64; intended for graphs with a few hundred basic forces.
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models_L as L
import baselines_L as BL


def _beam_basic_to_local(L_):
    """(12 x 6) map from stored basic forces (N, T, Myi, Myj, Mzi, Mzj) to local end forces
    [-N, Fy1, Fz1, -T, My1, Mz1, N, -Fy1, -Fz1, T, My2, Mz2], with Fy1 = (Mzi+Mzj)/L, Fz1 = -(Myi+Myj)/L."""
    T = np.zeros((12, 6))
    T[0, 0] = -1; T[6, 0] = 1
    T[3, 1] = -1; T[9, 1] = 1
    T[4, 2] = 1; T[10, 3] = 1; T[5, 4] = 1; T[11, 5] = 1
    T[1, 4] = T[1, 5] = 1 / L_; T[7, 4] = T[7, 5] = -1 / L_
    T[2, 2] = T[2, 3] = -1 / L_; T[8, 2] = T[8, 3] = 1 / L_
    return T


def equilibrium_matrix(b):
    """Dense B (6 n_nodes x n_q) on all DOFs, plus the free-DOF index. Rows [node0 dof0..5, node1 ...]."""
    pos = b.pos.double().numpy(); n = pos.shape[0]
    mi, bi = b.member_index.numpy(), b.beam_index.numpy(); Mt, Mb = mi.shape[1], bi.shape[1]
    Bm = np.zeros((6 * n, Mt + 6 * Mb))
    for t in range(Mt):
        i, j = mi[:, t]; d = pos[j] - pos[i]; ex = d / np.linalg.norm(d)
        Bm[6 * i:6 * i + 3, t] = -ex; Bm[6 * j:6 * j + 3, t] = ex
    if Mb:
        vecxz = getattr(b, "beam_vecxz", None)
        vecxz = L.default_vecxz(b.pos[b.beam_index[1]].double() - b.pos[b.beam_index[0]].double()) if vecxz is None else vecxz.double()
        R, Lb = L.local_frames(b.pos.double(), b.beam_index.long(), vecxz)
        R, Lb = R.numpy(), Lb.numpy()
        for e in range(Mb):
            i, j = bi[:, e]; T = _beam_basic_to_local(Lb[e]); Rt = R[e].T
            G = np.zeros((12, 12))
            for k in range(4): G[3 * k:3 * k + 3, 3 * k:3 * k + 3] = Rt
            Be = G @ T
            c = Mt + 6 * e
            Bm[6 * i:6 * i + 6, c:c + 6] = Be[:6]; Bm[6 * j:6 * j + 6, c:c + 6] = Be[6:]
    free = np.flatnonzero((1 - b.bc_mask_dof.double().numpy()).ravel() > 0.5)
    return Bm, free


def flexibility(b):
    """Block-diagonal C (n_q x n_q) in the stored basic-force convention, derived from the element stiffness matrices of
    baselines_L (checked against OpenSees): Kb_e = (B_e^+) K_e (B_e^+)^T, C_e = Kb_e^-1."""
    Bm, _ = equilibrium_matrix(b)
    mi, bi = b.member_index.numpy(), b.beam_index.numpy(); Mt, Mb = mi.shape[1], bi.shape[1]
    nq = Mt + 6 * Mb; C = np.zeros((nq, nq))
    pos = b.pos.double().numpy()
    for t in range(Mt):
        i, j = mi[:, t]; Lt = np.linalg.norm(pos[j] - pos[i])
        C[t, t] = Lt / (float(b.member_E[t]) * float(b.member_A[t]))
    mats = BL.element_matrices(b)
    if Mb:
        Kg, dofs = mats[0]
        for e in range(Mb):
            c = Mt + 6 * e
            Be = Bm[dofs[e], c:c + 6]                                     # (12 x 6)
            Bp = np.linalg.pinv(Be)                                        # (6 x 12)
            Kb = Bp @ Kg[e] @ Bp.T
            C[c:c + 6, c:c + 6] = np.linalg.inv(Kb)
    return C


def basic_vector(tN, qb):
    return np.concatenate([np.asarray(tN, float).ravel(), np.asarray(qb, float).reshape(-1)])


def component_scale(b, sF, Lref):
    """Geometry-only scale per basic force: trusses and beam N by s_F; beam T, My, Mz by s_F L_ref."""
    Mt, Mb = b.member_index.shape[1], b.beam_index.shape[1]
    s = np.concatenate([np.full(Mt, sF), np.tile([sF, sF * Lref, sF * Lref, sF * Lref, sF * Lref, sF * Lref], Mb)])
    return s


def projector(b, sF, Lref):
    """Section-independent pieces for one geometry: B_f (free rows), P, p_f, Pi_null."""
    Bm, free = equilibrium_matrix(b)
    Bf = Bm[free]
    p = np.zeros((b.pos.shape[0], 6)); p[:, :3] = b.load_vec.double().numpy()[:, :3]; pf = p.ravel()[free]
    s2 = component_scale(b, sF, Lref) ** 2
    M = (Bf * s2) @ Bf.T
    Mp = np.linalg.pinv(M, rcond=1e-12)
    P = (s2[:, None] * Bf.T) @ Mp
    Pi = np.eye(Bf.shape[1]) - np.linalg.pinv(Bf, rcond=1e-12) @ Bf
    return dict(Bf=Bf, P=P, pf=pf, Pi=Pi, nfree=len(free), nq=Bf.shape[1],
                rank=int(np.linalg.matrix_rank(Bf, tol=1e-9 * np.abs(Bf).max())))


def check(b, tN, qb):
    """FE solution checks: equilibrium residual and compatibility residual (both relative), and degree of
    indeterminacy r = n_q - rank(B_f)."""
    pr = projector(b, 1.0, 1.0); q = basic_vector(tN, qb); C = flexibility(b)
    eq = np.abs(pr["Bf"] @ q - pr["pf"]).max() / max(np.abs(pr["pf"]).max(), 1e-30)
    v = C @ q; comp = np.linalg.norm(pr["Pi"] @ v) / max(np.linalg.norm(v), 1e-30)
    return dict(eq_rel=float(eq), comp_rel=float(comp), r=pr["nq"] - pr["rank"], nq=pr["nq"], nfree=pr["nfree"])


if __name__ == "__main__":
    from pilot_synth_L import sample, forces
    for s in range(5):
        b = sample(10_000 + s); tN, qb = forces(b.u, b)
        print(s, check(b, tN.numpy(), qb.numpy()))
