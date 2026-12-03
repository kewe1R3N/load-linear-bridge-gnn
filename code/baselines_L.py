"""Classical baselines for addendum L (EXPERIMENT_PLAN B0e, B4): sparse stiffness assembly from the same element
mechanics as models_L (checked against OpenSees in tests_L.py T2) and Kirsch's combined approximations (CA) for
reanalysis after section edits.

CA (Kirsch 2000s): with K0 factored once, basis r_1 = K0^-1 f, r_{i+1} = -K0^-1 dK r_i (i < s); reduced system
(R^T K R) y = R^T f, u ~ R y. Cost per edit: s back-substitutions with the existing factorization + one s x s solve,
against one new factorization for a direct re-solve.
"""
from __future__ import annotations
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models_L as L


def element_matrices(b):
    """Global 12x12 beam and 6x6 truss stiffness matrices (float64 numpy) with their DOF index arrays."""
    pos = b.pos.double()
    out = []
    bi = b.beam_index.long()
    if bi.shape[1] > 0:
        vecxz = getattr(b, "beam_vecxz", None)
        vecxz = L.default_vecxz(pos[bi[1]] - pos[bi[0]]) if vecxz is None else vecxz.double()
        R, Lb = L.local_frames(pos, bi, vecxz)
        M = bi.shape[1]
        eye = torch.eye(12, dtype=torch.float64)
        cast = lambda k: getattr(b, k).double()
        cols = []
        for c in range(12):
            dl = eye[c].expand(M, 12)
            cols.append(L.beam_local_forces(dl, Lb, cast("beam_E"), cast("beam_G"), cast("beam_A"), cast("beam_Iy"),
                                            cast("beam_Iz"), cast("beam_J")))
        Kl = torch.stack(cols, -1)                                         # (M, 12, 12) local
        T = torch.zeros(M, 12, 12, dtype=torch.float64)
        for k in range(4):
            T[:, 3 * k:3 * k + 3, 3 * k:3 * k + 3] = R
        Kg = T.transpose(1, 2) @ Kl @ T
        dofs = torch.cat([bi[0].unsqueeze(-1) * 6 + torch.arange(6), bi[1].unsqueeze(-1) * 6 + torch.arange(6)], -1)
        out.append((Kg.numpy(), dofs.numpy()))
    mi = b.member_index.long()
    if mi.shape[1] > 0:
        d = pos[mi[1]] - pos[mi[0]]; Lt = d.norm(dim=-1); ex = d / Lt.unsqueeze(-1)
        k = (b.member_E.double() * b.member_A.double() / Lt)
        kk = k[:, None, None] * ex[:, :, None] * ex[:, None, :]
        Kt = torch.cat([torch.cat([kk, -kk], 2), torch.cat([-kk, kk], 2)], 1)
        dofs = torch.cat([mi[0].unsqueeze(-1) * 6 + torch.arange(3), mi[1].unsqueeze(-1) * 6 + torch.arange(3)], -1)
        out.append((Kt.numpy(), dofs.numpy()))
    return out


def assemble(b):
    n = 6 * b.pos.shape[0]
    rows, cols, vals = [], [], []
    for Ke, dofs in element_matrices(b):
        m = dofs.shape[1]
        rows.append(np.repeat(dofs, m, axis=1).ravel()); cols.append(np.tile(dofs, (1, m)).ravel()); vals.append(Ke.ravel())
    return sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))


def load_vector(b):
    n = b.pos.shape[0]
    f = np.zeros((n, 6)); f[:, :3] = b.load_vec.double().numpy()[:, :3]
    return f.ravel()


def free_dofs(b):
    return np.flatnonzero((1 - b.bc_mask_dof.double().numpy()).ravel() > 0.5)


class Reanalysis:
    """Factor K0 once; then direct re-solve or CA(s) for edited sections. Counts factorizations and back-solves."""
    def __init__(self, b0):
        self.fr = free_dofs(b0)
        self.K0 = assemble(b0)[self.fr][:, self.fr]
        self.f = load_vector(b0)[self.fr]
        self.lu = spla.splu(self.K0)
        self.n = 6 * b0.pos.shape[0]
        self.counts = {"factorizations": 1, "backsolves": 0}

    def _full(self, uf):
        u = np.zeros(self.n); u[self.fr] = uf
        return u.reshape(-1, 6)

    def direct(self, b):
        K = assemble(b)[self.fr][:, self.fr]
        self.counts["factorizations"] += 1
        return self._full(spla.spsolve(K, self.f))

    def ca(self, b, s):
        K = assemble(b)[self.fr][:, self.fr]
        dK = K - self.K0
        r = [self.lu.solve(self.f)]
        for _ in range(s - 1):
            r.append(-self.lu.solve(dK @ r[-1]))
        self.counts["backsolves"] += s
        Rm = np.stack(r, 1)
        Rm, _ = np.linalg.qr(Rm)                                            # conditioning only; same span
        y = np.linalg.solve(Rm.T @ (K @ Rm), Rm.T @ self.f)
        return self._full(Rm @ y)


if __name__ == "__main__":
    import types
    from synth_L import make_frame
    torch.set_default_dtype(torch.float64)
    worst = {}
    for seed in range(5):
        b0 = make_frame(nx=5, ny=4, seed=seed)
        ra = Reanalysis(b0)
        u0 = ra._full(ra.lu.solve(ra.f))
        assert np.abs(L.residual(torch.tensor(u0), b0).numpy()).max() / np.abs(b0.load_vec.numpy()).max() < 1e-8
        for e in (0, b0.beam_index.shape[1] // 2):
            b = types.SimpleNamespace(**vars(b0))
            for k in ("beam_Iy", "beam_Iz", "beam_J"):
                v = getattr(b0, k).clone(); v[e] *= 2.0; setattr(b, k, v)
            ue = ra.direct(b)
            fe = L.element_forces(torch.tensor(ue), b)["beam_local"].numpy()
            for s in (1, 2, 3):
                fa = L.element_forces(torch.tensor(ra.ca(b, s)), b)["beam_local"].numpy()
                err = np.abs(fa - fe).max() / np.abs(fe).max()
                worst[s] = max(worst.get(s, 0), err)
    for s, e in worst.items():
        print(f"CA s={s}: worst relative member-force error over 10 single-member I x2 edits = {e:.2e}")
