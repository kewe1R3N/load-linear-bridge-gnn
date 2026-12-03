"""Synthetic test frames for addendum L code (no project data)."""
import types
import numpy as np
import torch


def make_frame(nx=4, ny=3, seed=0):
    """Grillage at z=0 plus a column at each node of the first row down to z=-3 (fixed bases), truss diagonals."""
    r = np.random.default_rng(seed)
    pos = [[i * 4.0 + r.uniform(-0.3, 0.3), j * 3.0, 0.0] for j in range(ny) for i in range(nx)]
    nid = lambda i, j: j * nx + i
    beams = [(nid(i, j), nid(i + 1, j)) for j in range(ny) for i in range(nx - 1)]
    beams += [(nid(i, j), nid(i, j + 1)) for j in range(ny - 1) for i in range(nx)]
    base0 = len(pos)
    for i in range(nx):
        pos.append([pos[nid(i, 0)][0], 0.0, -3.0]); beams.append((base0 + i, nid(i, 0)))
    trusses = [(nid(i, j), nid(i + 1, j + 1)) for j in range(ny - 1) for i in range(nx - 1)]
    pos = np.array(pos, float)
    n = len(pos)
    bc = np.zeros((n, 6))
    bc[base0:base0 + nx] = 1.0                              # fixed column bases
    bc[nid(nx - 1, ny - 1), :3] = 1.0                       # pinned far corner
    bc[nid(0, ny - 1), :3] = 1.0
    load = np.zeros((n, 6)); load[:base0, 2] = -r.uniform(5e3, 5e4, base0)
    nb, nt = len(beams), len(trusses)
    E = 2.05e11 * np.ones(nb)
    A = r.uniform(5e-3, 2e-2, nb); I = A ** 2 / 12 * r.uniform(1, 3, nb)
    b = types.SimpleNamespace(
        pos=torch.tensor(pos), beam_index=torch.tensor(np.array(beams).T), member_index=torch.tensor(np.array(trusses).T),
        beam_A=torch.tensor(A), beam_E=torch.tensor(E), beam_G=torch.tensor(E / 2.6), beam_Iy=torch.tensor(I),
        beam_Iz=torch.tensor(I * r.uniform(0.5, 2, nb)), beam_J=torch.tensor(I * r.uniform(0.5, 2, nb)),
        member_A=torch.tensor(r.uniform(1e-3, 4e-3, nt)), member_E=torch.tensor(2.05e11 * np.ones(nt)),
        load_vec=torch.tensor(load), bc_mask_dof=torch.tensor(bc), batch=torch.zeros(n, dtype=torch.long))
    return b
