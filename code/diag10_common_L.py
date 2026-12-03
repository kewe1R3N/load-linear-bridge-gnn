"""Shared helpers for the diag10 diagnostics (new file; nothing existing is modified).
Loads the helper definitions of real_force_L.py exactly as eval_multiload_super_L.py does (prefix exec, dev = cpu),
so load / fe / util / collate are the evaluation's own functions.

Vector convention: a member-force vector q = concat(truss N (Mt), beam basic forces (Mb, 6) flattened row-major),
beam components (N, T, My_i, My_j, Mz_i, Mz_j) as real_force_L / models_L.
Utilisation-relevant weights w (used for all norms / SVDs in diag10): truss 1/(fy A_t); beam
[1/(fy A), 0, 1/(fy S_y), 1/(fy S_y), 1/(fy S_z), 1/(fy S_z)] with S as in real_force_L.util (torsion has weight 0: util
does not use it). |w q| is then in utilisation units; util(q) = |w0 q0| + max(|w2 q2|+|w4 q4|, |w3 q3|+|w5 q5|) per beam.
"""
import os, sys, types
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np

Y2R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_src = open(f"{Y2R}/code/real_force_L.py").read().split("\n")
_defs = "\n".join(_src[:next(i for i, l in enumerate(_src) if l.startswith("t0 = time.time(); train"))]).replace('dev = "cuda"', 'dev = "cpu"')
_argv = sys.argv; sys.argv = ["real_force_L.py", "--out", "/tmp", "--arm", "F0", "--train", "_het", "--d", "256"]
G_ = {"__file__": f"{Y2R}/code/real_force_L.py", "__name__": "rfl"}; exec(compile(_defs, f"{Y2R}/code/real_force_L.py", "exec"), G_)
sys.argv = _argv
torch, L, BL, util, collate, load, fe, FY = (G_[k] for k in ("torch", "L", "BL", "util", "collate", "load", "fe", "FY"))
sys.path.insert(0, f"{Y2R}/code")
import loadcases_L as LC  # noqa: E402
import scipy.sparse.linalg as spla  # noqa: E402

FAMS = ("vierendeel", "arch", "girder")
TESTSETS = [f"{h}_{f}" for h in ("homog", "het") for f in FAMS]
KINDS = ("sw_patch", "sw_axle2", "rand_full", "rand_patch", "rand_axles", "rand_deadlive", "single")


def set_threads(n):
    torch.set_num_threads(n)


def edited(b, e):
    be = types.SimpleNamespace(**vars(b))
    for k in ("beam_Iy", "beam_Iz", "beam_J"):
        v = getattr(b, k).clone(); v[e] *= 2.0; setattr(be, k, v)
    return be


def loadable(b):
    return np.flatnonzero(LC.Deck(b.pos.numpy(), b.bc_mask_dof.numpy()).loadable)


def weights(b):
    """(Mt + 6 Mb,) utilisation weights, see module doc."""
    A, Iy, Iz = b.beam_A, b.beam_Iy, b.beam_Iz
    Sy, Sz = Iy / (0.5 * torch.sqrt(12 * Iy / A)), Iz / (0.5 * torch.sqrt(12 * Iz / A))
    wb = torch.stack([1 / (FY * A), torch.zeros_like(A), 1 / (FY * Sy), 1 / (FY * Sy), 1 / (FY * Sz), 1 / (FY * Sz)], 1)
    return torch.cat([1 / (FY * b.member_A), wb.reshape(-1)]).double().numpy()


def flat(tN, qb):
    """(C, Mt), (C, Mb, 6) -> (C, Mt + 6 Mb) float64 numpy."""
    tN = np.asarray(tN, dtype=np.float64); qb = np.asarray(qb, dtype=np.float64)
    return np.concatenate([tN.reshape(tN.shape[0], -1), qb.reshape(qb.shape[0], -1)], 1)


def unflat(q, Mt):
    q = torch.as_tensor(q, dtype=torch.float64)
    return q[:Mt], q[Mt:].reshape(-1, 6)


def fe_unit(b, ld):
    """Exact FE member forces for a downward unit load (-1 N) at each loadable node: (n_ld, Mt + 6 Mb) float64.
    Same machinery as build_multiload_L.fe_multi (SuperLU once, back-substitution, models_L.element_forces) but kept
    in float64."""
    fr = BL.free_dofs(b); lu = spla.splu(BL.assemble(b)[fr][:, fr].tocsc()); n = b.pos.shape[0]
    F = np.zeros((len(ld), n, 6)); F[np.arange(len(ld)), ld, 2] = -1.0; F = F.reshape(len(ld), -1)[:, fr].T
    U = np.zeros((len(ld), 6 * n)); U[:, fr] = lu.solve(np.ascontiguousarray(F)).T
    out = []
    for u in U:
        ef = L.element_forces(torch.tensor(u.reshape(-1, 6)), b)
        out.append(np.concatenate([ef["truss_N"].double().reshape(-1).numpy(), L.basic_from_local_torch(ef["beam_local"]).double().numpy().reshape(-1)]))
    return np.array(out)


def gn(uP, uF):
    """Normalised governing error, identical to eval_multiload_*: max over u_FE >= 0.5 max u_FE of |du| / max u_FE."""
    M = uF.max(); gov = uF >= 0.5 * M; return float((uP - uF).abs()[gov].max() / M)


def u_of(s, q, Mt):
    tN, qb = unflat(q, Mt); return util(s, tN, qb)


def iter_testset(name, n_max=None):
    """Yields (gi, G, b, be, ld) for the test set test_<name>.pkl."""
    import pickle
    D = pickle.load(open(f"{Y2R}/pilot_L/multiload/test_{name}.pkl", "rb"))
    for gi, G in enumerate(D["graphs"][:n_max]):
        b = load(G["file"]); be = edited(b, G["e"]); yield gi, G, b, be, loadable(b)


def case_matrix(G, s, st, ld):
    """Load coefficients a (51, n_ld) >= 0 (50 test cases + stored single pattern) and kinds (51,).
    Asserts every load is downward and on loadable nodes only (as eval_multiload_super_L)."""
    S = G["states"][st]; Fall = np.vstack([S["Fz"], s.load_vec.numpy()[:, 2][None]])
    off = np.delete(Fall, ld, axis=1); assert np.abs(off).max(initial=0) == 0 and Fall.max() <= 0
    return -Fall[:, ld], np.array(list(G["kinds"]) + ["single"])


def labels(G, s, st):
    """Stored FE labels of the 50 cases (float32 -> float64) + FE of the stored single pattern (real_force_L.fe): (51, D)."""
    S = G["states"][st]; tF, qF = fe(s)
    return np.vstack([flat(S["tN"], S["qb"]), flat(tF[None].numpy(), qF[None].numpy())])
