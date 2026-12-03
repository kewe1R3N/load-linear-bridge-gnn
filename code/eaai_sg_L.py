"""External baseline S (StructGNN) for EAAI v1.1 (work package T, spec 3.7). New file; nothing existing is modified.

Implementation used: code/real_pub_L.py --model SG --variant aligned --sg_hidden 900 (3,669,169 parameters, F0 3,652,941),
run through code/eaai_train_L.py --model S (same data path, sampler, checkpoints and records as the other models), lr 3e-4.
  * member forces: StructGNNPub member-END decoders (one MLP per quantity on [h_node, member unit direction, is_beam]);
    truss N and beam N, T = mean of the two end predictions, My_i/Mz_i from end i, My_j/Mz_j from end j
    (baselines_pub_L.StructGNNPub.forward_all, unchanged); trained with loss B (label_loss of real_force_L.py) on these.
  * displacement targets: only the NATIVE variant uses them (auxiliary L1 term). The FE displacement of the existing
    solver carries an arbitrary rigid rotation about the vertical axis (singular K, pilot_L/NULLSPACE_AUDIT.md). For every
    family the same treatment is applied (eaai_train_L patches real_pub_L's displacement line to call remove_zrot):
        u <- u - n (n^T u) / (n^T n)   over the free DOFs,  n = rigid rotation about the vertical axis through the pin
    (n_i = (-(y_i - c_y), x_i - c_x, 0, 0, 0, 1), centre c fitted so that n vanishes at every restrained DOF; asserted).
    The result is the unique solution orthogonal to the null mode, independent of the arbitrary rotation amplitude.
    The aligned (formal) S never reads displacements; its targets are member forces, which the mode does not affect.

  python code/eaai_sg_L.py --check [--n 10] [--root /home/kewei/FEA] [--out eaai_v1/logs/sg_zrot_check.json]
    numeric before/after check on het training structures of vierendeel, arch and girder (stored load + 3 loadcases).
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def zrot_mode(b):
    """Rigid z-rotation n (6 n_nodes,) vanishing at every restrained DOF; centre from the restrained ux / uy DOFs."""
    pos = np.asarray(b.pos, dtype=np.float64); bc = np.asarray(b.bc_mask_dof, dtype=np.float64) > 0.5; N = len(pos)
    assert not bc[:, 5].any(), "a restrained rz DOF suppresses the z-rotation mode"
    rows, rhs = [], []
    for i in np.flatnonzero(bc[:, 0]): rows.append([0.0, 1.0]); rhs.append(pos[i, 1])     # -(y - cy) = 0 -> cy = y
    for i in np.flatnonzero(bc[:, 1]): rows.append([1.0, 0.0]); rhs.append(pos[i, 0])     # x - cx = 0 -> cx = x
    c, *_ = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)
    n = np.zeros((N, 6)); n[:, 0] = -(pos[:, 1] - c[1]); n[:, 1] = pos[:, 0] - c[0]; n[:, 5] = 1.0
    span = np.ptp(pos[:, :2], axis=0).max()
    assert np.abs(n[bc]).max(initial=0) <= 1e-9 * span, "z-rotation not admissible for these supports"
    n[bc] = 0.0
    return n.reshape(-1)


def remove_zrot(b, u):
    u = np.asarray(u, dtype=np.float64).reshape(-1); n = zrot_mode(b)
    return u - n * (n @ u) / (n @ n)


def _check(root, n_per, out):
    import types, glob, scipy.sparse as sps, scipy.sparse.linalg as spla
    import torch
    Y2R = os.path.dirname(HERE)
    src = open(f"{HERE}/real_force_L.py").read().split("\n")
    defs = "\n".join(src[:next(i for i, l in enumerate(src) if l.startswith("t0 = time.time(); train"))]).replace('dev = "cuda"', 'dev = "cpu"')
    sys.argv = ["real_force_L.py", "--out", "/tmp", "--arm", "F0", "--train", "_het", "--d", "256"]
    g = {"__file__": f"{HERE}/real_force_L.py", "__name__": "rfl"}; exec(compile(defs, f"{HERE}/real_force_L.py", "exec"), g)
    load, BL, L = g["load"], g["BL"], g["L"]
    import loadcases_L as LC
    rep = {}
    for fi, fam in enumerate(("vierendeel", "arch", "girder")):
        rows = []
        for j, f in enumerate(sorted(glob.glob(f"{root}/sprint_x_{fam}_het/truss_train/*.npz"))[:n_per]):
            b = load(f); fr = BL.free_dofs(b); K = BL.assemble(b)[fr][:, fr].tocsc(); lu = spla.splu(K)
            n = zrot_mode(b); nf = n[fr]
            Kn = float(np.abs(K @ nf).max() / abs(K).max())
            dk = LC.Deck(b.pos.numpy(), b.bc_mask_dof.numpy()); rs = np.random.default_rng([j, fi, 5150])
            loads = [BL.load_vector(b)]
            for kd in ("patch", "axles", "deadlive"):
                c = types.SimpleNamespace(**vars(b)); c.load_vec = torch.tensor(LC.to_load_vec(dk.draw(kd, rs, LC.P_RANGE[fam])[0])); loads.append(BL.load_vector(c))
            Kaug = sps.bmat([[K, sps.csc_matrix(nf[:, None])], [sps.csc_matrix(nf[None, :]), None]]).tocsc()
            for p in loads:
                u = np.zeros(6 * b.pos.shape[0]); u[fr] = lu.solve(p[fr])                       # existing solver path
                un = np.linalg.norm(u); rot_before = abs(n @ u) / (np.linalg.norm(n) * un)
                ur = remove_zrot(b, u); rot_after = abs(n @ ur) / (np.linalg.norm(n) * np.linalg.norm(ur))
                ur2 = remove_zrot(b, u + 1e3 * un / np.linalg.norm(n) * n)                    # add an arbitrary large rotation
                ua = np.zeros_like(u); ua[fr] = spla.spsolve(Kaug, np.r_[p[fr], 0.0])[:-1]   # unique solution with n^T u = 0
                f0 = L.element_forces(torch.tensor(u.reshape(-1, 6)), b); f1 = L.element_forces(torch.tensor(ur.reshape(-1, 6)), b)
                q0 = torch.cat([f0["truss_N"].reshape(-1), L.basic_from_local_torch(f0["beam_local"]).reshape(-1)]).double().numpy()
                q1 = torch.cat([f1["truss_N"].reshape(-1), L.basic_from_local_torch(f1["beam_local"]).reshape(-1)]).double().numpy()
                rows.append(dict(rot_before=rot_before, rot_after=rot_after, indep=np.linalg.norm(ur2 - ur) / np.linalg.norm(ur),
                                 vs_bordered=np.linalg.norm(ur - ua) / np.linalg.norm(ua), max_transl_change=float(np.abs((u - ur).reshape(-1, 6)[:, :3]).max() / np.abs(ur.reshape(-1, 6)[:, :3]).max()),
                                 force_change=float(np.abs(q1 - q0).max() / np.abs(q0).max()), Kn=Kn))
        q = lambda k: dict(median=float(np.median([r[k] for r in rows])), max=float(np.max([r[k] for r in rows])))
        rep[fam] = dict(cases=len(rows), **{k: q(k) for k in rows[0]})
    os.makedirs(os.path.dirname(out), exist_ok=True); json.dump(rep, open(out, "w"), indent=1); print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--check", action="store_true"); ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--root", default="/home/kewei/FEA"); ap.add_argument("--out", default="eaai_v1/logs/sg_zrot_check.json")
    A = ap.parse_args()
    if A.check: _check(A.root, A.n, A.out)
