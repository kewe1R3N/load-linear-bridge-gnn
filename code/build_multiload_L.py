"""Build the fixed multi-load TEST sets (CPU, deterministic). Output: pilot_L/multiload/test_{homog|het}_{fam}.pkl
Graphs = the 600 test graphs of real_force_L.py (truss_test_audit, first 100 per family, homog '' and het '_het'), with the
same single-member I x2 edit draw (rng(1) per test set). States: 'edit' (as the baseline evaluation) and 'base' (unedited).
Cases per state (50): 20 patch-sweep positions (patch 20 % of span, both sides, q = P_ref), 20 two-axle sweep positions
(spacing = mean panel length, Q = P_ref per axle per line, both sides), 10 random cases [full, patch x3, axles x3,
deadlive x3] from loadcases_L. P_ref = generator P fitted from the stored load. Labels: sparse LU (SuperLU) once per state,
one back-substitution per case, member forces by models_L.element_forces (same as real_force_L.fe).
Pickle content: dict(meta=..., graphs=[dict(file, e, P_ref, states=dict(edit=dict(kinds, params, Fz (C, Nn) f64,
tN (C, Mt) f32, qb (C, Mb, 6) f32), base=...))]).
"""
import os, sys, types, pickle, time, glob
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np, torch, scipy.sparse.linalg as spla
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models_L as L, baselines_L as BL, loadcases_L as LC

ROOT = "/home/kewei/FEA"; FAMS = ("vierendeel", "arch", "girder"); N_TEST = 100
RAND_KINDS = ["full", "patch", "patch", "patch", "axles", "axles", "axles", "deadlive", "deadlive", "deadlive"]
KEYS = ("beam_A", "beam_E", "beam_G", "beam_Iy", "beam_Iz", "beam_J", "member_A", "member_E", "load_vec", "bc_mask_dof")


def load(f):                                     # identical to real_force_L.load
    z = np.load(f); t = lambda k: torch.tensor(z[k].astype(np.float64))
    b = types.SimpleNamespace(pos=t("pos"), beam_index=torch.tensor(z["beam_index"]).long(), member_index=torch.tensor(z["member_index"]).long(),
                              **{k: t(k) for k in KEYS})
    b.tN = t("member_N").reshape(-1); b.qb = t("beam_basic").reshape(-1, 6)
    return b


def edited(b, e):
    be = types.SimpleNamespace(**vars(b))
    for k in ("beam_Iy", "beam_Iz", "beam_J"):
        v = getattr(b, k).clone(); v[e] *= 2.0; setattr(be, k, v)
    return be


def fe_multi(b, fzs):
    fr = BL.free_dofs(b); lu = spla.splu(BL.assemble(b)[fr][:, fr].tocsc()); n = b.pos.shape[0]
    F = np.zeros((len(fzs), n, 6)); F[:, :, 2] = np.asarray(fzs); F = F.reshape(len(fzs), -1)[:, fr].T
    U = np.zeros((len(fzs), 6 * n)); U[:, fr] = lu.solve(np.ascontiguousarray(F)).T
    tN, qb = [], []
    for u in U:
        ef = L.element_forces(torch.tensor(u.reshape(-1, 6)), b)
        tN.append(ef["truss_N"].double().reshape(-1).numpy()); qb.append(L.basic_from_local_torch(ef["beam_local"]).double().numpy())
    return np.array(tN, dtype=np.float32), np.array(qb, dtype=np.float32)


def cases(dk, P_ref, fam, rs):
    out = dk.sweep_patch(P_ref, 0.2, 20) + dk.sweep_axles(P_ref, 20) + [dk.draw(k, rs, LC.P_RANGE[fam]) for k in RAND_KINDS]
    return [o[0] for o in out], [o[1]["kind"] if not o[1]["kind"] in RAND_KINDS else "rand_" + o[1]["kind"] for o in out], [o[1] for o in out]


if __name__ == "__main__":
    torch.set_num_threads(4); out_dir = sys.argv[1] if len(sys.argv) > 1 else "pilot_L/multiload"; os.makedirs(out_dir, exist_ok=True); t0 = time.time()
    for ts in ("", "_het"):
        for fam in FAMS:
            rng = np.random.default_rng(1); G = []
            for i, f in enumerate(sorted(glob.glob(f"{ROOT}/sprint_x_{fam}{ts}/truss_test_audit/*.npz"))[:N_TEST]):
                b = load(f); e = int(rng.integers(b.beam_index.shape[1])); be = edited(b, e)
                dk = LC.Deck(b.pos.numpy(), b.bc_mask_dof.numpy()); P_ref = LC.check_original(dk, b.load_vec.numpy())[0]
                fz, kinds, params = cases(dk, P_ref, fam, np.random.default_rng([i, FAMS.index(fam), 0 if ts == "" else 1, 2027]))
                st = {}
                for name, s in (("edit", be), ("base", b)):
                    tN, qb = fe_multi(s, fz); assert np.isfinite(tN).all() and np.isfinite(qb).all()
                    st[name] = dict(Fz=np.array(fz), tN=tN, qb=qb)
                G.append(dict(file=f, e=e, P_ref=P_ref, kinds=kinds, params=params, states=st))
            name = f"test_{'homog' if ts == '' else 'het'}_{fam}.pkl"
            pickle.dump(dict(meta=dict(doc=__doc__, rand_kinds=RAND_KINDS), graphs=G), open(os.path.join(out_dir, name), "wb"))
            print(name, len(G), f"{time.time() - t0:.0f}s", flush=True)
