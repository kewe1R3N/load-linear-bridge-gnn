"""M0 check (NOTES_L V1-V3): models_L / baselines_L element mechanics reproduce the stored FE forces of the project
data. For each file: assemble K (baselines_L), direct solve, member forces via models_L.element_forces, compare with
stored member_N and beam_basic (relative to the largest stored force / moment of the file)."""
import glob, json, os, sys, types
import numpy as np, scipy.sparse.linalg as spla, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models_L as L, baselines_L as BL
out = {}
for root in sys.argv[2:]:
    for fam in ("vierendeel", "arch", "girder"):
        files = sorted(glob.glob(f"{root}/sprint_x_{fam}/truss_test_audit/*.npz"))[:40]
        worst = {"truss_N": 0.0, "beam_axial_torsion": 0.0, "beam_moments": 0.0}; nn = []
        for f in files:
            z = np.load(f)
            t = lambda k: torch.tensor(z[k].astype(np.float64))
            b = types.SimpleNamespace(pos=t("pos"), beam_index=torch.tensor(z["beam_index"]), member_index=torch.tensor(z["member_index"]),
                                      load_vec=t("load_vec"), bc_mask_dof=t("bc_mask_dof"),
                                      **{k: t(k) for k in ("beam_A", "beam_E", "beam_G", "beam_Iy", "beam_Iz", "beam_J", "member_A", "member_E")})
            fr = BL.free_dofs(b); K = BL.assemble(b)[fr][:, fr]
            u = np.zeros(6 * b.pos.shape[0]); u[fr] = spla.spsolve(K.tocsc(), BL.load_vector(b)[fr])
            ef = L.element_forces(torch.tensor(u.reshape(-1, 6)), b)
            qb = L.basic_from_local_torch(ef["beam_local"]).numpy(); tN = ef["truss_N"].numpy()
            sb = z["beam_basic"].astype(np.float64); sN = z["member_N"].astype(np.float64)
            fmax = max(np.abs(sb[:, :1]).max(), np.abs(sN).max() if len(sN) else 0, 1e-30); mmax = max(np.abs(sb[:, 2:]).max(), 1e-30)
            if len(sN): worst["truss_N"] = max(worst["truss_N"], np.abs(tN - sN).max() / fmax)
            worst["beam_axial_torsion"] = max(worst["beam_axial_torsion"], np.abs(qb[:, 0] - sb[:, 0]).max() / fmax, np.abs(qb[:, 1] - sb[:, 1]).max() / mmax)
            worst["beam_moments"] = max(worst["beam_moments"], np.abs(qb[:, 2:] - sb[:, 2:]).max() / mmax)
            nn.append((b.pos.shape[0], b.beam_index.shape[1], b.member_index.shape[1]))
        nn = np.array(nn)
        out[f"{os.path.basename(root)}/{fam}"] = dict(files=len(files), worst_rel_err=worst, nodes_median=int(np.median(nn[:, 0])), beams_median=int(np.median(nn[:, 1])), trusses_median=int(np.median(nn[:, 2])))
        print(fam, len(files), {k: f"{v:.1e}" for k, v in worst.items()}, "nodes/beams/trusses median", np.median(nn, 0).astype(int).tolist(), flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
