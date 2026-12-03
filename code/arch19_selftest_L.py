"""arch19 self-test: vectorised element matrices vs stab18_common_L (k_beam, kg_beam); FE solve vs OpenSees labels;
buckling vs Euler / stab18 dense solver on a generated arch2. -> pilot_L/arch19/selftest.json"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arch19_fe_L as F, arch19_gen_L as A
import stab18_common_L as S

out = {}
rng = np.random.default_rng(0); n = 20
L, Ar, E, G, J, Iy, Iz, N = (rng.uniform(0.5, 2, n) for _ in range(8))
kv = F.k_local(L, Ar, E, G, J, Iy, Iz); gv = F.kg_local(L, N, Ar, Iy + Iz)
out["k_local_vs_stab18"] = max(float(np.abs(kv[e] - S.k_beam(L[e], Ar[e], E[e], G[e], J[e], Iy[e], Iz[e])).max()) for e in range(n))
out["kg_local_vs_stab18"] = max(float(np.abs(gv[e] - S.kg_beam(L[e], N[e], Ar[e], Iy[e] + Iz[e])).max()) for e in range(n))

# Euler column (pinned-pinned, 1 m, n_sub 8) and textbook box properties
P = np.array([[0, 0, 0], [0, 0, 1.0]]) * 1.0; P = np.array([[0.0, 0, 0], [1.0, 0, 0]])
bc = np.zeros((2, 6)); bc[0, :3] = 1; bc[1, 1:3] = 1; bc[0, 3] = 1
fe = F.FE(P, [(0, 1, 1e-2, 2e11, 8e10, 1e-6, 1e-6, 2e-6)], [], bc, n_sub=8)
lam, _ = fe.buckle(-np.ones(len(fe.L)), np.zeros(0), k=2)
out["euler_pinned_ratio"] = float(lam[0] / (np.pi ** 2 * 2e11 * 1e-6 / 1.0))
b = F.box(1.0, 0.8, 0.02, 0.02); out["box_A_check"] = float(b["A"] - (1.0 * 0.8 - 0.76 * 0.96))

t = time.time(); r = A.generate_arch2(8_190_000_000 + 1); out["gen_time"] = time.time() - t
sm, m = r
# FE (vectorised, n_sub 1) vs OpenSees stored labels
p, top = A._geometry(8_190_000_000 + 1)
Sx = dict(A=sm["beam_A"].astype(float), Iy=sm["beam_Iy"].astype(float), Iz=sm["beam_Iz"].astype(float), J=sm["beam_J"].astype(float))
At = sm["member_A"].astype(float)
fe1 = A.fe_model(p, top, Sx, At, 1); U = fe1.solve(A.zvec(fe1, sm["load_vec"][:, 2].astype(float)))
fl, Nt = fe1.forces(U); qb = fe1.basic_orig(fl)[0]
sc = np.abs(sm["beam_basic"]).max(0); sc[sc == 0] = 1
out["fe_vs_opensees_qb"] = float((np.abs(qb - sm["beam_basic"]) / sc).max())
out["fe_vs_opensees_N"] = float(np.abs(Nt[0] - sm["member_N"]).max() / np.abs(sm["member_N"]).max())
# buckling: arch19 sparse vs stab18 dense (Mesh + assemble + Buckle) on n_sub 2, design combination 0
import types, torch
ns = types.SimpleNamespace(pos=torch.tensor(sm["pos"].astype(float)), beam_index=torch.tensor(sm["beam_index"]),
                           member_index=torch.tensor(sm["member_index"]), bc_mask_dof=torch.tensor(sm["bc_mask_dof"].astype(float)),
                           **{k: torch.tensor(sm[k].astype(float)) for k in ("beam_A", "beam_E", "beam_G", "beam_J", "beam_Iy", "beam_Iz", "member_A", "member_E")})
ms = S.Mesh(ns, 2); Ke = S.assemble(ms); bk = S.Buckle(ms, Ke)
ld = A.design_loads(p, top); Gsw = A.self_weight(top, Sx, At); fz = A.GAMMA * (Gsw + ld["G_deck"] + ld["Q"][1])
Fv = np.zeros(ms.nd); Fv[2:6 * ms.n0:6] = fz
fr = ms.free
import scipy.sparse.linalg as spla
Uv = np.zeros(ms.nd); Uv[fr] = spla.spsolve(Ke[fr][:, fr].tocsc(), Fv[fr])
_, Nb, Ntt = S.linear(ms, Ke, Uv[None] * 0 + Fv[None])
l_dense = bk.solve(S.assemble(ms, Nb[0], Ntt[0]), 2, vecs=False)[0]
fe2 = A.fe_model(p, top, Sx, At, 2); U2 = fe2.solve(A.zvec(fe2, fz)); Nb2, Nt2 = fe2.axial_elements(U2)
l_sparse = fe2.buckle(Nb2[0], Nt2[0], k=2)[0]
out["buckle_sparse_vs_stab18_dense"] = [float(l_sparse[0] / l_dense[0]), float(l_sparse[1] / l_dense[1])]
out["Ke_vs_stab18"] = float(abs(fe2.Ke() - Ke).max() / abs(Ke).max())
out["n_null_stab18"] = int(bk.null.shape[1]); out["ke_ev_stab18"] = bk.ke_ev.tolist()
print(json.dumps(out, indent=1))
os.makedirs(f"{S.Y2R}/pilot_L/arch19", exist_ok=True)
json.dump(out, open(f"{S.Y2R}/pilot_L/arch19/selftest.json", "w"), indent=1)
