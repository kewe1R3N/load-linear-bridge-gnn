"""stab18 method validation (textbook cases; no project data). -> pilot_L/stab18/validate.json
  V1 Euler column pinned-pinned and cantilever, n_sub 1/2/4/8, M1 and M2 vs pi^2 EI / (k L)^2.
  V2 two-hinged parabolic arch, f/l = 0.1 / 0.2 / 0.3, uniform load per horizontal length (nodal, 20 panels),
     vs Timoshenko & Gere Table 7.3 gamma (q_cr = gamma EI / l^3: 28.5 / 45.4 / 46.5), in-plane (out-of-plane restrained).
  V3 lateral-torsional buckling of a simply supported beam under uniform moment (fork supports), Iz >> Iy, M_cr =
     (pi / L) sqrt(E Iy G J) (no warping): M2 only (M1 has no moment terms by construction).
  V4 K_e of own assembly vs OpenSees Linear printA on a random dev arch (and its linear forces vs cached H): done in run.
"""
import json, os, sys, types
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stab18_common_L as S

E, G = 2.1e11, 8.1e10


def ns(pos, beams, trusses, bc, A, Iy, Iz, J):
    t = lambda x: torch.tensor(np.asarray(x, dtype=np.float64))
    nb = len(beams)
    return types.SimpleNamespace(pos=t(pos), beam_index=torch.tensor(np.array(beams).T.reshape(2, -1)),
                                 member_index=torch.zeros((2, 0), dtype=torch.long), member_A=t([]), member_E=t([]),
                                 beam_A=t([A] * nb), beam_E=t([E] * nb), beam_G=t([G] * nb), beam_J=t([J] * nb),
                                 beam_Iy=t([Iy] * nb), beam_Iz=t([Iz] * nb), bc_mask_dof=t(bc))


def run_case(s, F0, n_sub, eps=1e-4):
    """F0: load on original nodes (n0, 6). Returns lambda_cr M1, M2 and mode types."""
    m = S.Mesh(s, n_sub); Ke = S.assemble(m); F = np.zeros(m.nd); F[:6 * m.n0] = F0.reshape(-1)
    _, Nb, Nt = S.linear(m, Ke, F[None]); Kg1 = S.assemble(m, Nb[0], Nt[0]); bk = S.Buckle(m, Ke)
    l1, P1 = bk.solve(Kg1, 2)
    o = S.OSMesh(m, True); Kg2, ok = o.Kg_diff(F, eps); l2, P2 = bk.solve(Kg2, 2)
    o2 = S.OSMesh(m, False); K0 = o2.tangent(); fr = m.free; Kd = Ke.toarray()[np.ix_(fr, fr)]; keerr = float(np.abs(K0[np.ix_(fr, fr)] - Kd).max() / np.abs(Kd).max())
    return dict(M1=float(l1[0]), M2=float(l2[0]), M1_type=S.classify(m, P1[:, 0])["type"], M2_type=S.classify(m, P2[:, 0])["type"],
                Ke_vs_OS=keerr, ok=ok)


def main():
    res = {}
    # V1 column along x, L = 10, solid square-ish section
    L, A, I = 10.0, 0.01, 1e-5; n = 2
    pos = [[0, 0, 0], [L, 0, 0]]
    Pe = np.pi ** 2 * E * I / L ** 2
    bc_pp = [[1, 1, 1, 1, 0, 0], [0, 1, 1, 0, 0, 0]]          # pinned-pinned (torsion fixed at one end)
    bc_cf = [[1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0]]          # cantilever
    for name, bc, ref in (("pinned", bc_pp, Pe), ("cantilever", bc_cf, Pe / 4)):
        for nsub in (1, 2, 4, 8):
            s = ns(pos, [(0, 1)], [], bc, A, I, I, 2 * I); F0 = np.zeros((2, 6)); F0[1, 0] = -1.0
            r = run_case(s, F0, nsub, eps=ref * 1e-4); r.update(ratio_M1=r["M1"] / ref, ratio_M2=r["M2"] / ref)
            res[f"V1_{name}_n{nsub}"] = r; print(name, nsub, r, flush=True)
    # V2 two-hinged parabolic arch, span l = 50, 20 panels, out-of-plane restrained at all nodes
    l, npn = 50.0, 20; A, I = 0.02, 2e-4
    gam = {0.1: 28.5, 0.2: 45.4, 0.3: 46.5}
    for fl, g in gam.items():
        f = fl * l; x = np.linspace(0, l, npn + 1); z = 4 * f * x * (l - x) / l ** 2
        pos = np.c_[x, np.zeros_like(x), z]; beams = [(k, k + 1) for k in range(npn)]
        bc = np.zeros((npn + 1, 6)); bc[:, 1] = 1; bc[:, 3] = 1; bc[:, 5] = 1   # in-plane: u_y, rx, rz fixed everywhere
        bc[0, :3] = 1; bc[-1, :3] = 1
        s = ns(pos, beams, [], bc, A, I, I, 2 * I)
        F0 = np.zeros((npn + 1, 6)); dx = l / npn; F0[1:-1, 2] = -dx      # q = 1 N/m per horizontal length
        ref = g * E * I / l ** 3
        for nsub in (1, 2, 4):
            r = run_case(s, F0, nsub, eps=ref * 1e-4); r.update(ratio_M1=r["M1"] / ref, ratio_M2=r["M2"] / ref)
            res[f"V2_f{fl}_n{nsub}"] = r; print("arch", fl, nsub, r, flush=True)
    # V3 LTB, uniform moment: beam along x, strong axis bending in the x-z plane (Iy large), weak Iz small
    L = 10.0; A = 0.01; Iy, Iz, J = 1e-4, 1e-6, 2e-6
    npn = 10; x = np.linspace(0, L, npn + 1); pos = np.c_[x, 0 * x, 0 * x]; beams = [(k, k + 1) for k in range(npn)]
    bc = np.zeros((npn + 1, 6)); bc[0, :4] = 1; bc[-1, 1:4] = 1          # fork supports: u,v,w,rx at 0; v,w,rx at L
    s = ns(pos, beams, [], bc, A, Iy, Iz, J)
    F0 = np.zeros((npn + 1, 6)); F0[0, 4] = -1.0; F0[-1, 4] = 1.0       # equal and opposite end moments about global y
    ref = np.pi / L * np.sqrt(E * Iz * G * J)
    for nsub in (1, 2):
        r = run_case(s, F0, nsub, eps=ref * 1e-4); r.update(ratio_M1=r["M1"] / ref, ratio_M2=r["M2"] / ref)
        res[f"V3_ltb_n{nsub}"] = r; print("ltb", nsub, r, flush=True)
    os.makedirs(S.OUT, exist_ok=True); json.dump(res, open(f"{S.OUT}/validate.json", "w"), indent=1)


if __name__ == "__main__":
    main()
