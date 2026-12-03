"""diag11 A, B, C, D, E, F per test structure (state edit). No training; CPU.
  python code/diag11_main_L.py [--sets 0,1,2,3,4,5] [--nB 2000] [--starts 40] [--iters 400]
Needs pilot_L/diag10/feH_edit.pkl (exact FE H), pilot_L/diag11/samples_DE.pkl and pilot_L/diag11/models/*.pkl.
Matrices: rows = loadable nodes (n), columns = member end forces, all multiplied by the utilisation weights w
(torsion 0), so H_w, E_w = (H_hat - H) w; in the notation of the task E = E_w^T (D x n). Ge = E^T E, Gq = H^T H (n x n).
 A  per column ||E e_j|| / ||H e_j||; ||E||_F / ||H||_F.
 B  sqrt(tr(E S E^T) / tr(H S H^T)), S = E[a a^T] of unit-norm loads (diag11_common_L), nB samples per sampled
    distribution, RNG default_rng([set, graph, 2200 + index in B_DISTS]); orig and single exact.
 C  ||E||_2 / ||H||_2; max_f ||E f|| / ||H f|| (exact: H_w^T = Q R, sigma_max(E R^-1)); the same over f >= 0 (projected
    normalised-gradient ascent on the Rayleigh quotient from n unit vectors + ones + --starts random U(0,1) + the clipped
    +/- parts of the top 5 unconstrained maximisers; a LOWER bound); LOADLIN s vs unit F0 s (matched seed):
    eigen-decomposition of R^-T (Ge_L - Ge_F) R^-1, fraction of positive eigenvalues (whitened load directions where
    LOADLIN's relative error is larger), energy share of those directions under S(iid_pos), and P(rel_L > rel_F) over the
    nB iid_pos samples.
 D/E on samples_DE.pkl (50 per distribution) and the 51 test cases (50 stored + the stored single pattern, coefficients
    from diag10 case_matrix): truth = a @ H (exact FE superposition; diag10 D1: equal to the labels to 6e-8);
    c = ||sum a_j q_j|| / sum |a_j| ||q_j|| (weighted), c_gov = the same on the rows of governing members (u_FE >= 0.5 max);
    per linear model rel = ||a E_w|| / ||a H_w|| and gn (eval metric, vectorised util identical to real_force_L.util,
    checked against it); mixture F0 (and LOADLIN s0 / NGO s0 as a linearity check) gn from direct predictions.
 F  Gram of unit-normalised error columns: eigenvalues; top share lambda_1 / n; participation ratio (sum l)^2 / sum l^2;
    |cos| of its top eigenvector with ones/sqrt(n) and with the top right singular vector of H; same two for the top right
    singular vector of E itself.
Output: pilot_L/diag11/raw_<testset>.pkl
"""
import argparse, glob, os, pickle, time
import numpy as np
import scipy.linalg as sla
import diag10_common_L as C
import diag11_common_L as D

ap = argparse.ArgumentParser(); ap.add_argument("--sets", default="0,1,2,3,4,5"); ap.add_argument("--nB", type=int, default=2000)
ap.add_argument("--starts", type=int, default=40); ap.add_argument("--iters", type=int, default=400)
ap.add_argument("--nmax", type=int, default=None, help="test: first nmax structures per set"); ap.add_argument("--tag", default="")
A = ap.parse_args(); C.set_threads(2)
Y = C.Y2R; OUT = f"{Y}/pilot_L/diag11"
LIN = {"u0": "model_F0_het_d256_aug3_e75_la1unit_lr3e-4_seed0", "u1": "model_F0_het_d256_aug3_e75_la1unit_lr3e-4_seed1",
       "u2": "model_F0_het_d256_aug3_e75_la1unit_lr3e-4_seed2", "l0": "model_LOADLIN_het_d256_aug3_e75_la1_seed0",
       "l1": "model_LOADLIN_het_d256_aug3_e75_la1_seed1", "l2": "model_LOADLIN_het_d256_aug3_e75_la1_seed2",
       "n0": "model_NGO_het_d256_aug3_e75_la1_seed0"}
DIRECT = {"m0": "model_F0_het_d256_aug3_e75_la1_seed0", "m1": "model_F0_het_d256_aug3_e75_la1_lr3e-4_seed1",
          "m2": "model_F0_het_d256_aug3_e75_la1_seed2", "l0": LIN["l0"], "n0": LIN["n0"]}
cache = pickle.load(open(f"{Y}/pilot_L/diag10/feH_edit.pkl", "rb"))
SMP = pickle.load(open(f"{OUT}/samples_DE.pkl", "rb"))
MOD = {k: pickle.load(open(f"{OUT}/models/{v}.pkl", "rb"))["res"] for k, v in {**LIN, **DIRECT}.items()}


def nonneg_max(Ge, Gq, starts, iters):
    """max over f >= 0 of f'Ge f / f'Gq f (lower bound): projected normalised-gradient ascent, per-start adaptive step."""
    F = np.maximum(starts, 0); F = F[:, (F > 0).any(0)]
    def nrm(F): return F / np.sqrt(np.einsum("ik,ik->k", F, Gq @ F))
    F = nrm(F); r = np.einsum("ik,ik->k", F, Ge @ F); t = np.full(F.shape[1], 0.1)
    for _ in range(iters):
        g = Ge @ F - r * (Gq @ F); gn_ = np.linalg.norm(g, axis=0) + 1e-300
        Fn = np.maximum(F + t * g / gn_ * np.linalg.norm(F, axis=0), 0); ok = (Fn > 0).any(0)
        Fn[:, ~ok] = F[:, ~ok]; Fn = nrm(Fn); rn = np.einsum("ik,ik->k", Fn, Ge @ Fn)
        acc = rn > r; F[:, acc] = Fn[:, acc]; r[acc] = rn[acc]; t = np.where(acc, t * 1.3, t * 0.5)
        if (t < 1e-9).all(): break
    k = int(np.argmax(r)); return float(np.sqrt(max(r[k], 0))), F[:, k]


def top_vec(G):
    lam, V = np.linalg.eigh(G); return lam[::-1], V[:, ::-1]


t0 = time.time()
for si in map(int, A.sets.split(",")):
    ts = C.TESTSETS[si]; fam = ts.split("_")[1]; RAW = []
    for k, ((gi, G, b, be, ld), ch) in enumerate(zip(C.iter_testset(ts, A.nmax or len(cache[ts])), cache[ts])):
        assert ch["file"] == G["file"] and np.array_equal(ch["ld"], ld) and SMP[ts][k]["file"] == G["file"]
        s = be; n = len(ld); Mt, Mb = s.member_index.shape[1], s.beam_index.shape[1]
        w = C.weights(s); H = ch["H"]; Hw = H * w; uf = D.util_w(s)
        Hm = {m: MOD[m][ts][k]["Hm"].astype(np.float64) for m in LIN}
        Ew = {m: (Hm[m] - H) * w for m in LIN}
        Gq = Hw @ Hw.T; Ge = {m: Ew[m] @ Ew[m].T for m in LIN}
        geo = D.Geo(s, ld); a_orig = -s.load_vec.numpy()[ld, 2].astype(np.float64)
        rec = dict(file=G["file"], n_ld=n)
        # ---- A
        qn = np.linalg.norm(Hw, axis=1)
        rec["A_col"] = {m: (np.linalg.norm(Ew[m], axis=1) / qn) for m in LIN}
        rec["A_fro"] = {m: float(np.linalg.norm(Ew[m]) / np.linalg.norm(Hw)) for m in LIN}
        # ---- B
        rec["B"] = {m: {} for m in LIN}; Siid = None; Aiid = None
        for di, dn in enumerate(D.B_DISTS):
            rs = np.random.default_rng([si, gi, 2200 + di])
            if dn == "single":
                S = np.eye(n) / n
            else:
                As = D.sample_dist(dn, geo, rs, A.nB, fam, a_orig); S = As.T @ As / len(As)
                if dn == "iid_pos": Siid, Aiid = S, As
            den = np.trace(Gq @ S)
            for m in LIN: rec["B"][m][dn] = float(np.sqrt(np.trace(Ge[m] @ S) / den))
        # ---- C
        Q_, R = np.linalg.qr(Hw.T); lq = np.linalg.eigvalsh(Gq)
        rec["C_cond_H"] = float(np.sqrt(lq[-1] / max(lq[0], 1e-300)))
        rec["C_spec"], rec["C_rel"], rec["C_nn"], rec["C_nn_colmax"], rec["C_nn_vs_rel"] = {}, {}, {}, {}, {}
        Wm = {}; X = sla.solve_triangular(R, np.eye(n), lower=False)          # R^-1
        for m in LIN:
            rec["C_spec"][m] = float(np.sqrt(np.linalg.eigvalsh(Ge[m])[-1] / lq[-1]))
            M = X.T @ Ge[m] @ X; M = 0.5 * (M + M.T); lam, V = np.linalg.eigh(M); Wm[m] = (X, M)
            rec["C_rel"][m] = float(np.sqrt(max(lam[-1], 0)))
            rs = np.random.default_rng([si, gi, 3300])
            tops = X @ V[:, -5:]
            starts = np.concatenate([np.eye(n), np.ones((n, 1)), rs.uniform(0, 1, (n, A.starts)), np.maximum(tops, 0), np.maximum(-tops, 0)], 1)
            val, f = nonneg_max(Ge[m], Gq, starts, A.iters)
            rec["C_nn"][m] = val; rec["C_nn_colmax"][m] = float(rec["A_col"][m].max())
        # LOADLIN vs unit F0, matched seeds (and NGO vs unit F0 s0)
        rec["C_share"] = {}
        for a_, b_ in (("l0", "u0"), ("l1", "u1"), ("l2", "u2"), ("n0", "u0")):
            X = Wm[a_][0]; Dm = Wm[a_][1] - Wm[b_][1]; lam, V = np.linalg.eigh(0.5 * (Dm + Dm.T))
            Pp = V[:, lam > 0] @ V[:, lam > 0].T; RSR = R @ Siid @ R.T
            rl = np.sqrt(np.einsum("ki,ij,kj->k", Aiid, Ge[a_], Aiid) / np.einsum("ki,ij,kj->k", Aiid, Gq, Aiid))
            rf = np.sqrt(np.einsum("ki,ij,kj->k", Aiid, Ge[b_], Aiid) / np.einsum("ki,ij,kj->k", Aiid, Gq, Aiid))
            rec["C_share"][f"{a_}>{b_}"] = dict(frac_dirs=float((lam > 0).mean()), energy_iid=float(np.trace(Pp @ RSR) / np.trace(RSR)),
                                                 p_iid=float((rl > rf).mean()))
        # ---- D / E
        a_cases, kinds = C.case_matrix(G, s, "edit", ld)
        srcs = [("case:" + kd, a_cases[kinds == kd]) for kd in C.KINDS] + [(dn, SMP[ts][k][dn]) for dn in D.E_DISTS]
        E = {}
        qnj = qn                                                             # ||q_j|| weighted (all rows)
        for src, a in srcs:
            Qt = a @ H; QtW = Qt * w; uF = uf(Qt); M_ = uF.max(1, keepdims=True); gov = uF >= 0.5 * M_
            grow = D.gov_rows(gov, Mt, Mb)
            c = np.linalg.norm(QtW, axis=1) / (np.abs(a) @ qnj)
            cg = np.empty(len(a))
            for i in range(len(a)):
                rows = grow[i]; cg[i] = np.linalg.norm(QtW[i, rows]) / (np.abs(a[i]) @ np.linalg.norm(Hw[:, rows], axis=1))
            e = dict(c=c, c_gov=cg, rel={}, gn={})
            for m in LIN:
                P = a @ Hm[m]; e["rel"][m] = np.linalg.norm((P - Qt) * w, axis=1) / np.linalg.norm(QtW, axis=1)
                e["gn"][m] = D.gn_batch(uf(P), uF)[0]
            if src in D.D_DISTS:
                e["gn_direct"] = {}; e["lin_check"] = {}
                for m in DIRECT:
                    P = MOD[m][ts][k]["direct"][src].astype(np.float64); e["gn_direct"][m] = D.gn_batch(uf(P), uF)[0]
                    if m in LIN:
                        Ps = a @ Hm[m]; e["lin_check"][m] = float(np.abs(P - Ps).max() / np.abs(Ps).max())
            if k < 3 and src == "iid_pos":                                   # check vectorised util / gn against the eval functions
                for i in range(3):
                    P = a[i] @ Hm["u0"]; g1 = C.gn(C.u_of(s, P, Mt), C.u_of(s, Qt[i], Mt))
                    assert abs(g1 - e["gn"]["u0"][i]) <= 1e-9 * max(1.0, abs(g1)), (g1, e["gn"]["u0"][i])
            E[src] = e
        rec["E"] = E
        # ---- F
        lh, Vh = top_vec(Gq); vH = Vh[:, 0]; one = np.ones(n) / np.sqrt(n); rec["F"] = {}
        for m in LIN:
            En = Ew[m] / np.linalg.norm(Ew[m], axis=1, keepdims=True); lam, V = top_vec(En @ En.T)
            le, Ve = top_vec(Ge[m])
            rec["F"][m] = dict(top_share=float(lam[0] / lam.sum()), PR=float(lam.sum() ** 2 / (lam ** 2).sum()),
                               cos_ones=float(abs(V[:, 0] @ one)), cos_H1=float(abs(V[:, 0] @ vH)),
                               E1_cos_ones=float(abs(Ve[:, 0] @ one)), E1_cos_H1=float(abs(Ve[:, 0] @ vH)),
                               E_top_share=float(le[0] / le.sum()))
        rec["F_H"] = dict(H1_cos_ones=float(abs(vH @ one)))
        RAW.append(rec)
        if k % 20 == 0: print(ts, k, f"{time.time() - t0:.0f}s", flush=True)
    pickle.dump(RAW, open(f"{OUT}/raw{A.tag}_{ts}.pkl", "wb")); print("saved", ts, f"{time.time() - t0:.0f}s", flush=True)
