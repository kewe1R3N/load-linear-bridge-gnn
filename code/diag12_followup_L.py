"""diag12 follow-up, per-model raw pass (no training, CPU).
  python code/diag12_followup_L.py KEY [--threads 3]      KEY in diag12_common_L.MODELS
Per test structure (600, state edit): predicted unit responses Hm (downward -1 N at every loadable node; LOADLIN / NGO via
forward_multi, F0 via one batched forward_all of unit copies) and exact FE H (pilot_L/diag10/feH_edit.pkl). Weighted
(utilisation) rows, torsion excluded, as in diag10 / diag12. Hop distance d(j, e) = min over the member's end nodes.
Records per structure:
 P1  per hop bin (0-1, 2-3, 4-6, 7-8, 9-12, >12) over (loadable node, weighted row) entries: count, sum H^2, max |H|,
     sum E^2, max |E|, sum (E / max_s |H|)^2 (structure-normalised abs. error); member-level (node, member) pair count and the
     FE utilisation of the unit response per (node, member) (real_force_L.util of each unit response): sum u^2, max u.
 P2  far-field ldz blocks (tau = 8 and 4; same construction as diag12_A_L: best span prefix/suffix of loadable nodes, rows of
     members farther than tau from every chosen node): FE and model singular values (normalised, first 12), effective rank
     99 % / 99.9 %, numerical rank 1e-6 / 1e-3; r = FE eff99: spurious energy of the model block outside the FE leading-r
     left (output) subspace ||(I - U_r U_r^T) B_m||^2/||B_m||^2 and right (load) subspace ||B_m (I - V_r V_r^T)||^2/||B_m||^2;
     principal angles (deg) between leading-r left subspaces and between leading-r right subspaces of FE and model.
 P3  per case (50 stored + the stored single pattern; P = a @ Hm, superposed): kind, gn (normalised governing error vs stored
     labels, the eval function), global relative error ||w(P - Y)|| / ||w Y||; envelope gn for sw_patch, sw_axle2, sw_both.
 P4  per case, tau in (6, 8): error vector e = sum_j a_j eps_j (weighted rows), e_far = contribution of loaded nodes with
     d(j, row's member) > tau. Additive shares (sum of near + far shares = 1):
       share_govmember = <e_far, e>/||e||^2 over the rows of the governing member (argmax FE utilisation)
       share_gov       = same over the rows of all governing members (u_FE >= 0.5 max)
       share_all       = same over all rows
     frac_far_load_gov = share of the total load sum_j a_j that is farther than tau from the governing member;
     gn_far_oracle  = gn with far contributions (per row) replaced by exact FE; gn_near_oracle = near contributions exact.
Output: pilot_L/diag12/followup_raw_<KEY>.pkl
"""
import argparse, pickle, time
import numpy as np
import scipy.linalg as sla
import diag12_common_L as D

C = D.C; torch = C.torch
ap = argparse.ArgumentParser(); ap.add_argument("key"); ap.add_argument("--threads", type=int, default=3); ap.add_argument("--n", type=int, default=100)
A = ap.parse_args(); C.set_threads(A.threads)
m, mt = D.load_model(D.MODELS[A.key])
cache = pickle.load(open(f"{C.Y2R}/pilot_L/diag10/feH_edit.pkl", "rb"))
HOPB = ((0, 1), (2, 3), (4, 6), (7, 8), (9, 12), (13, 10 ** 9))
SW = {"sw_patch": ("sw_patch",), "sw_axle2": ("sw_axle2",), "sw_both": ("sw_patch", "sw_axle2")}
K = 8


def best_block(nodes_sorted, dist_nm, nrows_per_member, tau):
    best = (-1, -1, None, None)
    for order in (np.arange(len(nodes_sorted)), np.arange(len(nodes_sorted))[::-1]):
        mind = np.full(dist_nm.shape[1], np.inf)
        for p, i in enumerate(order):
            mind = np.minimum(mind, dist_nm[i]); far = mind > tau
            nc = p + 1; nr = int(nrows_per_member[far].sum()); sc = (min(nc, nr), nc)
            if sc > best[:2]: best = (sc[0], sc[1], order[:p + 1].copy(), far.copy())
    return best[2], best[3]


def svinfo(B):
    U, s, Vt = np.linalg.svd(B, full_matrices=False); e = np.cumsum(s ** 2) / np.sum(s ** 2)
    return U, s, Vt, dict(sv=(s[:12] / s[0]).tolist(), eff99=int(np.searchsorted(e, .99) + 1), eff999=int(np.searchsorted(e, .999) + 1),
                          r6=int((s > 1e-6 * s[0]).sum()), r3=int((s > 1e-3 * s[0]).sum()), shape=list(B.shape))


def u_mem(s, q, Mt, Mb):
    """real_force_L.util returns [beams; trusses]; reorder to the member order [trusses; beams] of diag12_common_L.hops."""
    u = C.u_of(s, q, Mt).numpy(); return np.concatenate([u[Mb:], u[:Mb]])


raw = []; t0 = time.time()
for ts in C.TESTSETS:
    for (gi, G, b, be, ld), ch in zip(C.iter_testset(ts, A.n), cache[ts]):
        assert ch["file"] == G["file"] and np.array_equal(ch["ld"], ld)
        s = be; Mt, Mb = s.member_index.shape[1], s.beam_index.shape[1]; n = s.pos.shape[0]
        H = ch["H"]; Hm = D.unit_responses(m, mt, s, ld); w = C.weights(s); keep = w > 0
        Dm, mem = D.hops(s); rowm = D.rows_of_members(Mt, Mb); dnm = D.node_member_dist(Dm, mem, ld)   # (n_ld, M)
        dist = dnm[:, rowm]                                                       # (n_ld, Drows)
        Hw, Ew = H * w, (Hm - H) * w; maxH = np.abs(Hw[:, keep]).max()
        r = dict(ts=ts, gi=gi, fam=ts.split("_")[1], set=ts.split("_")[0], diam=float(Dm.max()), n_ld=len(ld), M=int(mem.shape[1]), p1=[], p1u=[])
        # ---- P1
        dk = dist[:, keep]; H2 = Hw[:, keep] ** 2; E2 = Ew[:, keep] ** 2
        for lo, hi in HOPB:
            mk = (dk >= lo) & (dk <= hi)
            r["p1"].append(dict(n=int(mk.sum()), h2=float(H2[mk].sum()), hmax=float(np.sqrt(H2[mk].max())) if mk.any() else 0.0,
                                e2=float(E2[mk].sum()), emax=float(np.sqrt(E2[mk].max())) if mk.any() else 0.0, en2=float(E2[mk].sum() / maxH ** 2)))
        if A.key.endswith("s0") and A.key.startswith("LOADLIN"):                 # FE utilisation per unit load: once (truth only)
            U = np.array([u_mem(s, H[j], Mt, Mb) for j in range(len(ld))])          # (n_ld, M), member order [trusses; beams]
            for lo, hi in HOPB:
                mk = (dnm >= lo) & (dnm <= hi)
                r["p1u"].append(dict(n=int(mk.sum()), u2=float((U[mk] ** 2).sum()), umax=float(U[mk].max()) if mk.any() else 0.0))
        # ---- P2
        span = int(np.argmax(np.ptp(s.pos.numpy(), 0))); o = np.argsort(s.pos.numpy()[ld, span], kind="stable")
        nrow_mem = np.bincount(rowm[keep], minlength=mem.shape[1]); r["p2"] = {}
        for tau in (8, 4):
            sel, far = best_block(ld[o], dnm[o], nrow_mem, tau)
            rsel = keep & far[rowm]; cols = o[sel]
            if rsel.sum() == 0: r["p2"][tau] = None; continue
            Bf = Hw[cols][:, rsel].T; Bm = (Hm * w)[cols][:, rsel].T
            Uf, sf, Vf, inf_f = svinfo(Bf); Um, sm, Vm, inf_m = svinfo(Bm); rr = inf_f["eff99"]
            PL = Uf[:, :rr]; PR = Vf[:rr].T; nB = np.sum(Bm ** 2)
            spl = float(np.sum((Bm - PL @ (PL.T @ Bm)) ** 2) / nB); spr = float(np.sum((Bm - (Bm @ PR) @ PR.T) ** 2) / nB)
            aL = np.degrees(sla.subspace_angles(PL, Um[:, :rr])); aR = np.degrees(sla.subspace_angles(PR, Vm[:rr].T))
            r["p2"][tau] = dict(fe=inf_f, model=inf_m, r=rr, spur_left=spl, spur_right=spr, angL_max=float(aL.max()), angL_mean=float(aL.mean()),
                                angR_max=float(aR.max()), angR_mean=float(aR.mean()), relerr=float(np.linalg.norm(Bm - Bf) / np.linalg.norm(Bf)))
        # ---- P3 / P4
        a, kinds = C.case_matrix(G, s, "edit", ld); Y = C.labels(G, s, "edit"); P = a @ Hm
        uF = [C.u_of(s, Y[k], Mt) for k in range(len(a))]; uP = [C.u_of(s, P[k], Mt) for k in range(len(a))]
        Yw = Y * w; cases = []
        far_masks = {tau: dist > tau for tau in (6, 8)}
        for k in range(len(a)):
            ak = a[k]; e = ak @ Ew; c = dict(kind=str(kinds[k]), gn=C.gn(uP[k], uF[k]),
                                             relerr=float(np.linalg.norm((P[k] - Y[k])[keep] * w[keep]) / np.linalg.norm(Yw[k][keep])))
            uf = np.concatenate([uF[k].numpy()[Mb:], uF[k].numpy()[:Mb]]); gmem = int(uf.argmax()); govm = np.flatnonzero(uf >= 0.5 * uf.max())
            rows_g = keep & (rowm == gmem); rows_G = keep & np.isin(rowm, govm)
            ee = {"g": float(e[rows_g] @ e[rows_g]), "G": float(e[rows_G] @ e[rows_G]), "A": float(e[keep] @ e[keep])}
            for tau, fm in far_masks.items():
                ef = (ak[:, None] * Ew * fm).sum(0)
                c[f"sh_gm_{tau}"] = float(ef[rows_g] @ e[rows_g] / ee["g"]) if ee["g"] > 0 else np.nan
                c[f"sh_gov_{tau}"] = float(ef[rows_G] @ e[rows_G] / ee["G"]) if ee["G"] > 0 else np.nan
                c[f"sh_all_{tau}"] = float(ef[keep] @ e[keep] / ee["A"]) if ee["A"] > 0 else np.nan
                c[f"farload_{tau}"] = float(ak[dnm[:, gmem] > tau].sum() / ak.sum())
                Pfo = ak @ np.where(fm, H, Hm); Pno = ak @ np.where(fm, Hm, H)
                c[f"gn_faror_{tau}"] = C.gn(C.u_of(s, Pfo, Mt), uF[k]); c[f"gn_nearor_{tau}"] = C.gn(C.u_of(s, Pno, Mt), uF[k])
            cases.append(c)
        r["cases"] = cases; r["env"] = {}
        for sw, kk in SW.items():
            ii = np.flatnonzero(np.isin(kinds, kk))
            EF = torch.stack([uF[k] for k in ii]).max(0).values; EP = torch.stack([uP[k] for k in ii]).max(0).values
            r["env"][sw] = C.gn(EP, EF)
        raw.append(r)
    print(ts, len(raw), f"{time.time() - t0:.0f}s", flush=True)
pickle.dump(dict(key=A.key, model=D.MODELS[A.key], mtype=mt, doc=__doc__, raw=raw), open(f"{C.Y2R}/pilot_L/diag12/followup_raw_{A.key}.pkl", "wb"))
print("done", f"{time.time() - t0:.0f}s")
