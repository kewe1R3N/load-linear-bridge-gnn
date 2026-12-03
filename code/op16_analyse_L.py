"""op16 step 2 (DEVELOPMENT SET, EXPLORATORY, seed 0, 120 structures): operator-level analysis of pilot_L/op16/ops.pkl.

Conventions (see op16_build_L.py): H, Hhat (n_ld, D), q(a) = a @ H. Operator in loss units: A = W H^T (D x n_ld), W = w_loss
(1 for truss N / beam N, 1 / L_ref for beam T, My, Mz = the SmoothL1 term of loss B after dividing by component_scale with s_F
taken out). Error operator E_m = W (Hhat_m - H)^T. Training energy of a unit direction v under sampler S: eps_S(v) =
v^T C_S v / tr C_S (C_S 'norm' = loads divided by their own peak nodal load, the SmoothL1 view; 'raw' as sensitivity).
Model <-> own training metric: L_R0 <-> R0, L_R1 <-> R1, Jft <-> R0 (fine-tuned on R0 combined loads after unit pre-training),
U <-> unit (isotropic: eps = 1/n for every v; no within-structure contrast).
Directions: (a) right singular vectors of A ('svd'); (b) right singular vectors of A restricted to the mirror-symmetric and
antisymmetric load subspaces ('split', type s / a; diag13 geometric mirror map).
Items 3-7 of the op16 brief; outputs in pilot_L/op16/ (results.json, tables.md, fig/*.png).
"""
import json, os, pickle, sys
import numpy as np
from scipy.stats import spearmanr
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

Y2R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f"{Y2R}/pilot_L/op16"; FIG = f"{OUT}/fig"
os.makedirs(FIG, exist_ok=True)
MODELS = ["L_R0", "L_R1", "Jft", "U"]; OWN = {"L_R0": "R0", "L_R1": "R1", "Jft": "R0", "U": "unit"}
GROUPS = [f"{s}_{f}" for s in ("homog", "het") for f in ("vierendeel", "arch", "girder")]
PAIRS = [("L_R0", "L_R1"), ("L_R0", "Jft"), ("L_R0", "U"), ("L_R1", "U"), ("L_R1", "Jft"), ("Jft", "U")]
ROLE_NAMES = ["chord_bot", "chord_top", "post", "floor", "strut_top", "rib", "tie", "rib_strut", "tie_strut", "girder", "floor_beam", "bracing", "hanger"]
TINY = 1e-300


def sp(x, y):
    x, y = np.asarray(x), np.asarray(y); m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 4 or np.ptp(x[m]) == 0 or np.ptp(y[m]) == 0: return np.nan
    return float(spearmanr(x[m], y[m])[0])


def rk(x):
    return np.argsort(np.argsort(x)).astype(float)


def partial_sp(x, y, z):
    """Spearman partial correlation of x and y given z (z may be 2-D: columns)."""
    x, y = rk(x), rk(y); Z = np.atleast_2d(z).T if np.ndim(z) == 1 else z
    Z = np.column_stack([np.ones(len(x))] + [rk(c) for c in Z.T])
    rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]; ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    if np.std(rx) == 0 or np.std(ry) == 0: return np.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def med(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; return float(np.median(x)) if len(x) else np.nan


def sym_bases(perm):
    n = len(perm); S, A = [], []
    for i in range(n):
        j = perm[i]
        if j == i:
            e = np.zeros(n); e[i] = 1; S.append(e)
        elif i < j:
            e = np.zeros(n); e[i] = e[j] = 2 ** -.5; S.append(e)
            e = np.zeros(n); e[i] = 2 ** -.5; e[j] = -2 ** -.5; A.append(e)
    return np.array(S).T, (np.array(A).T if A else np.zeros((n, 0)))


def svd_dirs(Aop, B=None):
    """Right singular vectors of Aop (restricted to span(B) if given). Returns V (n, k), s (k,)."""
    if B is None:
        _, s, Vt = np.linalg.svd(Aop, full_matrices=False); return Vt.T, s
    if B.shape[1] == 0: return np.zeros((Aop.shape[1], 0)), np.zeros(0)
    _, s, Vt = np.linalg.svd(Aop @ B, full_matrices=False); return B @ Vt.T, s


def xperm(file, n_ld):
    """Longitudinal mirror x -> 2 x_mid - x on the loadable nodes (geometry only, tolerance 1e-4 span), or None."""
    import loadcases_L as LC
    z = np.load(file); p = z["pos"].astype(np.float64); dk = LC.Deck(p, z["bc_mask_dof"].astype(np.float64)); ld = np.flatnonzero(dk.loadable)
    assert len(ld) == n_ld
    xm = dk.x0 + 0.5 * dk.span; P = p[ld]; Q = P.copy(); Q[:, 0] = 2 * xm - P[:, 0]
    d = np.linalg.norm(Q[:, None] - P[None], axis=2); j = d.argmin(1)
    if d[np.arange(len(ld)), j].max() > 1e-4 * dk.span or len(np.unique(j)) != len(ld) or not np.array_equal(j[j], np.arange(len(ld))): return None
    return j


def ax_bend(q, Mt, w):
    """Axial vs bending squared utilisation parts of raw force vectors q (..., D) with utilisation weights w."""
    u = q * w; ax = (u[..., :Mt] ** 2).sum(-1); ub = u[..., Mt:].reshape(*u.shape[:-1], -1, 6)
    ax = ax + (ub[..., 0] ** 2).sum(-1); bd = (ub[..., 2:] ** 2).sum(-1).sum(-1); return ax, bd


def member_rows(Mt, Mb):
    """index lists of output components per member: trusses first (1 comp), then beams (6 comps)."""
    return [np.array([m]) for m in range(Mt)] + [Mt + 6 * e + np.arange(6) for e in range(Mb)]


def main():
    D = pickle.load(open(f"{OUT}/ops.pkl", "rb")); recs = D["recs"]
    dirrows = []     # per direction (svd and split)
    struct = []      # per structure
    coh = []         # item 4
    fam6 = []        # item 6
    roles = []       # item 7a by role
    mem = []         # item 7b member level
    for r in recs:
        H = r["H"]; n = r["n_ld"]; Mt, Mb = r["Mt"], r["Mb"]; W = r["w_loss"]; Wu = r["w_util"]
        A = (H * W).T
        Em = {m: ((r["Hh"][m] - H) * W).T for m in MODELS}
        Ps, Pa = sym_bases(r["perm"])
        Cn = {k: r["C"][k]["norm"] for k in ("R0", "R1", "unit")}; Cr = {k: r["C"][k]["raw"] for k in ("R0", "R1", "unit")}
        # utilisation-weighted operator (7a)
        Au = (H * Wu).T
        V, s = svd_dirs(A); Vs, ss = svd_dirs(A, Ps); Va, sa = svd_dirs(A, Pa)
        Vus, sus = svd_dirs(Au, Ps); Vua, sua = svd_dirs(Au, Pa)
        sets = [("svd", V, s, ["-"] * len(s)), ("split", np.hstack([Vs, Va]), np.r_[ss, sa], ["s"] * len(ss) + ["a"] * len(sa)),
                ("usplit", np.hstack([Vus, Vua]), np.r_[sus, sua], ["s"] * len(sus) + ["a"] * len(sua))]   # utilisation-metric SVD (7a)
        Eu_m = {m: ((r["Hh"][m] - H) * Wu).T for m in MODELS}
        cnull = {}
        for sk_, kd_ in (("R0", "ceig0"), ("R1", "ceig1")):   # eigenbasis of the training second moment (descending eigenvalue)
            ev_, U_ = np.linalg.eigh(Cn[sk_]); o_ = np.argsort(-ev_); ev_, U_ = ev_[o_], U_[:, o_]; nul = ev_ < 1e-10 * ev_.max()
            sets.append((kd_, U_, np.linalg.norm(A @ U_, axis=0), ["null" if z else "range" for z in nul]))
            cnull[sk_] = (nul, U_)
        xp = xperm(r["file"], n); xvalid = xp is not None
        if xvalid:
            Xs, Xa = sym_bases(xp)
            V1, s1 = svd_dirs(A, Xs); V2, s2 = svd_dirs(A, Xa); V3, s3 = svd_dirs(Au, Xs); V4, s4 = svd_dirs(Au, Xa)
            sets += [("xsplit", np.hstack([V1, V2]), np.r_[s1, s2], ["s"] * len(s1) + ["a"] * len(s2)),
                     ("uxsplit", np.hstack([V3, V4]), np.r_[s3, s4], ["s"] * len(s3) + ["a"] * len(s4))]
        jump = None
        if True:
            # local stiffness jump per member: max |log(stiffness) difference| to members sharing a node (beams: EI, trusses: EA)
            bi, mi = r["beam_index"], r["member_index"]; stiff = np.r_[np.log(r["member_A"]), np.log(r["beam_I"])]
            ends = np.c_[mi, bi].T; nn = ends.max() + 1; inc = [[] for _ in range(nn)]
            for k_, (i, j) in enumerate(ends): inc[i].append(k_); inc[j].append(k_)
            # compare only within the same member class (trusses with trusses, beams with beams)
            cls = np.r_[np.zeros(Mt, int), np.ones(Mb, int)]
            jump = np.zeros(Mt + Mb)
            for k_, (i, j) in enumerate(ends):
                nb = [x for x in inc[i] + inc[j] if x != k_ and cls[x] == cls[k_]]
                jump[k_] = max([abs(stiff[k_] - stiff[x]) for x in nb], default=0.0)
            contrast = dict(sd_logI=float(np.std(np.log(r["beam_I"]))), sd_logA_truss=float(np.std(np.log(r["member_A"]))) if Mt else np.nan,
                            mean_jump_beam=float(jump[Mt:].mean()))
        rows_idx = member_rows(Mt, Mb); role_m = np.r_[r["trole"], r["brole"]]
        Hraw = H.T  # (D, n) raw forces per unit load
        for kind, VV, sv, typ in sets:
            for k in range(VV.shape[1]):
                v = VV[:, k]; Av = A @ v; nA = np.linalg.norm(Av)
                d = dict(ts=r["ts"], set=r["set"], fam=r["fam"], gi=r["gi"], n=n, kind=kind, k=k, kn=k / max(n - 1, 1), typ=typ[k],
                         sig=float(sv[k]), sig_rel=float(sv[k] / s[0]))
                nAu = np.linalg.norm(Au @ v)
                for m in MODELS:
                    d[f"r_{m}"] = float(np.linalg.norm(Em[m] @ v) / max(nA, TINY))
                    d[f"ru_{m}"] = float(np.linalg.norm(Eu_m[m] @ v) / max(nAu, TINY))
                for sk in ("R0", "R1", "unit"):
                    d[f"eps_{sk}"] = float(v @ Cn[sk] @ v / np.trace(Cn[sk])); d[f"epsraw_{sk}"] = float(v @ Cr[sk] @ v / np.trace(Cr[sk]))
                ev = {m: Em[m] @ v for m in MODELS}
                for a_, b_ in PAIRS:
                    x, y = ev[a_], ev[b_]
                    d[f"d_{a_}|{b_}"] = float(np.linalg.norm(x - y) / max(nA, TINY))
                    d[f"cos_{a_}|{b_}"] = float(x @ y / max(np.linalg.norm(x) * np.linalg.norm(y), TINY))
                # 7a: axial / bending share of the response (utilisation weights), gain in utilisation per N
                q = Hraw @ v; ax, bd = ax_bend(q, Mt, Wu); d["ax_share"] = float(ax / max(ax + bd, TINY)); d["gain_util"] = float(nAu)
                d["gain_util_l1"] = float(nAu / np.abs(v).sum()); d["uniform_overlap"] = float(abs(v.sum()) / np.sqrt(n))
                axl, bdl = ax_bend(q, Mt, W); d["ax_share_loss"] = float(axl / max(axl + bdl, TINY))
                for m in ("L_R0", "L_R1"):
                    eq = (r["Hh"][m] - H).T @ v; ea, eb_ = ax_bend(eq, Mt, Wu); d[f"errax_share_{m}"] = float(ea / max(ea + eb_, TINY))
                # 7b: response-weighted stiffness jump of the direction
                resp_m = np.array([np.sum((Av[ix]) ** 2) for ix in rows_idx]); d["jump_w"] = float(resp_m @ jump / max(resp_m.sum(), TINY))
                if r["fam"] == "arch" and kind in ("usplit", "uxsplit"):
                    qu = (q * Wu); share = {}
                    for rid in np.unique(role_m):
                        sel = np.flatnonzero(role_m == rid); e2 = sum(np.sum(qu[rows_idx[x]] ** 2) for x in sel); share[ROLE_NAMES[rid]] = e2
                    tot = sum(share.values()); roles.append(dict(kind=kind, set=r["set"], ts=r["ts"], gi=r["gi"], typ=typ[k], k=k, **{kk: vv / tot for kk, vv in share.items()}))
                dirrows.append(d)
        # structure-level
        srow = dict(ts=r["ts"], set=r["set"], fam=r["fam"], gi=r["gi"], n=n, Mt=Mt, Mb=Mb, role_ok=r["role_ok"],
                    flex_asym=float(np.abs(r["Flex"] - r["Flex"].T).max() / np.abs(r["Flex"]).max()), K_asym=r["Ksym"],
                    frac_sym_R0=float(np.trace(Ps.T @ Cn["R0"] @ Ps) / np.trace(Cn["R0"])), frac_sym_R1=float(np.trace(Ps.T @ Cn["R1"] @ Ps) / np.trace(Cn["R1"])),
                    frac_sym_unit=float(np.trace(Ps.T @ Cn["unit"] @ Ps) / np.trace(Cn["unit"])), x_valid=xvalid,
                    xfrac_sym_R0=float(np.trace(Xs.T @ Cn["R0"] @ Xs) / np.trace(Cn["R0"])) if xvalid else np.nan,
                    xfrac_sym_R1=float(np.trace(Xs.T @ Cn["R1"] @ Xs) / np.trace(Cn["R1"])) if xvalid else np.nan, **contrast)
        for sk_ in ("R0", "R1"):
            nul, U_ = cnull[sk_]; srow[f"null_dim_{sk_}"] = int(nul.sum())
            for m in MODELS:
                for nm_, msk in (("null", nul), ("range", ~nul)):
                    P_ = U_[:, msk]
                    srow[f"rel_{nm_}_{sk_}_{m}"] = float(np.linalg.norm(Em[m] @ P_) / np.linalg.norm(A @ P_)) if msk.any() else np.nan
                    srow[f"urel_{nm_}_{sk_}_{m}"] = float(np.linalg.norm(Eu_m[m] @ P_) / np.linalg.norm(Au @ P_)) if msk.any() else np.nan
        for m in MODELS:
            srow[f"relF_{m}"] = float(np.linalg.norm(Em[m]) / np.linalg.norm(A))
            for sk in ("R0", "R1", "unit"):   # 6b: relative error under each training metric
                srow[f"relC_{m}_{sk}"] = float(np.sqrt(np.trace(Em[m] @ Cn[sk] @ Em[m].T) / np.trace(A @ Cn[sk] @ A.T)))
        struct.append(srow)
        # item 4: coherence
        loads = {"full_ones": np.ones(n)}
        for fr_, a_ in zip(r["fam_rows"], r["Afam"]):
            if fr_["side"] == "L" and fr_["alpha"] in (0.0, 1.0) and fr_["cov"] in ("c15", "c40", "c100", "ax2"):
                loads[f"{fr_['layout']}_a{int(fr_['alpha'])}"] = a_ / a_.max()
        for ln, f in loads.items():
            row = dict(ts=r["ts"], set=r["set"], fam=r["fam"], gi=r["gi"], load=ln, fam_load=ln.split("_")[0] if ln != "full_ones" else "full_ones")
            for m, M_ in list(Em.items()) + [("H", A)]:
                cols = M_ * f; tot = np.sum(cols.sum(1) ** 2); diag = np.sum(cols ** 2)
                row[f"ratio_{m}"] = float(tot / max(diag, TINY))
                if m != "H": row[f"rel_{m}"] = float(np.sqrt(tot) / np.linalg.norm(A @ f))
            for m, M_ in list(Eu_m.items()) + [("H", Au)]:
                cols = M_ * f; tot = np.sum(cols.sum(1) ** 2); diag = np.sum(cols ** 2)
                row[f"uratio_{m}"] = float(tot / max(diag, TINY))
                if m != "H": row[f"urel_{m}"] = float(np.sqrt(tot) / np.linalg.norm(Au @ f))
            row["n_loaded"] = int((f > 0).sum()); coh.append(row)
        # item 6: family second moments, operator prediction vs measured
        frs = r["fam_rows"]; Af = r["Afam"]
        for cov in ("c15", "c40", "c100", "ax2"):
            for al in (0.0, 1.0):
                ix = [i for i, x in enumerate(frs) if x["cov"] == cov and x["alpha"] == al]
                if not ix: continue
                F_ = Af[ix]; CT = F_.T @ F_ / len(ix)
                row = dict(ts=r["ts"], set=r["set"], fam=r["fam"], gi=r["gi"], cov=cov, alpha=al, idx=ix)
                den = np.trace(A @ CT @ A.T)
                for m in MODELS:
                    pred = np.trace(Em[m] @ CT @ Em[m].T)
                    if m in r["direct"]:
                        Qd = r["direct"][m][ix].astype(np.float64); meas = np.mean(np.sum(((Qd - F_ @ H) * W) ** 2, 1))
                    else:
                        meas = np.mean(np.sum(((F_ @ r["Hh"][m] - F_ @ H) * W) ** 2, 1))   # superposition route = model's own route
                    row[f"pred_{m}"] = float(pred / den); row[f"meas_{m}"] = float(meas / den)
                    row[f"predu_{m}"] = float(np.trace(Eu_m[m] @ CT @ Eu_m[m].T) / np.trace(Au @ CT @ Au.T))
                fam6.append(row)
        # item 7b member level (utilisation weighting, over all unit loads)
        for m in ("L_R0", "L_R1", "U", "Jft"):
            Eu = ((r["Hh"][m] - H) * Wu).T
            relm = np.array([np.linalg.norm(Eu[ix]) / max(np.linalg.norm(Au[ix]), TINY) for ix in rows_idx])
            errm = np.array([np.linalg.norm(Eu[ix]) for ix in rows_idx]) / np.linalg.norm(Eu)
            ok = np.array([np.linalg.norm(Au[ix]) for ix in rows_idx]) > 1e-3 * np.abs(Au).max()
            beam = np.r_[np.zeros(Mt, bool), np.ones(Mb, bool)] & ok
            thr = np.quantile(jump[beam], .9); hi = (jump[beam] >= thr) if thr > 0 else None
            mem.append(dict(ts=r["ts"], set=r["set"], fam=r["fam"], gi=r["gi"], model=m,
                            rho_rel_jump_beam=sp(relm[beam], jump[beam]), rho_err_jump_beam=sp(errm[beam], jump[beam]),
                            top10_jump_errshare=np.nan if hi is None else float((errm[beam] ** 2)[hi].sum() / max((errm[beam] ** 2).sum(), TINY)),
                            top10_jump_respshare=np.nan if hi is None else float(np.array([np.sum(Au[ix] ** 2) for ix in rows_idx])[beam][hi].sum()
                                                       / np.array([np.sum(Au[ix] ** 2) for ix in rows_idx])[beam].sum())))
    pickle.dump(dict(dirrows=dirrows, struct=struct, coh=coh, fam6=fam6, roles=roles, mem=mem), open(f"{OUT}/analysis_rows.pkl", "wb"))
    print("rows", len(dirrows), len(struct), len(coh), len(fam6))


if __name__ == "__main__":
    main()
