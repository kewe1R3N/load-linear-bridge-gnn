"""gv20 per-structure checks, OLD development structures (sprint_x_<fam>{,_het}/truss_test_audit[0:100], read-only) and NEW
pilot structures side by side, same code. -> pilot_L/gv20/raw/<fam>_<set>_<k>.pkl
Items: label reproduction through the existing loader FE (real_force_L.fe via diag10_common_L); mechanism (scaled K
eigenvalues, stored supports); geometry / sections / slenderness / steel weight; graph size; dataset cases (51: 20 patch
sweeps + 20 two-axle sweeps + 10 random + stored; OLD: build_multiload_L.cases with the family P_RANGE; NEW: arch19v2_loads_L.cases
with the per-structure design-tied range), linear utilisation (u_code = real_force_L.util formula for all; NEW also u_true with
the stored W_el), live only, dead + live, factored 1.25 DC + 1.5 DW + 1.75 case; main-member vs all-member governing; with the
beam_Mcorr own-span correction; Vierendeel: linearised buckling (stab18 matrices, n_sub 4) for every case alone, NEW also
dead + case, the four Strength I arrangements and dead alone.
usage: gv20_check_L.py fam [nproc=5] [n=100] [sets=old_homog,old_het,new_homog,new_het]
"""
import glob, json, os, pickle, sys, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import diag10_common_L as C
import diag11_common_L as D11
import loadcases_L as LC
import build_multiload_L as BM
import arch19v2_loads_L as VL
import arch19_fe_L as F
import arch19_check_L as K1
import gv20_common_L as G

Y2R = C.Y2R; RAW = f"{Y2R}/pilot_L/gv20/raw"; NSUB = 4
FAM = sys.argv[1] if len(sys.argv) > 1 else "girder"
TAG = {"girder": "girder2", "vierendeel": "vier2"}


def files(fam, st):
    if st.startswith("old"):
        return sorted(glob.glob(f"/home/kewei/FEA/sprint_x_{fam}{'_het' if st == 'old_het' else ''}/truss_test_audit/*.npz"))[:100]
    return sorted(glob.glob(f"{Y2R}/pilot_L/gv20/data/sprint_x_{TAG[fam]}{'_het' if st == 'new_het' else ''}/pilot/*.npz"))


def mod(fam):
    if fam == "girder":
        import gv20_girder_L as M
    else:
        import gv20_vier_L as M
    return M


def roles_old(fam, P, bi):
    d = P[bi[1]] - P[bi[0]]; L = np.linalg.norm(d, axis=1); zmin = np.minimum(P[bi[0], 2], P[bi[1], 2])
    if fam == "girder":
        return np.where(np.abs(d[:, 0]) > 0.99 * L, "girder", "cross")
    out = np.where(np.abs(d[:, 0]) > 0.99 * L, np.where(zmin > 1e-6, "chord_top", "chord_bot"),
                   np.where(np.abs(d[:, 2]) > 0.99 * L, "post", np.where(zmin > 1e-6, "strut", "cross")))
    return out


def geom(fam, b, z, new, broles):
    P = b.pos.numpy(); bi = b.beam_index.numpy(); A_ = b.beam_A.numpy(); Iy = b.beam_Iy.numpy(); Iz = b.beam_Iz.numpy(); J = b.beam_J.numpy()
    tA = b.member_A.numpy(); mi = b.member_index.numpy()
    d = P[bi[1]] - P[bi[0]]; L = np.linalg.norm(d, axis=1); span = float(np.ptp(P[:, 0])); width = float(np.ptp(P[:, 1]))
    tL = np.linalg.norm(P[mi[1]] - P[mi[0]], axis=1)
    kap = (1 + G.KAPPA_B, 1 + G.KAPPA_T)
    steel = (G.RHO_STEEL * (A_ * L).sum() * kap[0] + G.RHO_STEEL * (tA * tL).sum() * kap[1]) / 9.81
    o = dict(span=span, n_nodes=len(P), n_beams=int(bi.shape[1]), n_truss=int(mi.shape[1]), J_over_I=float(np.median(J / np.maximum(Iy, Iz))))
    if new:
        meta = json.loads(str(z["gv20_meta"])); pp = meta["params"]; o["deck_width"] = pp["width"]; sec = z["beam_sec"]
        o["steel_kg_m2"] = meta["steel_kg_m2"]; o["steel_kg_m2_recalc"] = steel / (span * pp["width"])
    else:
        o["deck_width"] = width; o["steel_kg_m2_recalc"] = steel / (span * width); sec = None
    if fam == "girder":
        g = broles == "girder"; sup = np.flatnonzero(b.bc_mask_dof.numpy()[:, 2] > 0.5); xs_sup = np.unique(np.round(P[sup, 0], 3))
        ys = np.unique(np.round(P[:, 1], 3)); xs = np.unique(np.round(P[:, 0], 3))
        o.update(n_spans=len(xs_sup) - 1, n_g=len(ys), n_x=len(xs) - 1, line_spacing=float(np.ptp(P[:, 1]) / max(len(ys) - 1, 1)))
        o["span_i"] = span / o["n_spans"]; ry = np.sqrt(Iy[g] / A_[g]); rz = np.sqrt(Iz[g] / A_[g])
        o.update(main_A=float(np.median(A_[g])), main_eqdepth=float(np.median(np.sqrt(12 * Iy[g] / A_[g]))), Iz_over_Iy=float(np.median(Iz[g] / Iy[g])),
                 elem_over_ry=float(np.median(L[g] / ry)), span_i_over_ry=float(o["span_i"] / np.median(ry)), lb_over_rz=float(np.median(L[g] / rz)))
        o["eqdepth_over_span_i"] = o["main_eqdepth"] / o["span_i"]
        if sec is not None: o["h_over_span_i"] = float(np.median(sec[g, 0])) / o["span_i"]; o["main_h"] = float(np.median(sec[g, 0]))
        cr = broles != "girder"; o["cross_over_main_Iy"] = float(np.median(Iy[cr]) / np.median(Iy[g]))
    else:
        ct = broles == "chord_top"; po = np.isin(broles, ("post", "end_post")); depth = float(np.ptp(P[:, 2]))
        o.update(depth=depth, depth_over_span=depth / span, n_panels=int(ct.sum() // 2), width_over_span=o["deck_width"] / span,
                 through=bool((broles == "strut").any() or (broles == "portal").any()))
        ry = np.sqrt(Iy[ct] / A_[ct]); rz = np.sqrt(Iz[ct] / A_[ct])
        o.update(main_A=float(np.median(A_[ct])), main_eqdepth=float(np.median(np.sqrt(12 * Iy[ct] / A_[ct]))), Iz_over_Iy=float(np.median(Iz[ct] / Iy[ct])),
                 panel_over_ry=float(np.median(L[ct] / ry)), panel_over_rz=float(np.median(L[ct] / rz)),
                 post_Iz_over_chord_Iy=float(np.median(Iz[po]) / np.median(Iy[ct])))
        o["eqdepth_over_depth"] = o["main_eqdepth"] / depth; o["panel_over_depth"] = float(np.median(L[ct])) / depth
        if sec is not None: o["chord_h_over_depth"] = float(np.median(sec[ct, 0])) / depth
    return o


def run(job):
    fam, st, k = job; tag = f"{fam}_{st}_{k}"; out = f"{RAW}/{tag}.pkl"
    if os.path.exists(out): return tag
    f = files(fam, st)[k]; t0 = time.time(); z = np.load(f); b = C.load(f); new = st.startswith("new")
    res = dict(file=f, fam=fam, set=st, k=k)
    tN, qb = C.fe(b); tN, qb = tN.numpy(), qb.numpy()
    res["lab_err_N"] = float(np.abs(tN - b.tN.numpy()).max() / max(np.abs(b.tN.numpy()).max(), 1e-30)) if len(tN) else 0.0
    sc = np.abs(b.qb.numpy()).max(0); sc[sc == 0] = 1; res["lab_err_qb"] = float((np.abs(qb - b.qb.numpy()) / sc).max())
    fr = C.BL.free_dofs(b); Km = C.BL.assemble(b)[fr][:, fr].toarray(); dd = 1 / np.sqrt(np.abs(np.diag(Km)))
    ev = np.linalg.eigvalsh(Km * dd[:, None] * dd[None]); res["ke_ev"] = (ev[:4] / ev[-1]).tolist(); res["n_null"] = int((ev < 1e-9 * ev[-1]).sum())
    P = b.pos.numpy(); bi = b.beam_index.numpy(); nb = bi.shape[1]
    if new:
        M = mod(fam); broles = np.array([ (M.BEAM_ROLES + M.TRUSS_ROLES)[i] for i in z["gv20_beam_role"]])
        main_b = z["gv20_main_beam"].astype(bool); meta = json.loads(str(z["gv20_meta"])); res["meta"] = meta; res["seed"] = meta["seed"]
    else:
        broles = roles_old(fam, P, bi); main_b = np.isin(broles, ("girder", "chord_top", "chord_bot", "post"))
    res["geom"] = geom(fam, b, z, new, broles); res["broles"] = broles
    Aa, Iy, Iz, tA = (getattr(b, x).numpy() for x in ("beam_A", "beam_Iy", "beam_Iz", "member_A")); Mt = len(tA)
    dk = LC.Deck(P, b.bc_mask_dof.numpy()); ld = np.flatnonzero(dk.loadable); P_ref = LC.check_original(dk, b.load_vec.numpy())
    rs = np.random.default_rng([k, 1, 0 if st.endswith("homog") else 1, 2027])
    if new: fz, kinds, _ = VL.cases(dk, P_ref[0], z, rs)
    else: fz, kinds, _ = BM.cases(dk, P_ref[0], fam, rs)
    Fall = np.vstack([np.array(fz), b.load_vec.numpy()[:, 2][None]]); Acoef = -Fall[:, ld]; kinds = np.array(list(kinds) + ["single"])
    H = C.fe_unit(b, ld); fu = D11.util_w(b); QL = Acoef @ H                     # (K, Mt + 6 nb) q order [trusses, beams]
    mainmask = np.r_[main_b, np.zeros(Mt, bool)]                                   # util order [beams, trusses]
    res["P_ref"] = P_ref; res["n_lines"] = len(dk.lines); res["n_ld"] = len(ld)
    cs = dict(kinds=kinds, P_tot=Acoef.sum(1), u_code_live=fu(QL).max(1), u_code_live_main=fu(QL)[:, mainmask].max(1))
    if new:
        Wy, Wz = z["beam_Wy"].astype(float), z["beam_Wz"].astype(float)
        def ut(Q): return F.util_true(Q[:, Mt:].reshape(len(Q), -1, 6), Q[:, :Mt], Aa, Wy, Wz, tA)
        fe1 = K1.fe_of(b, 1); dead = VL.dead(z); dc = z["dead_dc_vec"][:, 2].astype(float); dw = z["dead_dw_vec"][:, 2].astype(float)
        Ud = fe1.solve(G.zvec(fe1, np.vstack([dead, dc, dw]))); fld, Ntd = fe1.forces(Ud); qd = fe1.basic_orig(fld)
        qv = [np.concatenate([Ntd[i], qd[i].reshape(-1)]) for i in range(3)]
        res["dead_label_err"] = float(np.abs(qd[0] - z["dead_beam_basic"].astype(float)).max() / np.abs(z["dead_beam_basic"]).max())
        res["stored_util_check"] = float(np.abs(z["util_true"] - ut(np.concatenate([b.tN.numpy(), b.qb.numpy().reshape(-1)])[None])[0]).max())
        U_l, U_dl = ut(QL), ut(QL + qv[0][None]); U_f = ut(G.G_LL * QL + G.G_DC * qv[1][None] + G.G_DW * qv[2][None])
        cs.update(P_des=float(z["arch2_P_des"]), u_true_live=U_l.max(1), u_true_live_main=U_l[:, mainmask].max(1),
                  u_true_dl=U_dl.max(1), u_true_dl_main=U_dl[:, mainmask].max(1), u_code_dl_main=fu(QL + qv[0][None])[:, mainmask].max(1),
                  u_true_fact=U_f.max(1), u_true_fact_main=U_f[:, mainmask].max(1),
                  u_true_dead_main=float(ut(qv[0][None])[:, mainmask].max()), u_code_dead_main=float(fu(qv[0][None])[:, mainmask].max()),
                  gov_main=(U_dl.argmax(1) < nb) & main_b[np.minimum(U_dl.argmax(1), nb - 1)])
        # with the own-span correction (service: dead comps 0-2 at 1.0; live comp 3 excluded: tied to the design live load)
        Mc = z["beam_Mcorr"].astype(float); dM = np.abs(Mc[:, 0] + Mc[:, 1] + Mc[:, 2]).max(1)
        Uc = U_dl.copy(); Uc[:, :nb] += dM[None] / (G.FY * Wy)
        cs.update(u_true_dl_corr=Uc.max(1), gov_main_corr=(Uc.argmax(1) < nb) & main_b[np.minimum(Uc.argmax(1), nb - 1)],
                  u_transverse_dl=U_dl[:, :nb][:, ~main_b].max(1) if (~main_b).any() else np.zeros(len(QL)),
                  u_transverse_dl_corr=Uc[:, :nb][:, ~main_b].max(1) if (~main_b).any() else np.zeros(len(QL)))
        # u_code / u_true at the stored case per role
        r = z["util_code"].astype(float)[:nb] / np.maximum(z["util_true"].astype(float)[:nb], 1e-12)
        res["ucode_over_utrue_role"] = {ro: float(np.median(r[broles == ro])) for ro in sorted(set(broles))}
        gi = int(np.argmax(U_dl.max(0))); res["ucode_over_utrue_gov_dl"] = float(fu(QL + qv[0][None]).max() / U_dl.max())
    res["cases"] = cs
    if fam == "vierendeel":
        if new: fe = K1.fe_of(b, NSUB)
        else:                                       # old stored supports leave the vertical-axis rotation mechanism (stab18):
            bc = b.bc_mask_dof.numpy().copy()       # add the x restraint at the (x0, y > 0) bearing (stab18 variant B; no work under vertical loads)
            s0 = np.flatnonzero((bc[:, 2] > 0.5) & (np.abs(P[:, 0] - P[:, 0].min()) < 1e-6) & (P[:, 1] > 0)); bc[s0, 0] = 1.0
            g_ = lambda kk: getattr(b, kk).numpy(); mi_ = b.member_index.numpy()
            fe = F.FE(P, [(int(bi[0, e]), int(bi[1, e]), g_("beam_A")[e], g_("beam_E")[e], g_("beam_G")[e], g_("beam_J")[e], g_("beam_Iy")[e], g_("beam_Iz")[e])
                          for e in range(nb)], [(int(mi_[0, t]), int(mi_[1, t]), tA[t], g_("member_E")[t]) for t in range(Mt)], bc, NSUB)
        rows = [("case", i) for i in range(len(Acoef))]
        if new:
            M = mod(fam); p, top = M._geometry(meta["seed"]); ldd = M.design_loads(p, top)
            assert np.allclose(top["P"], P, atol=1e-3)
            uls = G.G_DC * dc[None] + G.G_DW * dw[None] + G.G_LL * ldd["Q"]
            rows += [("dcase", i) for i in range(len(Acoef))] + [("uls", c) for c in range(4)] + [("dead", 0)]
        FZ = []
        for kind, i in rows:
            v = np.zeros(fe.n0)
            if kind in ("case", "dcase"): v[ld] = -Acoef[i]
            if kind == "dcase": v = v + dead
            if kind == "uls": v = uls[i]
            if kind == "dead": v = dead.copy()
            FZ.append(v)
        U = fe.solve(G.zvec(fe, np.array(FZ))); Nb, Nt = fe.axial_elements(U); lam = np.zeros(len(rows)); typ = []
        if new:                                     # floor beams deck-braced (generator convention); unbraced value kept for ULS
            import gv20_vier_L as V; Nb_all = Nb.copy(); Nb = V.deck_braced(dict(broles=list(broles)), fe, Nb)
        for r_, (kind, i) in enumerate(rows):
            l, Phi = fe.buckle(Nb[r_], Nt[r_], k=1, vecs=True); lam[r_] = l[0]; typ.append(fe.classify(Phi[:, 0])["type"])
        if new:
            lam_ub = [float(fe.buckle(Nb_all[r_], Nt[r_], k=1)[0][0]) for r_, (kind, i) in enumerate(rows) if kind == "uls"]
        sel = lambda kd: [r_ for r_, (kind, _i) in enumerate(rows) if kind == kd]
        res["buck"] = dict(lam_case=lam[sel("case")], type_case=[typ[r_] for r_ in sel("case")])
        if new:
            res["buck"].update(lam_dcase=lam[sel("dcase")], lam_uls=lam[sel("uls")], type_uls=[typ[r_] for r_ in sel("uls")],
                               lam_dead=float(lam[sel("dead")[0]]), alpha_gen=meta["alpha"], lam_uls_unbraced_floor=lam_ub)
    res["time"] = time.time() - t0
    os.makedirs(RAW, exist_ok=True); pickle.dump(res, open(out + ".tmp", "wb")); os.replace(out + ".tmp", out)
    print(tag, f"lab {res['lab_err_qb']:.1e} null {res['n_null']} ulive {cs['u_code_live'].max():.2f}",
          (f"udl {cs['u_true_dl_main'].max():.2f}" if new else ""), (f"lam {res['buck']['lam_case'].min():.1f}" if fam == "vierendeel" else ""),
          f"{res['time']:.0f}s", flush=True)
    return tag


if __name__ == "__main__":
    C.set_threads(1); npr = int(sys.argv[2]) if len(sys.argv) > 2 else 5; n = int(sys.argv[3]) if len(sys.argv) > 3 else 100
    sets = sys.argv[4].split(",") if len(sys.argv) > 4 else ["old_homog", "old_het", "new_homog", "new_het"]
    jobs = [(FAM, s, k) for k in range(n) for s in sets if k < len(files(FAM, s))]
    if npr <= 1:
        for j in jobs: run(j)
    else:
        with Pool(npr) as P:
            for _ in P.imap_unordered(run, jobs): pass
