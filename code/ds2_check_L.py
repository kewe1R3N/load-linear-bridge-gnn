"""ds2 per-structure checks, identical definitions for arch / girder / vierendeel, OLD development structures
(/home/kewei/FEA/sprint_x_<fam>{,_het}/truss_test_audit[0:100], read-only) and the ds2 pilot. -> pilot_L/ds2/raw/<fam>_<set>_<k>.pkl
Sets: old_homog, old_het, and per ds2 data set <tag>_homog / <tag>_het (arch: arch; girder: uni, zone; vierendeel: vier).
Items (gv20_check_L / arch19v2_check_L definitions):
 - label reproduction by the existing loader FE (real_force_L.fe via diag10_common_L); ds2 dead labels likewise;
 - mechanism: smallest eigenvalues of the diagonally scaled free-dof stiffness (stored supports);
 - geometry / sections / slenderness / steel (77 kN/m3 x (1 + kappa), same formula old and new) / graph size;
 - dataset cases: 51 = 20 patch sweeps + 20 two-axle sweeps + 10 random + stored; OLD build_multiload_L.cases (family
   P_RANGE), NEW ds2_loads_L.cases (design-tied); u_code (real_force_L.util formula) and, NEW, u_true (W_el): live, dead,
   dead + live (service), 1.25 DC + 1.5 DW + 1.75 case; main members (ds2_main_*; OLD: chords / posts, girders, ribs / ties /
   hangers by geometry); share governed by main members with and without the dead own-span correction (ds2_Mcorr 0-2);
 - NEW: HL-93 evaluation cases (ds2_hl93eval_L): max main u_true at service and Strength I;
 - arch and vierendeel: linearised buckling (stab18 matrices, n_sub 4) for every case alone, NEW also dead + case, the four
   Strength I stability arrangements of the generator and dead alone (vierendeel floor beams deck-braced as in the generator;
   unbraced value also); OLD supports + one x restraint (stab18 variant B).
usage: ds2_check_L.py fam [nproc=5] [n=100] [sets=comma list]
"""
import glob, json, os, pickle, sys, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import diag10_common_L as C
import diag11_common_L as D11
import loadcases_L as LC
import build_multiload_L as BM
import arch19_fe_L as F
import arch19_check_L as K1
import gv20_common_L as G
import ds2_common_L as D
import ds2_loads_L as DL

Y2R = C.Y2R; RAW = f"{Y2R}/pilot_L/ds2/raw"; NSUB = 4
FAM = sys.argv[1] if len(sys.argv) > 1 else "girder"
NEWSETS = {"arch": {"arch": "ds2_arch"}, "girder": {"uni": "ds2_girder_uni", "zone": "ds2_girder_zone"}, "vierendeel": {"vier": "ds2_vier"}}


def all_sets(fam):
    return ["old_homog", "old_het"] + [f"{t}_{v}" for t in NEWSETS[fam] for v in ("homog", "het")]


def files(fam, st):
    if st.startswith("old"):
        return sorted(glob.glob(f"/home/kewei/FEA/sprint_x_{fam}{'_het' if st == 'old_het' else ''}/truss_test_audit/*.npz"))[:100]
    t, v = st.rsplit("_", 1)
    return sorted(glob.glob(f"{Y2R}/pilot_L/ds2/data/{NEWSETS[fam][t]}{'_het' if v == 'het' else ''}/pilot/*.npz"))


def roles_old(fam, P, bi, mi):
    d = P[bi[1]] - P[bi[0]]; L = np.linalg.norm(d, axis=1); zmin = np.minimum(P[bi[0], 2], P[bi[1], 2]); zmax = np.maximum(P[bi[0], 2], P[bi[1], 2])
    td = P[mi[1]] - P[mi[0]]; tL = np.linalg.norm(td, axis=1)
    if fam == "girder":
        br = np.where(np.abs(d[:, 0]) > 0.99 * L, "girder", "gcross"); tr = np.full(mi.shape[1], "lat_brace")
    elif fam == "vierendeel":
        br = np.where(np.abs(d[:, 0]) > 0.99 * L, np.where(zmin > 1e-6, "chord_top", "chord_bot"),
                      np.where(np.abs(d[:, 2]) > 0.99 * L, "post", np.where(zmin > 1e-6, "strut", "vcross"))); tr = np.full(mi.shape[1], "brace_bot")
    else:
        br = np.where(np.abs(d[:, 1]) > 0.99 * L, np.where(zmin > 1e-6, "rib_strut", "cross"), np.where(zmax > 1e-6, "rib", "tie"))
        tr = np.where(np.abs(td[:, 2]) > 0.99 * tL, "hanger", "rib_brace")
    return br, tr


def geom(fam, b, z, new, br, tr):
    P = b.pos.numpy(); bi = b.beam_index.numpy(); A_ = b.beam_A.numpy(); Iy = b.beam_Iy.numpy(); Iz = b.beam_Iz.numpy(); J = b.beam_J.numpy()
    tA = b.member_A.numpy(); mi = b.member_index.numpy()
    d = P[bi[1]] - P[bi[0]]; L = np.linalg.norm(d, axis=1); span = float(np.ptp(P[:, 0])); width = float(np.ptp(P[:, 1]))
    tL = np.linalg.norm(P[mi[1]] - P[mi[0]], axis=1)
    steel = (G.RHO_STEEL * (A_ * L).sum() * (1 + G.KAPPA_B) + G.RHO_STEEL * (tA * tL).sum() * (1 + G.KAPPA_T)) / 9.81
    o = dict(span=span, n_nodes=len(P), n_beams=int(bi.shape[1]), n_truss=int(mi.shape[1]), J_over_I=float(np.median(J / np.maximum(Iy, Iz))))
    sec = z["beam_sec"] if new else None
    o["deck_width"] = json.loads(str(z["ds2_meta"]))["params"]["width"] if new else width
    o["steel_kg_m2"] = steel / (span * o["deck_width"])
    if fam == "girder":
        g = br == "girder"; sup = np.flatnonzero(b.bc_mask_dof.numpy()[:, 2] > 0.5); xs_sup = np.unique(np.round(P[sup, 0], 3))
        ys = np.unique(np.round(P[:, 1], 3)); xs = np.unique(np.round(P[:, 0], 3))
        o.update(n_spans=len(xs_sup) - 1, n_g=len(ys), n_x=len(xs) - 1, line_spacing=float(np.ptp(P[:, 1]) / max(len(ys) - 1, 1)))
        o["span_i"] = span / o["n_spans"]; ry = np.sqrt(Iy[g] / A_[g]); rz = np.sqrt(Iz[g] / A_[g])
        o.update(main_eqdepth_over_span_i=float(np.median(np.sqrt(12 * Iy[g] / A_[g]))) / o["span_i"], Iz_over_Iy=float(np.median(Iz[g] / Iy[g])),
                 span_i_over_ry=float(o["span_i"] / np.median(ry)), lb_over_rz=float(np.median(L[g] / rz)))
        if sec is not None: o["h_over_span_i"] = float(np.median(sec[g, 0])) / o["span_i"]
        o["girder_steel_share"] = float((A_[g] * L[g]).sum() / ((A_ * L).sum() + (tA * tL).sum()))
    elif fam == "vierendeel":
        ct = br == "chord_top"; po = np.isin(br, ("post", "end_post")); depth = float(np.ptp(P[:, 2]))
        o.update(depth=depth, depth_over_span=depth / span, n_panels=int(ct.sum() // 2), width_over_span=o["deck_width"] / span,
                 through=bool(np.isin(br, ("strut", "vportal")).any()))
        ry = np.sqrt(Iy[ct] / A_[ct])
        o.update(main_eqdepth_over_depth=float(np.median(np.sqrt(12 * Iy[ct] / A_[ct]))) / depth, Iz_over_Iy=float(np.median(Iz[ct] / Iy[ct])),
                 panel_over_ry=float(np.median(L[ct] / ry)), panel_over_depth=float(np.median(L[ct])) / depth)
        if sec is not None: o["chord_h_over_depth"] = float(np.median(sec[ct, 0])) / depth
    else:
        rib = br == "rib"; tie = br == "tie"; ry = np.sqrt(Iy[rib] / A_[rib])
        o.update(rise_over_span=float(P[:, 2].max()) / span, n_panels=int(tie.sum() // 2), spacing_over_span=o["deck_width"] / span,
                 rib_eqdepth_over_span=float(np.median(np.sqrt(12 * Iy[rib] / A_[rib]))) / span, panel_over_ry=float(np.median(L[rib] / ry)),
                 rib_arc_over_ry=float(L[rib].sum() / 2 / np.median(ry)), Iz_over_Iy=float(np.median(Iz[rib] / Iy[rib])),
                 hanger_A_over_rib=float(np.median(tA[tr == "hanger"]) / np.median(A_[rib])) if (tr == "hanger").any() else np.nan)
        if sec is not None: o["rib_h_over_span"] = float(np.median(sec[rib, 0])) / span; o["tie_h_over_span"] = float(np.median(sec[tie, 0])) / span
    return o


def run(job):
    fam, st, k = job; tag = f"{fam}_{st}_{k}"; out = f"{RAW}/{tag}.pkl"
    if os.path.exists(out): return tag
    f = files(fam, st)[k]; t0 = time.time(); z = np.load(f); b = C.load(f); new = not st.startswith("old")
    res = dict(file=f, fam=fam, set=st, k=k)
    tN, qb = C.fe(b); tN, qb = tN.numpy(), qb.numpy()
    res["lab_err_N"] = float(np.abs(tN - b.tN.numpy()).max() / max(np.abs(b.tN.numpy()).max(), 1e-30)) if len(tN) else 0.0
    sc = np.abs(b.qb.numpy()).max(0); sc[sc == 0] = 1; res["lab_err_qb"] = float((np.abs(qb - b.qb.numpy()) / sc).max())
    fr = C.BL.free_dofs(b); Km = C.BL.assemble(b)[fr][:, fr].toarray(); dd = 1 / np.sqrt(np.abs(np.diag(Km)))
    ev = np.linalg.eigvalsh(Km * dd[:, None] * dd[None]); res["ke_ev"] = (ev[:4] / ev[-1]).tolist(); res["n_null"] = int((ev < 1e-9 * ev[-1]).sum())
    P = b.pos.numpy(); bi = b.beam_index.numpy(); mi = b.member_index.numpy(); nb = bi.shape[1]
    if new:
        br = np.array([D.ROLES[i] for i in z["ds2_beam_role"]]); tr = np.array([D.ROLES[i] for i in z["ds2_member_role"]])
        main_b = z["ds2_main_beam"].astype(bool); main_t = z["ds2_main_member"].astype(bool); meta = json.loads(str(z["ds2_meta"])); res["meta"] = meta; res["seed"] = meta["seed"]
    else:
        br, tr = roles_old(fam, P, bi, mi); main_b = np.isin(br, D.MAIN[fam]); main_t = np.isin(tr, D.MAIN[fam])
    res["geom"] = geom(fam, b, z, new, br, tr); res["broles"] = br
    Aa, Iy, Iz, tA = (getattr(b, x).numpy() for x in ("beam_A", "beam_Iy", "beam_Iz", "member_A")); Mt = len(tA)
    dk = LC.Deck(P, b.bc_mask_dof.numpy()); ld = np.flatnonzero(dk.loadable); P_ref = LC.check_original(dk, b.load_vec.numpy())
    rs = np.random.default_rng([k, 1, 0 if st.endswith("homog") else 1, 2027])
    fz, kinds, _ = (DL.cases(dk, P_ref[0], z, rs) if new else BM.cases(dk, P_ref[0], fam, rs))
    Fall = np.vstack([np.array(fz), b.load_vec.numpy()[:, 2][None]]); Acoef = -Fall[:, ld]; kinds = np.array(list(kinds) + ["single"])
    H = C.fe_unit(b, ld); fu = D11.util_w(b); QL = Acoef @ H                          # q order [trusses, beams]
    mainmask = np.r_[main_b, main_t]                                                  # util order [beams, trusses]
    res["n_lines"] = len(dk.lines); res["n_ld"] = len(ld)
    cs = dict(kinds=kinds, P_tot=Acoef.sum(1), u_code_live=fu(QL).max(1), u_code_live_main=fu(QL)[:, mainmask].max(1))
    if new:
        Wy, Wz = z["beam_Wy"].astype(float), z["beam_Wz"].astype(float)
        def ut(Q): return F.util_true(Q[:, Mt:].reshape(len(Q), -1, 6), Q[:, :Mt], Aa, Wy, Wz, tA)
        fe1 = K1.fe_of(b, 1); dead = DL.dead(z); dc, dw = DL.dead_parts(z)
        Ud = fe1.solve(G.zvec(fe1, np.vstack([dead, dc, dw]))); fld, Ntd = fe1.forces(Ud); qd = fe1.basic_orig(fld)
        qv = [np.concatenate([Ntd[i], qd[i].reshape(-1)]) for i in range(3)]
        res["dead_label_err"] = float(np.abs(qd[0] - z["ds2_dead_beam_basic"].astype(float)).max() / np.abs(z["ds2_dead_beam_basic"]).max())
        res["stored_util_check"] = float(np.abs(z["ds2_util_true"] - ut(np.concatenate([b.tN.numpy(), b.qb.numpy().reshape(-1)])[None])[0]).max())
        U_l, U_dl = ut(QL), ut(QL + qv[0][None]); U_f = ut(G.G_LL * QL + G.G_DC * qv[1][None] + G.G_DW * qv[2][None])
        cs.update(P_des=float(z["ds2_P_des"]), u_true_live_main=U_l[:, mainmask].max(1), u_true_dl_main=U_dl[:, mainmask].max(1),
                  u_true_dl=U_dl.max(1), u_code_dl_main=fu(QL + qv[0][None])[:, mainmask].max(1), u_true_fact_main=U_f[:, mainmask].max(1),
                  u_true_dead_main=float(ut(qv[0][None])[:, mainmask].max()), gov_main=mainmask[U_dl.argmax(1)])
        Mc = z["ds2_Mcorr"].astype(float); dM = np.abs(Mc[:, 0] + Mc[:, 1] + Mc[:, 2]).max(1)
        Uc = U_dl.copy(); Uc[:, :nb] += dM[None] / (G.FY * Wy); tb = ~main_b
        cs.update(gov_main_corr=mainmask[Uc.argmax(1)], u_transverse_dl=U_dl[:, :nb][:, tb].max(1) if tb.any() else np.zeros(len(QL)),
                  u_transverse_dl_corr=Uc[:, :nb][:, tb].max(1) if tb.any() else np.zeros(len(QL)))
        r = z["ds2_util_code"].astype(float)[:nb] / np.maximum(z["ds2_util_true"].astype(float)[:nb], 1e-12)
        res["ucode_over_utrue_role"] = {ro: float(np.median(r[br == ro])) for ro in sorted(set(br))}
        res["ucode_over_utrue_gov_dl"] = float(fu(QL + qv[0][None])[:, mainmask].max() / U_dl[:, mainmask].max())
        import ds2_hl93eval_L as HE
        ec = HE.cases(f, K=12); Fe = np.array([np.r_[[c_["fz_service"]], [c_["fz_strength"]]] for c_ in ec]).reshape(-1, len(P))
        Ue = fe1.solve(G.zvec(fe1, Fe)); fle, Nte = fe1.forces(Ue); qe = fe1.basic_orig(fle)
        Qe = np.concatenate([Nte, qe.reshape(len(qe), -1)], 1); ue = ut(Qe)[:, mainmask].max(1)
        res["hl93"] = dict(n=len(ec), u_service_main=float(ue[0::2].max()), u_strength_main=float(ue[1::2].max()),
                           u_code_strength_main=float(fu(Qe[1::2])[:, mainmask].max()), kinds=[c_["kind"] for c_ in ec])
    res["cases"] = cs
    if fam in ("vierendeel", "arch"):
        if new: fe = K1.fe_of(b, NSUB)
        else:
            bc = b.bc_mask_dof.numpy().copy()
            s0 = np.flatnonzero((bc[:, 2] > 0.5) & (np.abs(P[:, 0] - P[:, 0].min()) < 1e-6) & (P[:, 1] > 0)); bc[s0, 0] = 1.0
            g_ = lambda kk: getattr(b, kk).numpy()
            fe = F.FE(P, [(int(bi[0, e]), int(bi[1, e]), g_("beam_A")[e], g_("beam_E")[e], g_("beam_G")[e], g_("beam_J")[e], g_("beam_Iy")[e], g_("beam_Iz")[e])
                          for e in range(nb)], [(int(mi[0, t]), int(mi[1, t]), tA[t], g_("member_E")[t]) for t in range(Mt)], bc, NSUB)
        rows = [("case", i) for i in range(len(Acoef))]
        if new:
            if fam == "vierendeel":
                import gv20_vier_L as M
                p, top = M._geometry(meta["seed"]); ldd = M.design_loads(p, top); LL = ldd["Q"]
            else:
                import ds2_arch_L as M, arch19_gen_L as A
                p, top = A._geometry(meta["seed"]); ldd = M.design_loads(p, top); LL = ldd["LL"]
            assert np.allclose(top["P"], P, atol=1e-3)
            uls = G.G_DC * dc[None] + G.G_DW * dw[None] + G.G_LL * LL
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
        Nb_all = Nb.copy()
        if new and fam == "vierendeel":
            import gv20_vier_L as V; Nb = V.deck_braced(dict(broles=[{"vcross": "cross", "vend_cross": "end_cross"}.get(r, r) for r in br]), fe, Nb)
        for r_, (kind, i) in enumerate(rows):
            l, Phi = fe.buckle(Nb[r_], Nt[r_], k=1, vecs=True); lam[r_] = l[0]; typ.append(fe.classify(Phi[:, 0])["type"])
        sel = lambda kd: [r_ for r_, (kind, _i) in enumerate(rows) if kind == kd]
        res["buck"] = dict(lam_case=lam[sel("case")], type_case=[typ[r_] for r_ in sel("case")])
        if new:
            res["buck"].update(lam_dcase=lam[sel("dcase")], lam_uls=lam[sel("uls")], type_uls=[typ[r_] for r_ in sel("uls")], lam_dead=float(lam[sel("dead")[0]]),
                               alpha_gen=meta["alpha"])
            if fam == "vierendeel": res["buck"]["lam_uls_unbraced_floor"] = [float(fe.buckle(Nb_all[r_], Nt[r_], k=1)[0][0]) for r_ in sel("uls")]
    res["time"] = time.time() - t0
    os.makedirs(RAW, exist_ok=True); pickle.dump(res, open(out + ".tmp", "wb")); os.replace(out + ".tmp", out)
    print(tag, f"lab {res['lab_err_qb']:.1e} null {res['n_null']} ulive {cs['u_code_live'].max():.2f}",
          (f"udl {cs['u_true_dl_main'].max():.2f} hl93 {res['hl93']['u_strength_main']:.2f}" if new else ""),
          (f"lam {res['buck']['lam_case'].min():.1f}" if "buck" in res else ""), f"{res['time']:.0f}s", flush=True)
    return tag


if __name__ == "__main__":
    C.set_threads(1); npr = int(sys.argv[2]) if len(sys.argv) > 2 else 5; n = int(sys.argv[3]) if len(sys.argv) > 3 else 100
    sets = sys.argv[4].split(",") if len(sys.argv) > 4 else all_sets(FAM)
    jobs = [(FAM, s, k) for k in range(n) for s in sets if k < len(files(FAM, s))]
    if npr <= 1:
        for j in jobs: run(j)
    else:
        with Pool(npr) as P:
            for _ in P.imap_unordered(run, jobs): pass
