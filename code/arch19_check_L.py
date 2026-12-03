"""arch19 per-structure checks on the pilot (FE only, CPU). -> pilot_L/arch19/raw/<variant>_<k>.pkl
Each pilot file is read through the EXISTING loader (real_force_L.load via diag10_common_L, float64 from the stored float32).
  1. label reproduction: the loader's own FE (baselines_L.assemble + models_L.element_forces = real_force_L.fe) vs stored
     OpenSees labels (member_N, beam_basic);
  2. mechanism: smallest eigenvalues of the diagonally scaled free-dof stiffness matrix (stored supports, no extra restraint);
  3. geometry / section / slenderness statistics (stab18 definitions where they exist);
  4. dataset load cases = build_multiload_L.cases (20 patch sweeps + 20 two-axle sweeps + 10 random) with P_ref fitted from
     the stored load (seed rule of the development sets: [k, 1, 0|1, 2027]) + the stored pattern ('single') = 51 cases,
     BASE state (no I x2 edit); linear utilisation u_lin (real_force_L.util) from exact unit responses;
  5. linearised buckling (stab18 M1 element matrices, beams split in n_sub = 4, stored supports - no mechanism):
       every dataset case alone (lambda = SF of that case), every dataset case on top of the unfactored dead load
       (lambda multiplies dead + case), patterns a / b1 / b2 (stab18 definitions; u_cr = lambda * u_lin), and the four ULS
       design arrangements of the generator (alpha_cr at n_sub 4, to check the generator's n_sub 2 value).
usage: arch19_check_L.py [nproc=5] [n=100]
"""
import glob, json, os, pickle, sys, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import diag10_common_L as C
import diag11_common_L as D11
import loadcases_L as LC
import arch19_fe_L as F
import arch19_gen_L as A

Y2R = C.Y2R; DATA = f"{Y2R}/pilot_L/arch19/data"; RAW = f"{Y2R}/pilot_L/arch19/raw"; NSUB = 4


def files(variant):
    d = "sprint_x_arch2" if variant == "homog" else "sprint_x_arch2_het"
    return sorted(glob.glob(f"{DATA}/{d}/pilot/*.npz"))


def fe_of(b, n_sub):
    bi, mi = b.beam_index.numpy(), b.member_index.numpy(); g = lambda k: getattr(b, k).numpy()
    beams = [(int(bi[0, e]), int(bi[1, e]), g("beam_A")[e], g("beam_E")[e], g("beam_G")[e], g("beam_J")[e], g("beam_Iy")[e], g("beam_Iz")[e])
             for e in range(bi.shape[1])]
    trs = [(int(mi[0, t]), int(mi[1, t]), g("member_A")[t], g("member_E")[t]) for t in range(mi.shape[1])]
    return F.FE(b.pos.numpy(), beams, trs, b.bc_mask_dof.numpy(), n_sub)


def patterns(P, ld):
    """stab18_run_L.patterns (copied definition)."""
    p = P[ld]; x = p[:, 0]; x0, x1 = P[:, 0].min(), P[:, 0].max(); xm = 0.5 * (x0 + x1); tol = 1e-6 * (x1 - x0)
    half = np.where(x < xm - tol, 1.0, np.where(x > xm + tol, 0.0, 0.5)); ylo = p[:, 1] < 0.5 * (P[:, 1].min() + P[:, 1].max())
    n = len(ld); D = 0.55 * np.ones(n)
    return dict(a=np.ones(n), b1=D + 0.45 * half, b2=D + 0.45 * ylo)


def geom(b, z, meta):
    P = b.pos.numpy(); bi = b.beam_index.numpy(); A_ = b.beam_A.numpy(); Iy = b.beam_Iy.numpy(); Iz = b.beam_Iz.numpy(); J = b.beam_J.numpy()
    role = z["arch2_beam_role"]; trole = z["arch2_member_role"]; sec = z["beam_sec"]
    R = {r: i for i, r in enumerate(A.BEAM_ROLES + A.TRUSS_ROLES)}
    d = P[bi[1]] - P[bi[0]]; L = np.linalg.norm(d, axis=1); span = float(np.ptp(P[:, 0]))
    rib = role == R["rib"]; tie = role == R["tie"]
    ry, rz = np.sqrt(Iy / A_), np.sqrt(Iz / A_)
    mA = b.member_A.numpy()
    out = dict(span=span, rise=float(P[:, 2].max()), n_panels=int(rib.sum() // 2), width=float(np.ptp(P[:, 1])), n_nodes=len(P),
               n_beams=int(bi.shape[1]), n_truss=int(b.member_index.shape[1]), L_panel=float(np.median(L[rib])),
               rib_arc=float(L[rib].sum() / 2), rib_depth=float(np.median(np.sqrt(12 * Iy[rib] / A_[rib]))),
               rib_h=float(np.median(sec[rib, 0])), rib_b=float(np.median(sec[rib, 1])), tie_h=float(np.median(sec[tie, 0])),
               rib_r=float(np.median(ry[rib])), rib_rz=float(np.median(rz[rib])), tie_r=float(np.median(ry[tie])),
               slend_panel=float(np.median(L[rib] / ry[rib])), slend_panel_z=float(np.median(L[rib] / rz[rib])),
               slend_arc=float(L[rib].sum() / 2 / np.median(ry[rib])), rib_A=float(np.median(A_[rib])),
               J_over_I=float(np.median(J / np.maximum(Iy, Iz))), Iz_over_Iy_rib=float(np.median(Iz[rib] / Iy[rib])),
               r_over_h_rib=float(np.median(ry[rib] / sec[rib, 0])),
               hanger_A_over_rib=float(np.median(mA[trole == R["hanger"]]) / np.median(A_[rib])),
               hanger=meta["params"]["hanger"], n_braced=meta["n_braced"], steel_kg_m2=meta["steel_kg_m2"])
    out["depth_over_span"] = out["rib_h"] / span; out["eqdepth_over_span"] = out["rib_depth"] / span
    out["spacing_over_span"] = out["width"] / span; out["rise_over_span"] = out["rise"] / span
    out["tie_h_over_span"] = out["tie_h"] / span
    return out


def run(job):
    variant, k = job; f = files(variant)[k]; tag = f"{variant}_{k}"; out = f"{RAW}/{tag}.pkl"
    if os.path.exists(out): return tag
    t0 = time.time(); z = np.load(f); meta = json.loads(str(z["arch2_meta"]))
    b = C.load(f); res = dict(file=f, variant=variant, k=k, seed=meta["seed"], meta=meta)
    # 1. label reproduction through the loader's FE
    tN, qb = C.fe(b); tN, qb = tN.numpy(), qb.numpy()
    res["lab_err_N"] = float(np.abs(tN - b.tN.numpy()).max() / np.abs(b.tN.numpy()).max())
    sc = np.abs(b.qb.numpy()).max(0); sc[sc == 0] = 1
    res["lab_err_qb"] = float((np.abs(qb - b.qb.numpy()) / sc).max())
    # 2. mechanism
    fr = C.BL.free_dofs(b); K = C.BL.assemble(b)[fr][:, fr].toarray(); d = 1 / np.sqrt(np.abs(np.diag(K)))
    ev = np.linalg.eigvalsh(K * d[:, None] * d[None]); res["ke_ev"] = (ev[:4] / ev[-1]).tolist()
    res["n_null"] = int((ev < 1e-9 * ev[-1]).sum())
    # 3. geometry
    res["geom"] = geom(b, z, meta)
    # 4. dataset cases
    dk = LC.Deck(b.pos.numpy(), b.bc_mask_dof.numpy()); ld = np.flatnonzero(dk.loadable)
    P_ref = LC.check_original(dk, b.load_vec.numpy()); res["P_ref"] = P_ref
    import build_multiload_L as BM
    fz, kinds, params = BM.cases(dk, P_ref[0], "arch", np.random.default_rng([k, 1, 0 if variant == "homog" else 1, 2027]))
    Fall = np.vstack([np.array(fz), b.load_vec.numpy()[:, 2][None]]); Acoef = -Fall[:, ld]
    kinds = np.array(list(kinds) + ["single"]); H = C.fe_unit(b, ld); fu = D11.util_w(b)
    UL = fu(Acoef @ H); res["cases"] = dict(kinds=kinds, u_lin=UL.max(1), P_tot=Acoef.sum(1), n_ld=len(ld), n_lines=len(dk.lines))
    Wy = z["beam_Wy"].astype(float); Wz = z["beam_Wz"].astype(float); Mt = b.member_index.shape[1]
    Q = Acoef @ H; ut = F.util_true(Q[:, Mt:].reshape(len(Q), -1, 6), Q[:, :Mt], b.beam_A.numpy(), Wy, Wz, b.member_A.numpy())
    res["cases"]["u_true_lin"] = ut.max(1)
    # 5. buckling
    fe = fe_of(b, NSUB); dead = z["dead_load_vec"][:, 2].astype(float)
    pats = patterns(b.pos.numpy(), ld)
    p, top = A._geometry(meta["seed"]); ldd = A.design_loads(p, top)
    assert np.allclose(top["P"], b.pos.numpy(), atol=1e-3)
    G = dead; uls = A.GAMMA * G[None] + A.GAMMA * ldd["Q"]
    rows = [("case", i) for i in range(len(Acoef))] + [("dcase", i) for i in range(len(Acoef))] + [("pat", n) for n in pats] + [("uls", c) for c in range(4)] + [("dead", 0)]
    FZ = []
    for kind, i in rows:
        v = np.zeros(fe.n0)
        if kind in ("case", "dcase"): v[ld] = -Acoef[i]
        if kind == "dcase": v = v + G
        if kind == "pat": v[ld] = -pats[i]
        if kind == "uls": v = uls[i]
        if kind == "dead": v = G
        FZ.append(v)
    U = fe.solve(A.zvec(fe, np.array(FZ))); Nb, Nt = fe.axial_elements(U)
    lam = np.zeros(len(rows)); typ = []; lam_all = []
    for r_, (kind, i) in enumerate(rows):
        kk = 4 if kind in ("pat", "uls") else 1
        l, Phi = fe.buckle(Nb[r_], Nt[r_], k=kk, vecs=True)
        lam[r_] = l[0]; typ.append(fe.classify(Phi[:, 0])["type"]); lam_all.append(l)
        if kind in ("pat", "uls"):
            typ[-1] = [fe.classify(Phi[:, q])["type"] for q in range(kk)]
    sel = lambda kd: [r_ for r_, (kind, _i) in enumerate(rows) if kind == kd]
    res["cases"].update(lam=lam[sel("case")], type=[typ[r_] for r_ in sel("case")],
                        lam_dead=lam[sel("dcase")], type_dead=[typ[r_] for r_ in sel("dcase")])
    res["pat"] = {n: dict(u_lin=float(fu(pats[n] @ H).max()), lam=lam_all[r_], types=typ[r_])
                  for r_, (kind, n) in zip(sel("pat"), [rows[q] for q in sel("pat")])}
    res["uls"] = dict(lam=[lam_all[r_] for r_ in sel("uls")], types=[typ[r_] for r_ in sel("uls")], alpha_gen=meta["alpha"])
    res["dead"] = dict(lam=float(lam[sel("dead")[0]]), type=typ[sel("dead")[0]])
    # ULS linear utilisation with the label formula (n_sub 1 FE = labels) and with the true section moduli
    fe1 = fe_of(b, 1); U1 = fe1.solve(A.zvec(fe1, uls)); fl, Nt1 = fe1.forces(U1); qb1 = fe1.basic_orig(fl)
    res["uls"]["u_code"] = F.util_code(qb1, Nt1, b.beam_A.numpy(), b.beam_Iy.numpy(), b.beam_Iz.numpy(), b.member_A.numpy()).max(1)
    res["uls"]["u_true_lin"] = F.util_true(qb1, Nt1, b.beam_A.numpy(), Wy, Wz, b.member_A.numpy()).max(1)
    res["time"] = time.time() - t0
    os.makedirs(RAW, exist_ok=True); pickle.dump(res, open(out + ".tmp", "wb")); os.replace(out + ".tmp", out)
    print(tag, f"lab {res['lab_err_qb']:.1e} null {res['n_null']} ev1 {res['ke_ev'][0]:.1e} SFworst {res['cases']['lam'].min():.1f} "
          f"ucr_a {res['pat']['a']['lam'][0] * res['pat']['a']['u_lin']:.2f} alpha4 {min(l[0] for l in res['uls']['lam']):.2f} "
          f"gen {min(meta['alpha']):.2f} {res['time']:.0f}s", flush=True)
    return tag


if __name__ == "__main__":
    C.set_threads(1)
    npr = int(sys.argv[1]) if len(sys.argv) > 1 else 5; n = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    jobs = [(v, k) for k in range(n) for v in ("homog", "het")]
    if npr <= 1:
        for j in jobs: run(j)
    else:
        with Pool(npr) as P:
            for _ in P.imap_unordered(run, jobs): pass
