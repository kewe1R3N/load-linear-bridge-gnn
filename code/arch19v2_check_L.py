"""arch19 v2 per-structure checks (as arch19_check_L for v1, plus v2 items). -> pilot_L/arch19/v2/raw/<variant>_<k>.pkl
Items: label reproduction through the existing loader FE; mechanism (scaled K eigenvalues); geometry; dataset cases from
arch19v2_loads_L (per-structure design-tied range) + stored pattern = 51 cases, linear utilisation live-only and with the stored
unfactored dead load (true-modulus u_true and label-formula u_code), and factored 1.25 DC + 1.5 DW + 1.75 case; linearised
buckling (n_sub 4) for every case alone and on top of the unfactored dead load, stab18 patterns a / b1 / b2, the four Strength I
arrangements and dead load alone; transverse-member own-span correction (beam_Mcorr) and governing role with / without it.
usage: arch19v2_check_L.py [nproc=5] [n=100]
"""
import glob, json, os, pickle, sys, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arch19v2_gen_L as V            # patches the v1 module hooks first
import arch19_gen_L as A
import arch19_fe_L as F
import arch19_check_L as K1
import arch19v2_loads_L as VL
import diag10_common_L as C
import diag11_common_L as D11
import loadcases_L as LC

Y2R = C.Y2R; DATA = f"{Y2R}/pilot_L/arch19/v2/data"; RAW = f"{Y2R}/pilot_L/arch19/v2/raw"; NSUB = 4
ROLE = {r: i for i, r in enumerate(A.BEAM_ROLES + A.TRUSS_ROLES)}


def files(variant):
    return sorted(glob.glob(f"{DATA}/{'sprint_x_arch2' if variant == 'homog' else 'sprint_x_arch2_het'}/pilot/*.npz"))


def run(job):
    variant, k = job; f = files(variant)[k]; tag = f"{variant}_{k}"; out = f"{RAW}/{tag}.pkl"
    if os.path.exists(out): return tag
    t0 = time.time(); z = np.load(f); meta = json.loads(str(z["arch2_meta"])); b = C.load(f)
    res = dict(file=f, variant=variant, k=k, seed=meta["seed"], meta=meta)
    tN, qb = C.fe(b); tN, qb = tN.numpy(), qb.numpy()
    res["lab_err_N"] = float(np.abs(tN - b.tN.numpy()).max() / np.abs(b.tN.numpy()).max())
    sc = np.abs(b.qb.numpy()).max(0); sc[sc == 0] = 1; res["lab_err_qb"] = float((np.abs(qb - b.qb.numpy()) / sc).max())
    fr = C.BL.free_dofs(b); Km = C.BL.assemble(b)[fr][:, fr].toarray(); d = 1 / np.sqrt(np.abs(np.diag(Km)))
    ev = np.linalg.eigvalsh(Km * d[:, None] * d[None]); res["ke_ev"] = (ev[:4] / ev[-1]).tolist(); res["n_null"] = int((ev < 1e-9 * ev[-1]).sum())
    res["geom"] = K1.geom(b, z, meta)
    Aa, Iy, Iz, tA = (getattr(b, x).numpy() for x in ("beam_A", "beam_Iy", "beam_Iz", "member_A"))
    Wy, Wz = z["beam_Wy"].astype(float), z["beam_Wz"].astype(float); Mt = len(tA); nb = len(Aa)
    # stored-case utilisation fields vs recomputation
    res["stored_util_check"] = float(np.abs(z["util_true"] - F.util_true(b.qb.numpy()[None], b.tN.numpy()[None], Aa, Wy, Wz, tA)[0]).max())
    # dataset cases
    dk = LC.Deck(b.pos.numpy(), b.bc_mask_dof.numpy()); ld = np.flatnonzero(dk.loadable); P_ref = LC.check_original(dk, b.load_vec.numpy())
    fz, kinds, _ = VL.cases(dk, P_ref[0], z, np.random.default_rng([k, 1, 0 if variant == "homog" else 1, 2027]))
    Fall = np.vstack([np.array(fz), b.load_vec.numpy()[:, 2][None]]); Acoef = -Fall[:, ld]; kinds = np.array(list(kinds) + ["single"])
    H = C.fe_unit(b, ld); fu = D11.util_w(b)
    fe1 = K1.fe_of(b, 1); dead = VL.dead(z); dc = z["dead_dc_vec"][:, 2].astype(float); dw = z["dead_dw_vec"][:, 2].astype(float)
    Ud = fe1.solve(A.zvec(fe1, np.vstack([dead, dc, dw]))); fld, Ntd = fe1.forces(Ud); qd = fe1.basic_orig(fld)
    qdead = np.concatenate([Ntd[0], qd[0].reshape(-1)]); qdc = np.concatenate([Ntd[1], qd[1].reshape(-1)]); qdw = np.concatenate([Ntd[2], qd[2].reshape(-1)])
    QL = Acoef @ H
    def ut(Q): return F.util_true(Q[:, Mt:].reshape(len(Q), -1, 6), Q[:, :Mt], Aa, Wy, Wz, tA)
    res["cases"] = dict(kinds=kinds, P_tot=Acoef.sum(1), P_des=float(z["arch2_P_des"]), n_ld=len(ld),
                        u_code_live=fu(QL).max(1), u_true_live=ut(QL).max(1),
                        u_code_dl=fu(QL + qdead[None]).max(1), u_true_dl=ut(QL + qdead[None]).max(1),
                        u_true_fact=ut(1.75 * QL + 1.25 * qdc[None] + 1.5 * qdw[None]).max(1),
                        u_true_dead=float(ut(qdead[None]).max()), u_code_dead=float(fu(qdead[None]).max()))
    # buckling
    fe = K1.fe_of(b, NSUB); pats = K1.patterns(b.pos.numpy(), ld)
    p, top = A._geometry(meta["seed"]); ldd = V.design_loads(p, top)
    assert np.allclose(top["P"], b.pos.numpy(), atol=1e-3)
    uls = V.G_DC * dc[None] + V.G_DW * dw[None] + V.G_LL * ldd["LL"]
    rows = [("case", i) for i in range(len(Acoef))] + [("dcase", i) for i in range(len(Acoef))] + [("pat", n) for n in pats] + \
           [("uls", c) for c in range(4)] + [("dead", 0)]
    FZ = []
    for kind, i in rows:
        v = np.zeros(fe.n0)
        if kind in ("case", "dcase"): v[ld] = -Acoef[i]
        if kind == "dcase": v = v + dead
        if kind == "pat": v[ld] = -pats[i]
        if kind == "uls": v = uls[i]
        if kind == "dead": v = dead
        FZ.append(v)
    U = fe.solve(A.zvec(fe, np.array(FZ))); Nb, Nt = fe.axial_elements(U); lam = np.zeros(len(rows)); typ = []; lam_all = []
    for r_, (kind, i) in enumerate(rows):
        kk = 4 if kind in ("pat", "uls") else 1
        l, Phi = fe.buckle(Nb[r_], Nt[r_], k=kk, vecs=True); lam[r_] = l[0]; lam_all.append(l)
        typ.append([fe.classify(Phi[:, q])["type"] for q in range(kk)] if kk > 1 else fe.classify(Phi[:, 0])["type"])
    sel = lambda kd: [r_ for r_, (kind, _i) in enumerate(rows) if kind == kd]
    res["cases"].update(lam=lam[sel("case")], type=[typ[r_] for r_ in sel("case")], lam_dead=lam[sel("dcase")])
    res["pat"] = {rows[r_][1]: dict(u_lin=float(fu(pats[rows[r_][1]] @ H).max()), lam=lam_all[r_], types=typ[r_]) for r_ in sel("pat")}
    res["uls"] = dict(lam=[lam_all[r_] for r_ in sel("uls")], types=[typ[r_] for r_ in sel("uls")], alpha_gen=meta["alpha"])
    res["dead"] = dict(lam=float(lam[sel("dead")[0]]), type=typ[sel("dead")[0]])
    # Strength I utilisation, true and code, and the transverse-member correction
    Uu = fe1.solve(A.zvec(fe1, uls)); flu, Ntu = fe1.forces(Uu); qbu = fe1.basic_orig(flu)
    uT = F.util_true(qbu, Ntu, Aa, Wy, Wz, tA); uC = F.util_code(qbu, Ntu, Aa, Iy, Iz, tA)
    res["uls"]["u_true"] = uT.max(1); res["uls"]["u_code"] = uC.max(1)
    Mc = z["beam_Mcorr"].astype(float)                      # (nb, 4 comps, 3 sections)
    dM = np.abs(V.G_DC * (Mc[:, 0] + Mc[:, 1]) + V.G_DW * Mc[:, 2] + V.G_LL * Mc[:, 3]).max(1)   # factored, max over sections
    uTc = uT.copy(); uTc[:, :nb] = uT[:, :nb] + dM[None] / (F.FY * Wy)
    role = z["arch2_beam_role"]; trole = z["arch2_member_role"]; allrole = np.r_[role, trole]
    names = {v: k for k, v in ROLE.items()}
    res["gov"] = dict(without=[names[int(allrole[int(np.argmax(uT[c]))])] for c in range(4)],
                      with_=[names[int(allrole[int(np.argmax(uTc[c]))])] for c in range(4)],
                      umax_without=uT.max(1), umax_with=uTc.max(1),
                      transverse_umax_with=float(uTc[:, :nb][:, np.isin(role, [ROLE[r] for r in V.TRANSVERSE])].max()),
                      transverse_umax_without=float(uT[:, :nb][:, np.isin(role, [ROLE[r] for r in V.TRANSVERSE])].max()))
    res["time"] = time.time() - t0
    os.makedirs(RAW, exist_ok=True); pickle.dump(res, open(out + ".tmp", "wb")); os.replace(out + ".tmp", out)
    print(tag, f"lab {res['lab_err_qb']:.1e} null {res['n_null']} u_dl_max {res['cases']['u_true_dl'].max():.2f} SFdeadworst "
          f"{res['cases']['lam_dead'].min():.1f} alpha {min(l[0] for l in res['uls']['lam']):.2f} {res['time']:.0f}s", flush=True)
    return tag


if __name__ == "__main__":
    C.set_threads(1); npr = int(sys.argv[1]) if len(sys.argv) > 1 else 5; n = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    jobs = [(v, k) for k in range(n) for v in ("homog", "het")]
    with Pool(npr) as P:
        for _ in P.imap_unordered(run, jobs): pass
