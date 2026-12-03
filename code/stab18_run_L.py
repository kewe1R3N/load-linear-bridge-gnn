"""stab18 per-structure linearised buckling (DEVELOPMENT SET, EXPLORATORY). -> pilot_L/stab18/raw/<ts>_<gi>.pkl
For each development structure (pilot_L/multiload/test_<ts>.pkl = truss_test_audit, first 100; edit state as nl17):
  geometry / section statistics; K_e smallest eigenvalues (stored supports S and nl17 variant B);
  linear check: own assembly axial forces vs cached H (pilot_L/diag10/feH_edit.pkl);
  patterns (downward coefficients on the loadable nodes):
     a   uniform dead 0.55 + full live 0.45 (= 1 on every loadable node; nl17's u_cr pattern)
     b1  dead 0.55 + live 0.45 on the half span x < x_mid (both deck lines; node at x_mid gets half)
     b2  dead 0.55 + live 0.45 on the lower-y deck line only (transversely one-sided)
     (b3 = b1 restricted to the lower-y line: dead + live on one quarter, both asymmetries)
  per pattern: lambda_cr (4 lowest positive) and mode type for M1 (own consistent Kg), supports B and S (S: penalty on
     the K_e null space, leak ||Kg z|| reported); pattern a also: OpenSees PDelta-differenced Kg (string term only) vs the
     own 'string' Kg (implementation check); u_lin = linear max utilisation;
     u_cr = lambda_cr * u_lin = linear max utilisation of that pattern at buckling.
  dataset cases: the 50 stored dev cases (edit state) + stored generator pattern: u_lin, lambda_cr (M1, supports B), mode type.
usage: stab18_run_L.py <testset> [n_max] [nproc] [n_sub]
"""
import os, pickle, sys, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stab18_common_L as S

ARGS = sys.argv[1:]
TS = ARGS[0] if ARGS else None; NMAX = int(ARGS[1]) if len(ARGS) > 1 else 100; NPR = int(ARGS[2]) if len(ARGS) > 2 else 5
NSUB = int(ARGS[3]) if len(ARGS) > 3 else 4
RAW = f"{S.OUT}/raw"
_FEH = None


def feH(ts, gi):
    global _FEH
    if _FEH is None: _FEH = pickle.load(open(f"{S.Y2R}/pilot_L/diag10/feH_edit.pkl", "rb"))
    r = _FEH[ts][gi]; return r, np.asarray(r["H"], dtype=np.float64)


def geom_stats(be, fam):
    P = be.pos.numpy(); bi = be.beam_index.numpy(); A = be.beam_A.numpy(); I = be.beam_Iy.numpy()
    d = P[bi[1]] - P[bi[0]]; L = np.linalg.norm(d, axis=1); x = P[:, 0]
    span = x.max() - x.min(); out = dict(span=float(span), n_nodes=int(len(P)), n_beams=int(bi.shape[1]),
                                         n_truss=int(be.member_index.shape[1]), width=float(np.ptp(P[:, 1])))
    r = np.sqrt(I / A); out.update(A_med=float(np.median(A)), I_med=float(np.median(I)), r_med=float(np.median(r)),
                                   depth_med=float(np.median(np.sqrt(12 * I / A))))
    if fam == "arch":
        lat = np.abs(d[:, 1]) > 0.99 * L; rib = (~lat) & (np.maximum(P[bi[0], 2], P[bi[1], 2]) > 1e-6)
        tie = (~lat) & ~rib
        out.update(rise=float(P[:, 2].max()), n_panels=int(rib.sum() // 2), L_panel=float(np.median(L[rib])),
                   rib_arc=float(L[rib].sum() / 2), rib_r=float(np.median(r[rib])), tie_r=float(np.median(r[tie])),
                   rib_A=float(np.median(A[rib])), rib_depth=float(np.median(np.sqrt(12 * I[rib] / A[rib]))),
                   slend_panel=float(np.median(L[rib] / r[rib])), slend_arc=float(L[rib].sum() / 2 / np.median(r[rib])),
                   strut_r=float(np.median(r[lat])))
        mi = be.member_index.numpy(); mA = be.member_A.numpy(); zi, zj = P[mi[0], 2], P[mi[1], 2]
        hang = np.abs(P[mi[0], 0] - P[mi[1], 0]) < 1e-6 * span; rb = (~hang) & (np.minimum(zi, zj) > 1e-6); tb = (~hang) & ~rb
        out.update(n_hanger=int(hang.sum()), n_rib_brace=int(rb.sum()), n_tie_brace=int(tb.sum()),
                   brace_A_over_rib=float(np.median(mA[rb]) / np.median(A[rib])), hanger_A_over_rib=float(np.median(mA[hang]) / np.median(A[rib])))
    return out


def patterns(be, ld):
    p = be.pos.numpy()[ld]; x = p[:, 0]
    P = be.pos.numpy(); x0, x1 = P[:, 0].min(), P[:, 0].max(); xm = 0.5 * (x0 + x1); tol = 1e-6 * (x1 - x0)
    half = np.where(x < xm - tol, 1.0, np.where(x > xm + tol, 0.0, 0.5))
    ylo = p[:, 1] < 0.5 * (P[:, 1].min() + P[:, 1].max())
    n = len(ld); D = 0.55 * np.ones(n)
    return dict(a=np.ones(n), b1=D + 0.45 * half, b2=D + 0.45 * ylo, b3=D + 0.45 * half * ylo)


def kg1_basis(m, Nb, Nt):
    return [S.assemble(m, Nb[j], Nt[j]) for j in range(len(Nb))]


def combine(basis, a):
    K = basis[0] * a[0]
    for j in range(1, len(a)):
        if a[j] != 0: K = K + basis[j] * a[j]
    return K


def run(gi):
    G = S.dev_structs(TS)[gi]; tag = f"{TS}_{gi}"; out = f"{RAW}/{tag}_n{NSUB}.pkl"
    if os.path.exists(out): return tag
    t0 = time.time(); fam = TS.split("_")[1]
    b, be, ld = S.struct_of(G); n = len(ld); rH, H = feH(TS, gi); f = S.D11.util_w(be)
    assert rH["file"] == G["file"] and rH["e"] == G["e"] and np.array_equal(np.asarray(rH["ld"]), ld)
    res = dict(ts=TS, gi=gi, file=G["file"], e=G["e"], n_ld=n, geom=geom_stats(be, fam), n_sub=NSUB)
    beB = S.lateral_fix(be)          # all families: stored supports leave the rigid rotation about the vertical axis free
    mB = S.Mesh(beB, NSUB); KeB = S.assemble(mB); mS = S.Mesh(be, NSUB); KeS = S.assemble(mS)
    bkB = S.Buckle(mB, KeB); bkS = S.Buckle(mS, KeS)
    res.update(ke_ev_B=bkB.ke_ev, ke_ev_S=bkS.ke_ev, n_null_B=bkB.null.shape[1], n_null_S=bkS.null.shape[1])
    # linear unit responses (variant B; for vertical loads identical to S - checked in nl17 to 1e-11)
    linmesh = mB if bkB.null.shape[1] == 0 else None
    assert linmesh is not None, "variant B must be mechanism free"
    F = S.load_vecs(mB, ld, np.eye(n)); U, Nb, Nt = S.linear(mB, KeB, F)
    Mt = be.member_index.shape[1]; Mb = be.beam_index.shape[1]
    first = np.array([mB.beam_parent.index(e) for e in range(Mb)])
    Hax = np.concatenate([H[:, :Mt], H[:, Mt:].reshape(n, Mb, 6)[:, :, 0]], 1); mine = np.concatenate([Nt[:, :Mt], Nb[:, first]], 1)
    res["lin_check"] = float(np.abs(mine - Hax).max() / np.abs(Hax).max())
    basis1 = kg1_basis(mB, Nb, Nt)
    pats = patterns(be, ld); res["pat"] = {}
    for name, a in pats.items():
        ul = float(f(a @ H).max()); R = dict(a=a, u_lin=ul)
        Kg1 = combine(basis1, a); l1, P1 = bkB.solve(Kg1, 4)
        R["M1_B"] = l1; R["M1_B_types"] = [S.classify(mB, P1[:, k]) for k in range(4)]
        if name == "a":
            R["mode1_M1"] = P1[:, 0]
            # implementation check: OpenSees PDelta beams + linear trusses, K_g by central differences, vs own 'string' Kg
            Fp = S.load_vecs(mB, ld, a)[0]; osm = S.OSMesh(mB, "pdelta"); Kg2, ok = osm.Kg_diff(Fp, 1e-3 / ul, KeB)
            Kgs = S.assemble(mB, Nb.T @ a, Nt.T @ a, kind="string")
            R["M2pd_B"] = bkB.solve(Kg2, 2, vecs=False)[0]; R["M1string_B"] = bkB.solve(Kgs, 2, vecs=False)[0]
            R["M2pd_vs_string_Kg"] = float(np.abs(Kg2 - Kgs.toarray()).max() / np.abs(Kgs).max())
        # stored supports: same element forces (vertical loads); penalty on the K_e null space
        l1S, _ = bkS.solve(Kg1, 2, vecs=False); R["M1_S"] = l1S; R["leak1_S"] = bkS.null_leak(Kg1)
        res["pat"][name] = R
    # dataset cases (edit state): 50 stored dev cases + stored generator pattern
    St = G["states"]["edit"]; Fall = np.vstack([St["Fz"], b.load_vec.numpy()[:, 2][None]]); A = -Fall[:, ld]
    kinds = np.array(list(G["kinds"]) + ["single"]); UL = f(A @ H).max(1)
    lam = np.zeros(len(A)); typ = []
    for k, a in enumerate(A):
        l, P_ = bkB.solve(combine(basis1, a), 1); lam[k] = l[0]; typ.append(S.classify(mB, P_[:, 0])["type"])
    res["cases"] = dict(kinds=kinds, u_lin=UL, lam_M1=lam, type_M1=np.array(typ), P_tot=A.sum(1))
    res["time"] = time.time() - t0
    os.makedirs(RAW, exist_ok=True); pickle.dump(res, open(out + ".tmp", "wb")); os.replace(out + ".tmp", out)
    pa = res["pat"]["a"]
    print(tag, f"ucr_a M1 {pa['M1_B'][0] * pa['u_lin']:.3f} M2pd/M1string {pa['M2pd_B'][0] / pa['M1string_B'][0]:.5f} {pa['M1_B_types'][0]['type']}"
          f" S/B {pa['M1_S'][0] / pa['M1_B'][0]:.4f} lin {res['lin_check']:.1e} t {res['time']:.0f}s", flush=True)
    return tag


if __name__ == "__main__":
    import diag10_common_L as C
    C.set_threads(1)
    idx = list(range(NMAX))
    if NPR <= 1:
        for i in idx: run(i)
    else:
        with Pool(NPR) as P:
            for _ in P.imap_unordered(run, idx): pass
