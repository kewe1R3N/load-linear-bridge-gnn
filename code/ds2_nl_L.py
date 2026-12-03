"""ds2 geometric-nonlinearity check at service and Strength I (first 10 homog + first 10 het of each ds2 set).
OpenSees elasticBeamColumn + Corotational / corotTruss, beams split into n_sub = 4, stored supports, Newton, load control with
step halving (arch19_nl_L.nl_solve, imported unchanged). Utilisation u_true (W_el) over MAIN members:
amp = max u_NL / max u_lin, gn = max |u_lin - u_NL| over main members with u_NL >= 0.5 max / max u_NL.
Cases: arch / vierendeel: uls0..3 = the four Strength I stability arrangements; sls = DC + DW + HL-93 full (unfactored).
        girder: uls_all (all lanes, lane full length + truck at mid of the first span), uls_edge (one lane at the kerb), sls.
Girder deck-restraint test (point 5): the same girder cases are re-run on a model in which every deck (girder) node AND every
mesh sub-node of the longitudinal girder members is restrained laterally (u_y) and in twist (theta_x) (continuous deck restraint) -- an idealisation of the deck slab restraining the top flange laterally and
the girder cross-sections against rotation (the model has no deck and no warping torsion). Recorded: amp / gn of that model
(nonlinear vs its own linear solution) and the change of the LINEAR main-member utilisation caused by the restraint
(dr_lin_change = max |u_lin,restr - u_lin| / max u_lin), i.e. how much the restraint itself alters linear labels.
-> pilot_L/ds2/nl/<set>_<variant>_<k>.pkl ; usage: ds2_nl_L.py fam [nproc=5]
"""
import json, os, pickle, sys, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arch19_check_L as K1
import arch19_nl_L as NL
import arch19_fe_L as F
import diag10_common_L as C
import gv20_common_L as G
import ds2_check_L as DC
import ds2_loads_L as DL

OUTD = f"{G.Y2R}/pilot_L/ds2/nl"; FAM = sys.argv[1] if len(sys.argv) > 1 else "girder"


def fe_restrained(b):
    P = b.pos.numpy(); bi, mi = b.beam_index.numpy(), b.member_index.numpy(); g_ = lambda k: getattr(b, k).numpy()
    bc = b.bc_mask_dof.numpy().copy(); deck = np.abs(P[:, 2] - P[:, 2].min()) < 1e-6; bc[deck, 1] = 1.0; bc[deck, 3] = 1.0
    fe = F.FE(P, [(int(bi[0, e]), int(bi[1, e]), g_("beam_A")[e], g_("beam_E")[e], g_("beam_G")[e], g_("beam_J")[e], g_("beam_Iy")[e], g_("beam_Iz")[e])
                  for e in range(bi.shape[1])], [(int(mi[0, t]), int(mi[1, t]), g_("member_A")[t], g_("member_E")[t]) for t in range(mi.shape[1])], bc, 4)
    # continuous restraint: also the mesh sub-nodes of the longitudinal girder members (deck along the whole girder)
    for (e, i, j, t), kk in zip(fe.sub_of, range(fe.n0, fe.N)):
        d = P[j] - P[i]
        if abs(d[0]) > 0.99 * np.linalg.norm(d): fe.bc[kk, 1] = True; fe.bc[kk, 3] = True
    fe.free = np.flatnonzero(~fe.bc.reshape(-1)); fe._lu = None
    return fe


def one(fe, fz, Aa, Wy, Wz, tA, main):
    U = fe.solve(G.zvec(fe, fz)); fl, Nt = fe.forces(U); qb = fe.basic_orig(fl)[0]
    ul = F.util_true(qb[None], Nt, Aa, Wy, Wz, tA)[0]
    q, reached = NL.nl_solve(fe, fz, float(np.abs(U).max()))
    r = dict(u_lin_max=float(ul[main].max()), converged=q is not None, reached=reached, ul=ul)
    if q is not None:
        un = F.util_true(q[0][None], q[1][None], Aa, Wy, Wz, tA)[0]; gov = main & (un >= 0.5 * un[main].max())
        r.update(u_nl_max=float(un[main].max()), amp=float(un[main].max() / ul[main].max()), gn=float(np.abs(ul - un)[gov].max() / un[main].max()))
    return r


def run(job):
    fam, st, k = job; tag = f"{fam}_{st}_{k}"; out = f"{OUTD}/{tag}.pkl"
    if os.path.exists(out): return tag
    f = DC.files(fam, st)[k]; z = np.load(f); meta = json.loads(str(z["ds2_meta"])); b = C.load(f); t0 = time.time()
    dc, dw = DL.dead_parts(z); fe = K1.fe_of(b, 4)
    if fam == "girder":
        import ds2_girder_L as M
        p, top = M._geometry(meta["seed"], meta["params"].get("zoned", False)); ld = M.design_loads(p, top); lv = ld["live"]
        c1 = [i for i, c in enumerate(lv["configs"]) if c["side"] == "L" and c["k"] == 1][0]; xi = int(np.argmin(np.abs(lv["xpos"] - 0.5 * p["span_i"])))
        LLa = lv["LANE"][ld["call"], 0] + lv["VEH"][ld["call"], 0, xi]; LLe = lv["LANE"][c1, 0] + lv["VEH"][c1, 0, xi]
        cases = dict(uls_all=G.G_DC * dc + G.G_DW * dw + G.G_LL * LLa, uls_edge=G.G_DC * dc + G.G_DW * dw + G.G_LL * LLe, sls=dc + dw + LLa)
    elif fam == "vierendeel":
        import gv20_vier_L as M
        p, top = M._geometry(meta["seed"]); ld = M.design_loads(p, top); Q = ld["Q"]
        cases = {f"uls{c}": G.G_DC * dc + G.G_DW * dw + G.G_LL * Q[c] for c in range(4)}; cases["sls"] = dc + dw + Q[0]
    else:
        import ds2_arch_L as M, arch19_gen_L as A
        p, top = A._geometry(meta["seed"]); ld = M.design_loads(p, top); Q = ld["LL"]
        cases = {f"uls{c}": G.G_DC * dc + G.G_DW * dw + G.G_LL * Q[c] for c in range(4)}; cases["sls"] = dc + dw + Q[0]
    main = np.r_[z["ds2_main_beam"].astype(bool), z["ds2_main_member"].astype(bool)]
    Aa, tA = b.beam_A.numpy(), b.member_A.numpy(); Wy, Wz = z["beam_Wy"].astype(float), z["beam_Wz"].astype(float)
    res = dict(tag=tag, seed=meta["seed"], span=p["span"], params={kk: v for kk, v in p.items() if not kk.startswith("_") and np.isscalar(v)}, r={}, dr={})
    for nm, fz in cases.items():
        r = one(fe, fz, Aa, Wy, Wz, tA, main); ul0 = r.pop("ul"); res["r"][nm] = r
        if fam == "girder":
            r2 = one(fe_restrained(b), fz, Aa, Wy, Wz, tA, main); ul2 = r2.pop("ul")
            r2["dr_lin_change"] = float(np.abs(ul2 - ul0)[main].max() / ul0[main].max()); res["dr"][nm] = r2
    res["time"] = time.time() - t0
    os.makedirs(OUTD, exist_ok=True); pickle.dump(res, open(out + ".tmp", "wb")); os.replace(out + ".tmp", out)
    print(tag, {k_: (round(v["amp"], 3) if v["converged"] else "fail") for k_, v in res["r"].items()},
          {k_: (round(v["amp"], 3) if v["converged"] else "fail") for k_, v in res["dr"].items()}, f"{res['time']:.0f}s", flush=True)
    return tag


if __name__ == "__main__":
    C.set_threads(1); npr = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    jobs = [(FAM, s, k) for s in DC.all_sets(FAM) if not s.startswith("old") for k in range(10)]
    with Pool(npr) as P:
        for _ in P.imap_unordered(run, jobs): pass
