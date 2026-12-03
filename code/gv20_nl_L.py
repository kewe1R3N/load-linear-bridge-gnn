"""gv20 geometric-nonlinearity check at design level, 20 pilot structures per family (first 10 homog + first 10 het).
OpenSees elasticBeamColumn + Corotational / corotTruss, beams split into n_sub = 4, stored (mechanism-free) supports, Newton,
load control with step halving (arch19_nl_L.nl_solve, imported unchanged). Cases (vertical nodal loads):
  girder:     uls_all  = 1.25 DC + 1.5 DW + 1.75 (all design lanes, lane load full length + truck at mid of the first span)
              uls_edge = same with one lane at the left kerb (eccentric)
              sls      = 1.0 (DC + DW) + 1.0 HL-93 all lanes (as uls_all, unfactored)
  vierendeel: uls0..3  = the four Strength I stability arrangements of the generator; sls = 1.0 dead + 1.0 HL-93 full
Per case: amp = max u_NL / max u_lin over MAIN members (u_true, W_el), gn = max |u_lin - u_NL| over main members with
u_NL >= 0.5 max / max u_NL. -> pilot_L/gv20/nl/<fam>_<variant>_<k>.pkl ; usage: gv20_nl_L.py fam [nproc=5]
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
import gv20_check_L as GC

OUTD = f"{G.Y2R}/pilot_L/gv20/nl"; FAM = sys.argv[1] if len(sys.argv) > 1 else "girder"


def run(job):
    fam, variant, k = job; tag = f"{fam}_{variant}_{k}"; out = f"{OUTD}/{tag}.pkl"
    if os.path.exists(out): return tag
    f = GC.files(fam, "new_" + variant)[k]; z = np.load(f); meta = json.loads(str(z["gv20_meta"])); b = C.load(f); t0 = time.time()
    M = GC.mod(fam); p, top = M._geometry(meta["seed"]); ld = M.design_loads(p, top)
    dc = z["dead_dc_vec"][:, 2].astype(float); dw = z["dead_dw_vec"][:, 2].astype(float); fe = K1.fe_of(b, 4)
    if fam == "girder":
        lv = ld["live"]; c_all = ld["call"]; c_1 = [i for i, c in enumerate(lv["configs"]) if c["side"] == "L" and c["k"] == 1][0]
        xi = int(np.argmin(np.abs(lv["xpos"] - 0.5 * p["span_i"])))
        LLa = lv["LANE"][c_all, 0] + lv["VEH"][c_all, 0, xi]; LLe = lv["LANE"][c_1, 0] + lv["VEH"][c_1, 0, xi]
        cases = dict(uls_all=G.G_DC * dc + G.G_DW * dw + G.G_LL * LLa, uls_edge=G.G_DC * dc + G.G_DW * dw + G.G_LL * LLe, sls=dc + dw + LLa)
    else:
        cases = {f"uls{c}": G.G_DC * dc + G.G_DW * dw + G.G_LL * ld["Q"][c] for c in range(4)}; cases["sls"] = dc + dw + ld["Q"][0]
    main = np.r_[z["gv20_main_beam"].astype(bool), np.zeros(b.member_index.shape[1], bool)]
    Aa, tA = b.beam_A.numpy(), b.member_A.numpy(); Wy, Wz = z["beam_Wy"].astype(float), z["beam_Wz"].astype(float)
    res = dict(tag=tag, seed=meta["seed"], span=p["span"], r={})
    for nm, fz in cases.items():
        U = fe.solve(G.zvec(fe, fz)); fl, Nt = fe.forces(U); qb = fe.basic_orig(fl)[0]
        ul = F.util_true(qb[None], Nt, Aa, Wy, Wz, tA)[0]
        q, reached = NL.nl_solve(fe, fz, float(np.abs(U).max()))
        r = dict(u_lin_max=float(ul[main].max()), converged=q is not None, reached=reached)
        if q is not None:
            un = F.util_true(q[0][None], q[1][None], Aa, Wy, Wz, tA)[0]; gov = main & (un >= 0.5 * un[main].max())
            r.update(u_nl_max=float(un[main].max()), amp=float(un[main].max() / ul[main].max()), gn=float(np.abs(ul - un)[gov].max() / un[main].max()),
                     amp_all=float(un.max() / ul.max()))
        res["r"][nm] = r
    res["time"] = time.time() - t0
    os.makedirs(OUTD, exist_ok=True); pickle.dump(res, open(out + ".tmp", "wb")); os.replace(out + ".tmp", out)
    print(tag, {k_: (round(v["amp"], 4) if v["converged"] else "fail") for k_, v in res["r"].items()}, f"{res['time']:.0f}s", flush=True)
    return tag


if __name__ == "__main__":
    C.set_threads(1); npr = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    jobs = [(FAM, v, k) for v in ("homog", "het") for k in range(10)]
    with Pool(npr) as P:
        for _ in P.imap_unordered(run, jobs): pass
