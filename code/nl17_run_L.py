"""nl17 step 1 (DEVELOPMENT SET, EXPLORATORY, arches only, 40 structures, NO training): nonlinear FE data per structure.

For each of the 40 op16 arch structures (edit state, supports variant B = nl17_common_L.lateral_fix) -> pilot_L/nl17/raw/<ts>_<gi>.pkl:
  lin_check   OpenSees Linear rebuild (variant B), central-difference operator vs cached H (feH_edit, stored supports) [max rel]
  crit        elastic critical level u_cr: first loss of positive definiteness of the corotational tangent along the uniform
              dead + full live path (pseudo time = linear max utilisation level, step 0.01), buckling-mode dof composition
  levels      absolute: linear max utilisation of dead + full live = 0.2, 0.3, 0.6, 0.8, 1.0 (0.6 / 0.8 / 1.0 as briefed, 0.2 / 0.3
              added because most arches buckle below 0.6); relative: 0.25, 0.5, 0.75 x u_cr.
  per level   nonlinear dead state (10 initial steps, step halving to 1/512, 30 Newton iterations), its stability; tangent operator H_t by central
              differences (delta = 1e-3 x dead nodal load, all loadable nodes); 70 live cases (nl17_common_L.live_cases), each
              applied from the frozen dead state (4 initial steps) and removed again (state drift checked; model rebuilt and
              dead state re-solved if drift > 1e-7 or the return fails), stability at each loaded state; 3 cases also solved
              from zero (path check + time).
  delta check on the first homog and the first het structure: delta in {1e-2, 1e-4, 1e-5} vs 1e-3.
System FullGeneral (needed for the tangent eigenvalues); costs with UmfPack are measured separately in nl17_cost_L.py.
usage: nl17_run_L.py [nproc]
"""
import os, pickle, sys, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nl17_common_L as N
ops = N.ops
ABS = (0.2, 0.3, 0.6, 0.8, 1.0); REL = (0.25, 0.5, 0.75)
DELTA = 1e-3; DRIFT = 1e-7


def dead(be, ld, aD):
    m = N.OSModel(be, ld, True, "FullGeneral"); t = time.time(); ok, fr = m.solve_dead(aD, 10); return m, ok, fr, time.time() - t


def run(idx):
    recs = N.arch_recs(); r = recs[idx]; tag = f"{r['ts']}_{r['gi']}"; out = f"{N.OUT}/raw/{tag}.pkl"
    if os.path.exists(out): return tag
    b, be, ld = N.struct(r); n = len(ld); H = r["H"]; f = N.D11.util_w(be); u1 = float(f(np.ones((1, n)) @ H).max())
    mir = N.M.Mirror(b, ld); assert mir.valid
    res = dict(ts=r["ts"], gi=r["gi"], file=r["file"], e=r["e"], n_ld=n, Mt=r["Mt"], Mb=r["Mb"], u1=u1)
    m = N.OSModel(be, ld, False); Hl, ok = m.tangent(np.full(n, r["P_ref"])); res["lin_check"] = float(np.abs(Hl - H).max() / np.abs(H).max())
    mz = N.OSModel(be, ld, True, "FullGeneral"); res["stab_zero_load"] = mz.stab()     # variant B: no zero-energy mode expected
    t = time.time(); crit = N.critical_path(be, ld, np.ones(n) / u1); crit["time"] = time.time() - t; res["crit"] = crit
    print(tag, "crit", crit["u_cr"], crit["kind"], round(crit["time"], 1), file=sys.stderr, flush=True)
    levels = [("abs", v, v) for v in ABS]
    if np.isfinite(crit["u_cr"]): levels += [("rel", v, v * crit["u_cr"]) for v in REL]
    res["levels"] = []
    for kind, val, lev in levels:
        lam = lev / u1; aD = 0.55 * lam * np.ones(n); qL = N.RHO * lam
        cases = N.live_cases(r, mir, ld, qL)
        L = dict(kind=kind, val=val, level=lev, lam=lam, aD=aD, qL=qL, fams=[c[0] for c in cases], tags=[c[1] for c in cases],
                 A=np.array([c[2] for c in cases]))
        m, ok, fr, td = dead(be, ld, aD); L.update(dead_ok=ok, dead_frac=fr, t_dead=td, n_rebuild=0)
        if not ok:
            print(tag, kind, val, "dead FAILED at", fr, round(td, 1), file=sys.stderr, flush=True)
            res["levels"].append(L); continue
        qD = m.q(); L["qD"] = qD; L["dead_stab"] = m.stab()
        t = time.time(); Ht, okt = m.tangent(DELTA * 0.55 * lam * np.ones(n)); L.update(Ht=Ht, Ht_ok=okt, t_Ht=time.time() - t)
        if np.abs(m.q() - qD).max() / np.abs(qD).max() > DRIFT or not okt:
            m, *_ = dead(be, ld, aD); L["n_rebuild"] += 1
        if idx in (0, 20):
            dc = {}
            for d in (1e-2, 1e-4, 1e-5):
                Hd, okd = m.tangent(d * 0.55 * lam * np.ones(n)); dc[d] = (float(np.linalg.norm(Hd - Ht) / np.linalg.norm(Ht)), okd)
                if np.abs(m.q() - qD).max() / np.abs(qD).max() > DRIFT or not okd:
                    m, *_ = dead(be, ld, aD); L["n_rebuild"] += 1
            L["delta_check"] = dc
        K = len(cases); Q = np.full((K, len(qD)), np.nan); okc = np.zeros(K, bool); frac = np.zeros(K); st = np.full((K, 2), np.nan); tc = np.zeros(K)
        for k, (fam, tg, a) in enumerate(cases):
            t = time.time(); qv, okb, fr_, s_ = m.increment(a, 4, True, True); tc[k] = time.time() - t
            frac[k] = fr_
            if qv is not None: Q[k] = qv; okc[k] = True; st[k] = s_
            if (not okb) or np.abs(m.q() - qD).max() / np.abs(qD).max() > DRIFT:
                m, *_ = dead(be, ld, aD); L["n_rebuild"] += 1
        L.update(Q=Q, case_ok=okc, case_frac=frac, case_stab=st, t_case=tc)
        print(tag, kind, val, "dead", round(td, 2), "Ht", round(L["t_Ht"], 2), "cases", round(tc.sum(), 1), "ok", int(okc.sum()), "rebuild", L["n_rebuild"], file=sys.stderr, flush=True)
        pc = []
        for k in (0, 10, K - 1):    # from-zero path check
            mz = N.OSModel(be, ld, True, "FullGeneral"); t = time.time(); okz, _ = mz.solve_dead(aD + cases[k][2], 10); tz = time.time() - t
            qz = mz.q() if okz else None
            pc.append(dict(k=k, ok=okz, t=tz, rel=float(np.abs(qz - Q[k]).max() / np.abs(Q[k]).max()) if (okz and okc[k]) else None))
        L["path_check"] = pc
        res["levels"].append(L)
    pickle.dump(res, open(out + ".tmp", "wb")); os.replace(out + ".tmp", out)
    return tag


if __name__ == "__main__":
    os.makedirs(f"{N.OUT}/raw", exist_ok=True)
    npr = int(sys.argv[1]) if len(sys.argv) > 1 else 4; t0 = time.time()
    with Pool(npr) as P:
        for tag in P.imap_unordered(run, range(40)): print(tag, f"{time.time() - t0:.0f}s", flush=True)
