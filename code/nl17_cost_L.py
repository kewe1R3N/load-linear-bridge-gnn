"""nl17 item 5 (DEVELOPMENT SET, EXPLORATORY, arches only, 40 structures): wall time per structure, one process, 1 thread,
OpenSees system UmfPack (as real_nl_L.py), supports variant B (nl17_common_L.lateral_fix), levels 0.3 and 0.6 (linear max utilisation of dead + full live).
  lin_os        OpenSees Linear model build + one static solve + force read-out
  lin_superlu   real_force_L.fe (project's own linear solve: assemble, spsolve, element forces)
  feH           diag10 fe_unit (full linear unit-response operator H, one factorisation + n_ld back-substitutions)
  nl_dead       corotational build + dead-load solve (10 initial steps)
  nl_Ht         tangent operator by central differences (2 Newton solves + return per loadable node)
  nl_case_dead  one live case from the frozen dead state (4 initial steps, forward only), mean over 5 cases
  nl_case_zero  corotational build + dead + live from zero (10 initial steps), mean over 3 cases
Output pilot_L/nl17/cost.json. GPU trainings were running on the machine; times are indicative only.
"""
import json, os, sys, time, types
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nl17_common_L as N
C = N.C


def main():
    recs = N.arch_recs(); rows = []
    for r in recs:
        b, be, ld = N.struct(r); n = len(ld); H = r["H"]; f = N.D11.util_w(be); u1 = float(f(np.ones((1, n)) @ H).max())
        mir = N.M.Mirror(b, ld)
        for lev in (0.3, 0.6):
            lam = lev / u1; aD = 0.55 * lam * np.ones(n); cases = N.live_cases(r, mir, ld, N.RHO * lam); a0 = cases[0][2]
            row = dict(ts=r["ts"], gi=r["gi"], level=lev, n_ld=n, n_nodes=int(be.pos.shape[0]))
            t = time.time(); m = N.OSModel(be, ld, False); tg = m.add_pattern(aD + a0); m.advance(1.0, 1); m.q(); row["lin_os"] = time.time() - t
            s = types.SimpleNamespace(**vars(be)); fz = np.zeros(be.pos.shape[0]); fz[ld] = -(aD + a0); s.load_vec = C.torch.tensor(C.LC.to_load_vec(fz))
            t = time.time(); C.fe(s); row["lin_superlu"] = time.time() - t
            t = time.time(); C.fe_unit(be, ld); row["feH"] = time.time() - t
            t = time.time(); m = N.OSModel(be, ld, True); ok, _ = m.solve_dead(aD, 10); row["nl_dead"] = time.time() - t; row["dead_ok"] = ok
            if ok:
                t = time.time(); _, okt = m.tangent(1e-3 * 0.55 * lam * np.ones(n)); row["nl_Ht"] = time.time() - t
                tt = []
                for k in (0, 10, 20, 35, 50):
                    t0 = time.time(); tg = m.add_pattern(cases[k][2]); okc, _ = m.advance(1.0, 4); tt.append(time.time() - t0)
                    m.advance(0.0, 4); m.remove_pattern(tg); N.ops.setTime(0.0)
                row["nl_case_dead"] = float(np.mean(tt))
            tz = []
            for k in (0, 20, 50):
                t0 = time.time(); mz = N.OSModel(be, ld, True); mz.solve_dead(aD + cases[k][2], 10); mz.q(); tz.append(time.time() - t0)
            row["nl_case_zero"] = float(np.mean(tz)); rows.append(row); print(row, flush=True)
    json.dump(rows, open(f"{N.OUT}/cost.json", "w"), indent=1)


if __name__ == "__main__":
    main()
