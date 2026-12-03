"""gv20 item 5: what HL-93 lane placement excites that the existing samplers do not (girder2 pilot, homog + het).
The existing samplers (loadcases_L.Deck, eaai_loads_L) load all deck lines of one side identically (op16: null space of the
sampler covariance = within-side line differences on multi-line girder decks). Sampler span S = {f on loadable nodes: equal
values on all lines of the same side at each station}; P_S = orthogonal projection (average within side per station).
For every HL-93 live vector of the generator (all lane configurations x lane patterns x vehicle positions; unfactored, m, IM),
restricted to the loadable nodes:  e_out = ||f - P_S f||^2 / ||f||^2  (load energy outside S), and the utilisation error of
representing f by P_S f: max over main members |u(D + f) - u(D + P_S f)| / max u(D + f) (u_true, unfactored dead D).
-> pilot_L/gv20/lanes.json ; usage: gv20_lanes_L.py
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import diag10_common_L as C
import loadcases_L as LC
import arch19_fe_L as F
import arch19_check_L as K1
import gv20_common_L as G
import gv20_check_L as GC
import gv20_girder_L as M


def main():
    C.set_threads(1); out = {}
    for st in ("new_homog", "new_het"):
        rows = []
        for k, f in enumerate(GC.files("girder", st)):
            z = np.load(f); b = C.load(f); meta = json.loads(str(z["gv20_meta"])); P = b.pos.numpy()
            dk = LC.Deck(P, b.bc_mask_dof.numpy()); ld = np.flatnonzero(dk.loadable); side = dk.side[ld]
            xk = np.round(P[ld, 0], 4); grp = {}
            for q, (x, s) in enumerate(zip(xk, side)): grp.setdefault((x, s), []).append(q)
            Pm = np.zeros((len(ld), len(ld)))
            for g in grp.values(): Pm[np.ix_(g, g)] = 1.0 / len(g)
            p, top = M._geometry(meta["seed"]); lds = M.design_loads(p, top); lv = lds["live"]
            Fv = np.concatenate([lv["LANE"].reshape(-1, len(P)), (lv["LANE"][:, :1] + lv["VEH"].reshape(lv["VEH"].shape[0], -1, len(P))).reshape(-1, len(P))])
            Fv = -Fv[:, ld]; Fv = Fv[np.abs(Fv).sum(1) > 0]
            Fp = Fv @ Pm.T; e_out = ((Fv - Fp) ** 2).sum(1) / (Fv ** 2).sum(1)
            H = C.fe_unit(b, ld); Mt = b.member_index.shape[1]; nb = b.beam_index.shape[1]
            Aa, tA = b.beam_A.numpy(), b.member_A.numpy(); Wy, Wz = z["beam_Wy"].astype(float), z["beam_Wz"].astype(float)
            fe1 = K1.fe_of(b, 1); Ud = fe1.solve(G.zvec(fe1, z["dead_load_vec"][:, 2].astype(float)[None])); fl, Nt = fe1.forces(Ud)
            qd = np.concatenate([Nt[0], fe1.basic_orig(fl)[0].reshape(-1)])
            ut = lambda Q: F.util_true(Q[:, Mt:].reshape(len(Q), -1, 6), Q[:, :Mt], Aa, Wy, Wz, tA)[:, :nb][:, z["gv20_main_beam"].astype(bool)]
            U1 = ut(Fv @ H + qd[None]); U2 = ut(Fp @ H + qd[None]); Ul1 = ut(Fv @ H); Ul2 = ut(Fp @ H)
            err = np.abs(U1 - U2).max(1) / U1.max(1); err_live = np.abs(Ul1 - Ul2).max(1) / Ul1.max(1)
            rows.append(dict(k=k, n_g=meta["params"]["n_g"], n_dl=meta["n_dl"], e_out_med=float(np.median(e_out)), e_out_max=float(e_out.max()),
                             err_dl_med=float(np.median(err)), err_dl_max=float(err.max()), err_live_med=float(np.median(err_live)),
                             err_live_max=float(err_live.max()), gov_err_dl=float(abs(U1.max() - U2.max()) / U1.max())))
        out[st] = rows
        for ng in (2, 3, 4):
            R = [r for r in rows if r["n_g"] == ng]
            if R: print(st, ng, len(R), {k: round(float(np.median([r[k] for r in R])), 3) for k in ("e_out_med", "e_out_max", "err_dl_med", "err_dl_max", "err_live_max", "gov_err_dl")}, flush=True)
    json.dump(out, open(f"{G.Y2R}/pilot_L/gv20/lanes.json", "w"), indent=1)


if __name__ == "__main__":
    main()
