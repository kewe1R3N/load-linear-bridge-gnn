"""ds2 HL-93 evaluation-load generator (evaluation cases only; not used for training), all three families.
For a ds2 file: the generator's own HL-93 live vectors are rebuilt from the stored seed (every design-lane placement x lane
pattern x vehicle (truck / reversed truck / tandem) x position, + the two-truck pier case on continuous girders; unfactored,
LL + IM with m, pedestrians); their member responses are computed with the STORED sections through the loader's model
(arch19_check_L.fe_of = baselines-equivalent FE). For every main member the Strength I combination (1.25 DC + 1.5 DW + 1.75 LL)
that maximises its true utilisation is found; the distinct governing combinations, ranked by the utilisation they govern,
form the evaluation set (at most K). Each case gives fz_live, fz_service = DC + DW + LL and fz_strength (vertical nodal loads,
all nodes; loads on supported nodes go straight to the reactions).
usage (library): cases(file, K=12) -> list of dict ; CLI: ds2_hl93eval_L.py file
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import diag10_common_L as C
import arch19_check_L as K1
import arch19_fe_L as F
import gv20_common_L as G


def live_of(z):
    meta = json.loads(str(z["ds2_meta"])); fam = meta["family"]; seed = meta["seed"]
    if fam == "arch":
        import ds2_arch_L as M, arch19_gen_L as A
        p, top = A._geometry(seed); ld = M.design_loads(p, top)
    elif fam == "girder":
        import ds2_girder_L as M
        p, top = M._geometry(seed, meta["params"].get("zoned", False)); ld = M.design_loads(p, top)
    else:
        import gv20_vier_L as M
        p, top = M._geometry(seed); ld = M.design_loads(p, top)
    return fam, p, top, ld["live"]


def cases(f, K=12):
    z = np.load(f); b = C.load(f); fam, p, top, lv = live_of(z)
    assert np.allclose(top["P"], b.pos.numpy(), atol=1e-3)
    fe = K1.fe_of(b, 1); HL = G.live_responses(fe, lv); nb = b.beam_index.shape[1]
    dc = z["ds2_dead_dc_vec"][:, 2].astype(float); dw = z["ds2_dead_dw_vec"][:, 2].astype(float)
    Rdead, _ = G.responses(fe, np.vstack([dc, dw])); Rd = G.G_DC * Rdead[0] + G.G_DW * Rdead[1]
    A_, tA = b.beam_A.numpy(), b.member_A.numpy(); Wy, Wz = z["beam_Wy"].astype(float), z["beam_Wz"].astype(float)
    main = np.r_[z["ds2_main_beam"].astype(bool), z["ds2_main_member"].astype(bool)]
    C_, P_, N = lv["LANE"].shape; V, X = lv["VEH"].shape[1:3]; T = lv["TWO"].shape[1]
    best_u = np.full(main.sum(), -1.0); best_id = [None] * int(main.sum())
    for c in range(C_):
        Rl = HL["LANE"][c] + HL["PED"]; Rv = HL["VEH"][c].reshape(V * X, -1)
        R = (Rd[None, None] + G.G_LL * (Rl[:, None] + Rv[None])).reshape(P_ * V * X, -1)
        ids = [("veh", c, pp, v, x) for pp in range(P_) for v in range(V) for x in range(X)]
        if T: R = np.vstack([R, Rd[None] + G.G_LL * HL["TWO"][c]]); ids += [("two", c, t) for t in range(T)]
        u = G.util_rows(R, nb, A_, Wy, Wz, tA)[:, main]; am = u.argmax(0); um = u.max(0)
        for m in np.flatnonzero(um > best_u): best_u[m] = um[m]; best_id[m] = ids[am[m]]
    agg = {}
    for m, k in enumerate(best_id): agg[k] = max(agg.get(k, 0.0), best_u[m])
    out = []
    for k, ug in sorted(agg.items(), key=lambda kv: -kv[1])[:K]:
        if k[0] == "veh":
            _, c, pp, v, x = k; f_live = lv["LANE"][c, pp] + lv["PED"][pp] + lv["VEH"][c, v, x]
            d = dict(kind="hl93", config=lv["configs"][c]["side"] + str(lv["configs"][c]["k"]), pattern=lv["patterns"][pp], vehicle=lv["vehicles"][v], x=float(lv["xpos"][x]))
        else:
            _, c, t = k; f_live = lv["TWO"][c, t]; d = dict(kind="hl93_two_truck", config=lv["configs"][c]["side"] + str(lv["configs"][c]["k"]), pier=t + 1)
        d.update(u_strength_main=float(ug), fz_live=f_live, fz_service=dc + dw + f_live, fz_strength=G.G_DC * dc + G.G_DW * dw + G.G_LL * f_live)
        out.append(d)
    return out


if __name__ == "__main__":
    C.set_threads(1)
    for d in cases(sys.argv[1]): print({k: v for k, v in d.items() if not k.startswith("fz")})
