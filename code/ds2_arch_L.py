"""ds2 arch: arch2 v2 (arch19v2_gen_L, imported unchanged) with two unified changes, made by re-pointing hooks IN THIS PROCESS:
  1. sizing criterion = TRUE elastic-modulus utilisation u_true (amplified by 1/(1 - 1/alpha_cr) as before; + analytic
     cross-beam deck bending as before); arch2 v2 used max(u_code, u_true). u_code is still computed and stored.
  2. sizing live load = the full HL-93 moving-load envelope of gv20 (gv20_common_L.build_live / envelope): every design-lane
     placement (1..n_dl lanes packed from either kerb), lane-load patterns (full span and the shear patterns [0, x_k],
     [x_k, L] at every panel point), truck, reversed truck and tandem at 2n + 1 positions. Simple span: no two-truck case.
     The stability check (alpha_cr >= 5) keeps the four arch2 v2 arrangements (full / half span x all lanes / left lanes).
  Live-load deflection (L/800, L/1000 with footways; truck alone or 25 % truck + lane, mean of the two tie lines) is
  evaluated and stored; it is a constraint like for the other families (rib depth x f if violated).
Do not import together with code that needs arch19_gen_L / arch19v2_gen_L original behaviour.
"""
from __future__ import annotations
import json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arch19v2_gen_L as V                                                  # noqa: E402  (patches arch19_gen_L hooks)
import arch19_gen_L as A                                                    # noqa: E402
import arch19_fe_L as F                                                     # noqa: E402
import gv20_common_L as G                                                   # noqa: E402
import ds2_common_L as D                                                    # noqa: E402

FAM = "arch"
_orig_design_loads = V.design_loads
_orig_size = A.size


def design_loads(p, top):
    ld = _orig_design_loads(p, top); obj = ld["obj"]; L = p["span"]; xs = top["xs"]; n = len(xs) - 1
    g = G.Grid(xs, top["ys"], obj.ids, len(top["P"]))
    pats = [("full", [(0.0, L)])] + [(f"left{k}", [(0.0, xs[k])]) for k in range(1, n)] + [(f"right{k}", [(xs[k], L)]) for k in range(1, n)]
    live = G.build_live(g, obj.cw[0], obj.cw[1], obj.fw, pats, np.linspace(0.0, L, 2 * n + 1))
    call = [i for i, c in enumerate(live["configs"]) if c["side"] == "L" and c["k"] == live["n_dl"]][0]
    ld.update(live=live, grid=g, call=call, defl_lim=1000.0 if obj.fw else 800.0)
    return ld


def evaluate(p, top, S, At, ld, n_sub=A.N_SUB_DESIGN, want_modes=True):
    nb = len(top["beams"]); fe1 = A.fe_model(p, top, S, At, 1)
    G_sw = A.self_weight(top, S, At)
    Rdead, _ = G.responses(fe1, np.vstack([G_sw + ld["DC_deck"], ld["DW"]])); Rd = G.G_DC * Rdead[0] + G.G_DW * Rdead[1]
    uls = G.G_DC * (G_sw + ld["DC_deck"])[None] + G.G_DW * ld["DW"][None] + G.G_LL * ld["LL"]
    Ru, _ = G.responses(fe1, uls); Nt_uls = Ru[:, 6 * nb:]
    fe2 = A.fe_model(p, top, S, At, n_sub); U2 = fe2.solve(A.zvec(fe2, uls)); Nb2, Nt2 = fe2.axial_elements(U2)
    alpha = np.zeros(len(uls)); lam2 = np.zeros(len(uls)); types = []
    for c in range(len(uls)):
        lam, Phi = fe2.buckle(Nb2[c], Nt2[c], k=2, vecs=want_modes); alpha[c] = lam[0]; lam2[c] = lam[1]
        types.append(fe2.classify(Phi[:, 0])["type"] if want_modes else "")
    amin = float(alpha.min()); amp = 1 / (1 - 1 / amin) if amin > 1.05 else 20.0
    HL = G.live_responses(fe1, ld["live"])
    u, uc, _ = G.envelope(Rd, HL, ld["live"], nb, S["A"], S["Wy"], S["Wz"], At, amp, None, S["Iy"], S["Iz"])
    ud = u.copy()
    if ld.get("M_cross") is not None:
        br = np.array(top["broles"]); cr = np.isin(br, ("cross", "end_cross")); fac = np.where(br == "end_cross", 0.5, 1.0)
        ud[:nb][cr] += ld["M_cross"] * fac[cr] / (F.FY * S["Wy"][cr])
    c = ld["call"]; ids = ld["obj"].ids; VZ = HL["VEH_uz"][c, 0]; LZ = HL["LANE_uz"][c][:1]
    cand = np.vstack([VZ, (0.25 * VZ[None] + LZ[:, None]).reshape(-1, VZ.shape[-1])])
    defl = float((-cand[:, ids].mean(2)).max()) * ld["defl_lim"] / p["span"]
    return dict(u_des=ud, u_code=uc, u_true=u, u_true_lin=u / 1.0, u_code_c=None, alpha=alpha, alpha2=lam2, types=types, G_sw=G_sw,
                Nt=Nt_uls, qb=None, amp=np.full(len(uls), amp), defl=defl)


def size(p, top, ld, max_it=80, log=None):
    """v1 sizing loop + deflection: if the live-load deflection exceeds the limit, rib depth and tie x f, then re-size."""
    for _ in range(6):
        r = _orig_size(p, top, ld, max_it, log)
        if r is None: return None
        st, S, At, ev, info = r
        if ev["defl"] <= 1.0005: return r
        f = min(1.15, ev["defl"] ** 0.5 * 1.01); p["h_rib"] *= f; p["h_tie"] *= f ** 0.5; p["defl_rescaled"] = p.get("defl_rescaled", 0) + 1
    return None


_orig_feasible = V.feasible


def feasible(p, top, ev, At, st):
    return _orig_feasible(p, top, ev, At, st) and ev["defl"] <= 1.0005


A.evaluate = evaluate; V.design_loads = design_loads; A.size = size; V.feasible = feasible


def broles_troles(top):
    return list(top["broles"]), list(top["troles"])


def finalize(res, top, variant, seed):
    if res is None: return None
    sample, meta = res; br, tr = broles_troles(top)
    ev_extra = dict(version="ds2", sizing="u_true (amplified) <= 1; HL-93 moving-load envelope; alpha_cr >= 5 (4 arrangements); deflection")
    return D.finalize(sample, meta, FAM, br, tr, variant, ev_extra)


def design(seed):
    base, why = V._design(seed)
    if base is None: return None, why
    p, top, ld, st, S, At, ev, info = base
    info["defl"] = ev["defl"]
    return base, None


def build(seed, base, variant="homog"):
    r = V.build(seed, base, variant)
    if r is None: return None
    s, m = r; m["defl_ratio"] = base[6]["defl"]; return finalize((s, m), base[1], variant, seed)


def het(seed, base):
    r, att = V.het(seed, base)
    if r is None: return None, att
    return finalize(r, base[1], "het", seed), att


if __name__ == "__main__":
    for s in range(int(sys.argv[1]) if len(sys.argv) > 1 else 3):
        t = time.time(); base, why = design(D.SEED0["arch"] + s)
        if base is None: print(s, "REJ", why, flush=True); continue
        r = build(D.SEED0["arch"] + s, base); m = r[1]; rh, att = het(D.SEED0["arch"] + s, base)
        print(s, f"L {m['params']['span']:.0f} alpha {min(m['alpha']):.2f} u_true {m['u_true_max']:.2f} u_code {m['u_code_max']:.2f} defl {m['defl_ratio']:.2f} "
              f"steel {m['steel_kg_m2']:.0f} role_u {({k: round(v, 2) for k, v in m['role_u'].items()})} het {'ok' if rh else 'FAIL'} {time.time() - t:.1f}s", flush=True)
