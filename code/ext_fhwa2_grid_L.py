"""External check, steps 1-2: 3D grillage models of FHWA-HIF-18-046 Example 2 and verification against the source. New file.

Model R (reference): girder nodes every 1 ft plus the true section-change points; cross-frames = shear-flexible (Timoshenko)
  equivalent beams with the source's Table 38 / 39 properties and the 65 % modulus (Table 40).
Model G (graph-compatible): nodes at the 27 cross-frame stations only; each panel gets the section covering most of its length;
  cross-frames = Euler beams with I_eff = I / (1 + Phi), Phi = 12 E I / (G Av L^2) (same differential-deflection stiffness).
Steel-only stiffness (decision D1). Loads: non-composite dead load DC1 of Table 35, per girder.
Reference values: 3D results of the source, Figures 214, 216, 217 (labels printed in the figures).
"""
from __future__ import annotations
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ext_fhwa2_common_L as C                                              # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eaai_v2", "external", "fhwa_ex2")
REF3D = dict(interior=dict(M_span1=2635.83, M_span2=2592.04, M_pier=-7081.75, d_span1=-2.32, d_span2=-3.25),
             exterior=dict(M_span1=2634.98, M_span2=2596.40, M_pier=-7002.53))
TINY = 1e-9


def panel_section(a_ft, b_ft):
    """Section covering most of [a, b]."""
    best, cov = None, -1.0
    for lo, hi, s in C.LAYOUT_FT:
        c = max(0.0, min(b_ft, hi) - max(a_ft, lo))
        if c > cov + 1e-12: best, cov = s, c
    return best


def xf_props(pier, euler):
    p = C.XF_PIER_FT if pier else C.XF_INT_FT
    A, I, Av = p["A"] * C.FT ** 2, p["I"] * C.FT ** 4, p["Av"] * C.FT ** 2; Lc = C.SPACING_FT * C.FT
    G = C.E_XF / (2 * (1 + C.NU)); phi = 12 * C.E_XF * I / (G * Av * Lc ** 2)
    return dict(A=A, I=I / (1 + phi) if euler else I, GAv=G * Av, phi=phi, G=G)


def build(kind):
    """kind 'R' or 'G'. Returns dict with fe, node ids ids[ix, j], xs (ft), girder element table, cross-frame table."""
    if kind == "R": xs = np.unique(np.r_[np.arange(0.0, C.L_FT + 1e-9, 1.0), C.CHANGES_FT, C.XS_FT])
    else: xs = C.XS_FT.copy()
    nx = len(xs); ids = np.arange(nx * C.N_G).reshape(nx, C.N_G)
    P = np.zeros((nx * C.N_G, 3)); P[:, 0] = np.repeat(xs, C.N_G) * C.FT; P[:, 1] = np.tile(C.YS_FT, nx) * C.FT
    beams, gird, xfr, timo = [], [], [], {}
    for j in range(C.N_G):
        for i in range(nx - 1):
            name = C.section_at(0.5 * (xs[i] + xs[i + 1])) if kind == "R" else panel_section(xs[i], xs[i + 1])
            s = C.isec(name); gird.append((len(beams), i, j, name))
            beams.append((ids[i, j], ids[i + 1, j], s["A"], C.E_S, C.G_S, s["J"], s["Iy"], s["Iz"]))
    for xst in C.XS_FT:
        i = int(np.argmin(abs(xs - xst))); pier = any(abs(xst - p) < 1e-6 for p in C.PIERS_FT)
        q = xf_props(pier, euler=(kind == "G"))
        for j in range(C.N_G - 1):
            e = len(beams); xfr.append((e, i, j, pier))
            beams.append((ids[i, j], ids[i, j + 1], q["A"], C.E_XF, q["G"], TINY, q["I"], TINY))
            if kind == "R": timo[e] = q["GAv"]
    bc = np.zeros((len(P), 6)); pid = [int(np.argmin(abs(xs - p))) for p in C.PIERS_FT]
    for k, i in enumerate(pid):
        bc[ids[i], 2] = 1; bc[ids[i], 1] = 1                                  # vertical and transverse at every bearing
        if k == 2: bc[ids[i], 0] = 1                                          # longitudinal at pier 2
    fe = C.make_fe(P, beams, bc, timo if kind == "R" else None)
    return dict(kind=kind, fe=fe, P=P, ids=ids, xs=xs, gird=gird, xfr=xfr, pid=pid, bc=bc)


def dc1(m):
    """Nodal vertical loads (N) of DC1 = self-weight + SIP forms + deck + haunch (line loads, by section) + cross-frame weights."""
    xs, ids = m["xs"], m["ids"]; x = xs * C.FT; f = np.zeros(len(m["P"]))
    for j in range(C.N_G):
        ext = j in (0, C.N_G - 1)
        for i in range(len(xs) - 1):
            s = C.section_at(0.5 * (xs[i] + xs[i + 1])) if m["kind"] == "R" else panel_section(xs[i], xs[i + 1])
            w = C.DEAD["sw"][s] + C.DEAD["sip"][ext] + C.DEAD["deck"][ext] + (C.DEAD["haunch_ext"] if ext else C.DEAD["haunch_int"])[s]
            W = w * C.KIP / C.FT * (x[i + 1] - x[i]); f[ids[i, j]] -= W / 2; f[ids[i + 1, j]] -= W / 2
        for xst in C.XS_FT:
            if any(abs(xst - p) < 1e-6 for p in C.PIERS_FT): continue
            f[ids[int(np.argmin(abs(xs - xst))), j]] -= C.DEAD["xf"][ext] * C.KIP
    return f


def girder_curves(m, U):
    """Bending moment (k-ft, sagging +) at the i-end of every girder element and deflection (in) at every node, per girder."""
    fe = m["fe"]; fl, _ = fe.forces(U); nx = len(m["xs"])
    M = np.zeros((C.N_G, nx)); cnt = np.zeros((C.N_G, nx))
    for e, i, j, _ in m["gird"]:
        M[j, i] += fl[0, e, 4]; cnt[j, i] += 1
        if i == nx - 2: M[j, nx - 1] = -fl[0, e, 10]; cnt[j, nx - 1] = 1
    M /= np.maximum(cnt, 1); d = U[0, 2::6][m["ids"]].T
    return M / (C.KIP * C.FT), d / C.IN


def summary(m, M, d):
    xs = m["xs"]; out = {}
    def at(x): return int(np.argmin(abs(xs - x)))
    s1 = (xs > 0) & (xs < 160); s2 = (xs > 160) & (xs < 370)
    for nm, j in (("exterior", 0), ("interior", 1)):
        out[nm] = dict(M_span1=float(M[j, s1].max()), x_M_span1=float(xs[s1][M[j, s1].argmax()]), M_span2=float(M[j, at(265.0)]),
                       M_pier=float(M[j, at(160.0)]), d_span1=float(d[j, s1].min()), d_span2=float(d[j, s2].min()),
                       M_at_0p4_span1=float(M[j, at(64.0)]) if m["kind"] == "R" else float(M[j, at(60.0)]))
    return out


def main():
    res = {}
    for kind in ("R", "G"):
        m = build(kind); fe = m["fe"]; f = dc1(m); Fext = np.zeros((1, fe.nd)); Fext[0, 2::6] = f
        U = fe.solve(Fext); R = C.reactions(fe, U, Fext)[0]
        Rz = R[2::6]; tot = float(Rz[m["bc"][:, 2] > 0].sum())
        resid = float(abs((fe._K @ U[0] - Fext[0])[fe.free]).max())
        M, d = girder_curves(m, U); s = summary(m, M, d)
        res[kind] = dict(nodes=int(len(m["P"])), beams=int(len(fe.L)), applied_k=float(-f.sum() / C.KIP), reactions_k=tot / C.KIP,
                         residual_N=resid, sym_M=float(abs(M - M[::-1, ::-1]).max()), sym_d=float(abs(d - d[::-1, ::-1]).max()),
                         xf_phi_int=xf_props(False, False)["phi"], xf_phi_pier=xf_props(True, False)["phi"],
                         xf_Ieff_int_m4=xf_props(False, True)["I"], xf_Ieff_pier_m4=xf_props(True, True)["I"], summary=s)
        np.savez(os.path.join(OUT, f"dc1_{kind}.npz"), xs=m["xs"], M=M, d=d)
    cmp = {}
    for g in ("interior", "exterior"):
        for k, ref in REF3D[g].items():
            cmp[f"{g}.{k}"] = dict(source_3D=ref, R=res["R"]["summary"][g][k], R_rel=res["R"]["summary"][g][k] / ref - 1,
                                   G=res["G"]["summary"][g][k], G_rel=res["G"]["summary"][g][k] / ref - 1)
    res["compare"] = cmp
    for kind in ("R", "G"): print(kind, {k: v for k, v in res[kind].items() if k != "summary"})
    for k, v in cmp.items(): print(f"{k:22s} source {v['source_3D']:9.2f}  R {v['R']:9.2f} ({100 * v['R_rel']:+.1f} %)  G {v['G']:9.2f} ({100 * v['G_rel']:+.1f} %)")
    json.dump(res, open(os.path.join(OUT, "check3d.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
