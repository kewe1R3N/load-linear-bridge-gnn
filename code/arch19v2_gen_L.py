"""arch19 v2 generator ('arch2 v2'). New file; arch19_gen_L.py (v1) is imported and NOT edited. In THIS process the v1
module's design hooks are re-pointed (A.sample_params, A.design_loads, A.GAMMA, F.RHO_STEEL) so that v1's topology, sizing,
OpenSees label code and sample writer are reused unchanged in logic. Do not import v1 and v2 generators in the same process
if v1 behaviour is needed.

Changes versus v1:
 1. Traffic: AASHTO LRFD HL-93 = design truck (35 + 145 + 145 kN, axle spacing 4.3 m / 4.3 m, wheels 1.8 m apart) + design
    lane load 9.3 kN/m over 3.0 m, IM = 33 % on the truck only, design lanes = INT(clear roadway / 3.6 m), multiple presence
    m = 1.20 / 1.00 / 0.85 / 0.65 for 1 / 2 / 3 / >3 loaded lanes, pedestrian 3.6 kPa on footways > 0.6 m wide (no m).
    Strength I: 1.25 DC + 1.50 DW + 1.75 (LL + IM). DC = steel (77.0 kN/m3 x A x (1 + kappa)) + slab (23.6 kN/m3) + parapets
    5 kN/m per side; DW = wearing surface 2.0 kPa. Four arrangements: (full | half span) x (all lanes | lanes on the L half),
    truck at mid-span (full) or quarter span (half) in every loaded lane. Lever rule transversely to the two tie lines (v1).
    The design tandem (2 x 110 kN at 1.2 m) is used only for the cross-beam check (it does not govern the arch for L >= 60 m).
 2. Span U(60, 150) m (v1 rejected every seed it lost above 150 m and was heavy there); economy pass after sizing.
 3. Stored generator pattern: P = U(0.3, 1.3) x P_des, P_des = unfactored HL-93 (full span, all lanes, with IM and m) total /
    number of loadable nodes (stored as arch2_P_des) - the same pattern shape (g, asym) as before.
 4. Extra stored fields: util_true / util_code (stored case), dead_dc_vec / dead_dw_vec, arch2_P_des, beam_Mcorr.
 5. Het: per-member factors on plate thickness AFTER the plate-slenderness floor (so the scatter is not absorbed), on depth,
    and on truss areas; sigma calibrated so that the within-role std of log A is about 0.39 after repair.
"""
from __future__ import annotations
import json, math, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arch19_fe_L as F                                                     # noqa: E402
import arch19_gen_L as A                                                    # noqa: E402

F.RHO_STEEL = 77.0e3          # 0.490 kcf
A.GAMMA = 1.25                # DC factor; DW and LL are carried by pre-scaling (see design_loads)
G_DC, G_DW, G_LL = 1.25, 1.50, 1.75
IM = 0.33
MPF = {1: 1.20, 2: 1.00, 3: 0.85}
RHO_C = 23.6e3                # 0.150 kcf reinforced normal-weight concrete
DW_KPA = 2.0e3
SPAN = (60.0, 150.0)
P_FRAC = (0.3, 1.3)
SIG_ROLE2, SIG_MEMBER2, SIG_DEPTH2 = 0.30, 0.30, 0.10
TRANSVERSE = ("cross", "end_cross", "rib_strut", "portal")


def mpf(k):
    return MPF.get(k, 0.65) if k > 0 else 0.0


def sample_params(rng):
    span = float(rng.uniform(*SPAN))
    hanger = "vertical"
    lam_t = float(rng.uniform(6.0, 13.0)); n_panels = int(np.clip(round(span / lam_t), 8, 20))
    n_lanes = int(rng.choice([2, 3, 4], p=[0.5, 0.3, 0.2]))
    w_c = 3.5 * n_lanes + 2 * float(rng.uniform(0.5, 1.0))
    n_sw = int(rng.choice([0, 1, 2], p=[0.25, 0.25, 0.5])); w_sw = float(rng.uniform(1.5, 2.5))
    edge = float(rng.uniform(0.6, 1.0)); width = w_c + n_sw * w_sw + 2 * edge
    p = dict(span=span, hanger=hanger, n_panels=n_panels, n_lanes=n_lanes, w_c=w_c, n_sw=n_sw, w_sw=w_sw, edge=edge, width=width,
             sw_sides={0: (), 1: ("R",), 2: ("L", "R")}[n_sw], f_ratio=float(rng.uniform(0.14, 0.20)), h_cl=float(rng.uniform(6.5, 8.0)),
             n_str=0, t_slab=float(rng.uniform(0.22, 0.30)), E=float(rng.choice(A.STEEL_E)))
    pr = A.PROP["vertical"]; split = float(rng.uniform(0.0, 1.0)); p["split"] = split
    p["h_rib"] = span / (pr["rib"][0] + split * (pr["rib"][1] - pr["rib"][0])); p["b_rib_ratio"] = float(rng.uniform(0.8, 1.4))
    p["h_tie"] = span / (pr["tie"][1] - split * (pr["tie"][1] - pr["tie"][0])); p["b_tie_ratio"] = float(rng.uniform(0.4, 0.7))
    p["cross_ratio"] = float(rng.uniform(9.0, 13.0)); p["str_ratio"] = float(rng.uniform(12.0, 18.0))
    p["strut_ratio"] = float(rng.uniform(0.5, 0.8)); p["portal_ratio"] = float(rng.uniform(1.0, 1.4))
    p["P_frac"] = float(rng.uniform(*P_FRAC)); p["asym"] = float(rng.uniform(0.7, 1.3)); p["grad"] = float(rng.uniform(-0.3, 0.3))
    p["P"] = np.nan                                                    # set from P_des in design_loads
    return p


def hl93(ld, p, xrange, side):
    """Unfactored HL-93 (LL + IM, with m) nodal loads and loaded-lane count for one arrangement."""
    L = p["span"]; xa, xb = (0.0, L) if xrange == "full" else (0.0, 0.5 * L); xt = 0.5 * L if xrange == "full" else 0.25 * L
    cw0, cw1 = ld.cw; n_dl = int(p["w_c"] // 3.6); lanes = [(cw0 + 3.6 * k, cw0 + 3.6 * (k + 1)) for k in range(n_dl)]
    yc = [0.5 * (a + b) for a, b in lanes]; loaded = [k for k in range(n_dl) if (side == "both" or yc[k] < 0.0)]
    m = mpf(len(loaded)); f = np.zeros(ld.N)
    for k in loaded:
        f += m * ld.area([(yc[k] - 1.5, yc[k] + 1.5, 9.3e3 / 3.0)], xa, xb)          # lane load 9.3 kN/m over 3.0 m
        for dx, Q in ((-4.3, 35e3), (0.0, 145e3), (4.3, 145e3)):                       # truck, centre axle at xt
            for dy in (-0.9, 0.9): f += m * (1 + IM) * ld.point(xt + dx, yc[k] + dy, Q / 2)
    for (y0, y1) in ld.fw:
        if (y1 - y0) > 0.6 and (side == "both" or 0.5 * (y0 + y1) < 0.0): f += ld.area([(y0, y1, 3.6e3)], xa, xb)
    return f, len(loaded), m


def design_loads(p, top):
    ld = A.Loads(p, top); p["_broles"] = top["broles"]; J = len(top["ys"]) - 1; xs = top["xs"]
    dc = ld.area([(-p["width"] / 2, p["width"] / 2, p["t_slab"] * RHO_C)], xs[0], xs[-1]) + ld.line(0, 5e3) + ld.line(J, 5e3)
    dw = ld.area([(-p["width"] / 2, p["width"] / 2, DW_KPA)], xs[0], xs[-1])
    Q = []; info = []
    for xr, sd in A.ARRANGEMENTS:
        f, k, m = hl93(ld, p, xr, sd); Q.append(f); info.append(dict(arr=f"{xr}_{sd}", lanes=k, m=m))
    Q = np.array(Q)
    sup = set(top["supports"]); loadable = np.array([n for (kd, i, j), n in top["nid"].items() if kd == "d" and n not in sup])
    P_des = float(-Q[0].sum() / len(loadable)); p["P_des"] = P_des; p["P"] = p["P_frac"] * P_des
    # cross beam (simply supported on the ties, span b, tributary lam): factored mid-span moment from deck dead + HL-93
    b = p["width"]; lam = p["span"] / p["n_panels"]; n_dl = int(p["w_c"] // 3.6); m = mpf(n_dl)
    r = lambda Qa, s: Qa * max(0.0, (lam - s) / lam)                                    # lever rule of neighbour axles
    R_truck = (1 + IM) * max(145e3 + r(145e3, 4.3) + r(35e3, 4.3), 0.0); R_tandem = (1 + IM) * (110e3 + r(110e3, 1.2))
    M_dead = G_DC * p["t_slab"] * RHO_C * lam * b ** 2 / 8 + G_DW * DW_KPA * lam * b ** 2 / 8
    M_live = G_LL * m * n_dl * (9.3e3 * lam * b / 8 + max(R_truck, R_tandem) * b / 4)
    M = M_dead + M_live
    # pre-scaling so that v1's evaluate (GAMMA = 1.25 on G_sw + G_deck and on Q) gives 1.25 DC + 1.5 DW + 1.75 LL
    return dict(G_deck=dc + (G_DW / G_DC) * dw, Q=(G_LL / G_DC) * Q, M_cross=M, obj=ld, DC_deck=dc, DW=dw, LL=Q, info=info,
                M_cross_parts=dict(dead=M_dead, live=M_live), P_des=P_des)


A.sample_params = sample_params; A.design_loads = design_loads


# ------------------------------------------------------------------------------------------------ economy pass
ECON_MOVES = [("s", "portal"), ("s", "rib_strut"), ("s", "rib_brace"), ("s", "end_cross"), ("s", "rib_b"), ("s", "rib_h"),
              ("s", "tie"), ("s", "cross"), ("t", "rib"), ("t", "tie"), ("t", "cross"), ("t", "end_cross"), ("t", "portal"), ("t", "rib_strut")]


def feasible(p, top, ev, At, st):
    nb = len(top["beams"]); tr = np.array(top["troles"]) == "hanger"
    uh = (ev["u_code"][nb:] * At / np.maximum(st["A_h"], 1e-12))[tr]
    return float(ev["u_des"][:nb].max()) <= 1.0005 and float(ev["alpha"].min()) >= A.ALPHA_T * 0.999 and float(uh.max()) <= A.U_HANGER * 1.001


def economy(p, top, ld, st, S, At, ev, max_eval=80):
    """Greedy downsizing: try x0.92 on each scale / thickness; keep if strength, hanger and alpha_cr >= target still hold.
    Repeats passes until no move is accepted or max_eval evaluations."""
    import copy
    n_eval = 0; acc = 0
    while n_eval < max_eval:
        any_acc = False
        for kind, key in ECON_MOVES:
            if n_eval >= max_eval: break
            st2 = copy.deepcopy(st)
            if kind == "s":
                if st2["s"][key] <= 0.5: continue
                st2["s"][key] *= 0.92
            else:
                if st2["t"][key] <= A.T_MIN_BOX * 1.0001: continue
                st2["t"][key] = max(A.T_MIN_BOX, st2["t"][key] * 0.92)
            S2, At2 = A.sections(p, top, st2); At2 = np.where(np.array(top["troles"]) == "hanger", st2["A_h"], At2)
            ev2 = A.evaluate(p, top, S2, At2, ld); n_eval += 1
            st2["A_h"] = A._hangers(top, ev2, At2); At2 = np.where(np.array(top["troles"]) == "hanger", st2["A_h"], At2)
            if feasible(p, top, ev2, At2, st2):
                st, S, At, ev = st2, S2, At2, ev2; any_acc = True; acc += 1
        if not any_acc: break
    ev = A.evaluate(p, top, S, At, ld)
    return st, S, At, ev, dict(econ_evals=n_eval, econ_accepted=acc)


def _design(seed, econ=True):
    p, top = A._geometry(seed)
    if p is None: return None, "geometry"
    ld = design_loads(p, top); r = A.size(p, top, ld)
    if r is None: return None, "sizing infeasible"
    st, S, At, ev, info = r
    pre = dict(alpha_min=float(ev["alpha"].min()), u_max=float(ev["u_des"].max()), steel_t=-float(ev["G_sw"].sum()) / 9.81e3)
    if econ:
        At = np.where(np.array(top["troles"]) == "hanger", st["A_h"], At)
        st, S, At, ev, ei = economy(p, top, ld, st, S, At, ev); info.update(ei)
    info["pre_econ"] = pre
    return (p, top, ld, st, S, At, ev, info), None


# ------------------------------------------------------------------------------------------------ extra fields
def mcorr(p, top, S, ld):
    """Analytic own-span bending (local My, N m) of the transverse members, UNFACTORED, at sections [i, mid, j]:
    comp 0 steel self-weight w = rho A (1 + kappa): fixed-end superposition on the lumped model, ends -wL^2/12, mid +wL^2/24;
    comp 1 deck DC (slab) and comp 2 deck DW on cross beams (simply supported, ends 0, mid w b^2/8; end cross beams half);
    comp 3 HL-93 design live (LL + IM, m, all lanes) on cross beams, mid-span (same formula as the design check, unfactored).
    Zero for all other members."""
    P = top["P"]; nb = len(top["beams"]); M = np.zeros((nb, 4, 3)); lam = p["span"] / p["n_panels"]; b = p["width"]
    n_dl = int(p["w_c"] // 3.6); m = mpf(n_dl)
    r = lambda Qa, s: Qa * max(0.0, (lam - s) / lam)
    Rl = max((1 + IM) * (145e3 + r(145e3, 4.3) + r(35e3, 4.3)), (1 + IM) * (110e3 + r(110e3, 1.2)))
    live = m * n_dl * (9.3e3 * lam * b / 8 + Rl * b / 4)
    for e, ((i, j), ro) in enumerate(zip(top["beams"], top["broles"])):
        if ro not in TRANSVERSE: continue
        Lm = np.linalg.norm(P[j] - P[i]); w = F.RHO_STEEL * S["A"][e] * (1 + A.KAPPA)
        M[e, 0] = [-w * Lm ** 2 / 12, w * Lm ** 2 / 24, -w * Lm ** 2 / 12]
        if ro in ("cross", "end_cross"):
            fac = 0.5 if ro == "end_cross" else 1.0
            M[e, 1, 1] = fac * p["t_slab"] * RHO_C * lam * Lm ** 2 / 8; M[e, 2, 1] = fac * DW_KPA * lam * Lm ** 2 / 8
            M[e, 3, 1] = fac * live * (Lm / b)
    return M


def add_fields(sample, p, top, S, At, ev, ld):
    """v2 extra fields and the corrected dead-load vector (unfactored DC + DW)."""
    E = p["E"]; dc = ev["G_sw"] + ld["DC_deck"]; dw = ld["DW"]
    sample["dead_dc_vec"] = np.stack([np.zeros_like(dc), np.zeros_like(dc), dc], 1).astype(np.float32)
    sample["dead_dw_vec"] = np.stack([np.zeros_like(dw), np.zeros_like(dw), dw], 1).astype(np.float32)
    sample["arch2_P_des"] = np.array(p["P_des"], np.float32)
    nb = len(top["beams"])
    qb = sample["beam_basic"].astype(float)[None]; tN = sample["member_N"].astype(float)[None]
    sample["util_true"] = F.util_true(qb, tN, S["A"], S["Wy"], S["Wz"], At)[0].astype(np.float32)
    sample["util_code"] = F.util_code(qb, tN, S["A"], S["Iy"], S["Iz"], At)[0].astype(np.float32)
    sample["beam_Mcorr"] = mcorr(p, top, S, ld).astype(np.float32)
    return sample


def build(seed, base, variant, extra=None):
    p, top, ld, st, S, At, ev, info = base
    meta = A.design_meta(p, top, st, ev, info, S, At, ld); meta.update(seed=int(seed), variant=variant, version="v2",
                                                                      P_des=p["P_des"], loads=ld["info"], econ=info.get("econ_evals"),
                                                                      econ_accepted=info.get("econ_accepted"), pre_econ=info.get("pre_econ"),
                                                                      M_cross_parts=ld["M_cross_parts"], factors=dict(DC=G_DC, DW=G_DW, LL=G_LL, IM=IM))
    if extra: meta.update(extra)
    ld_dead = dict(ld); ld_dead["G_deck"] = ld["DC_deck"] + ld["DW"]                   # stored dead = unfactored DC + DW
    sample, m2 = A.make_sample(p, top, S, At, ev, ld_dead, meta)
    if sample is None: return None
    sample = add_fields(sample, p, top, S, At, ev, ld)
    sample["arch2_meta"] = np.array(json.dumps(m2, default=A._js))
    return sample, m2


def sections_het(p, top, st, H):
    """Homog role sections with per-member factors applied AFTER the plate floor: tf, tw x tfac (>= 8 mm, <= 0.22 h / b),
    h x hfac; truss areas x afac (hangers handled by the caller)."""
    S, At = A.sections(p, top, st); nb = len(top["beams"])
    keys = ("A", "Iy", "Iz", "J", "Wy", "Wz", "h", "b", "tf", "tw", "kind")
    for e in range(nb):
        h = S["h"][e] * H["hfac"][e]; b = S["b"][e]; tf = S["tf"][e] * H["tfac"][e]; tw = S["tw"][e] * H["tfac"][e]
        if S["kind"][e] == 1:
            tf = float(np.clip(tf, 0.008, 0.22 * h)); tw = float(np.clip(tw, 0.008, 0.22 * b)); s = F.box(h, b, tf, tw)
        else:
            tf = float(np.clip(tf, 0.008, 0.3 * h)); tw = float(np.clip(tw, 0.006, 0.5 * b)); s = F.ish(h, b, tf, tw)
        for k in keys: S[k][e] = s[k]
    return S, At * H["afac"]


def het_factors(srng, top):
    roles = sorted(set(top["broles"]) | set(top["troles"])); nb, nt = len(top["beams"]), len(top["trusses"])
    s_r = dict(zip(roles, srng.normal(0.0, SIG_ROLE2, len(roles)))); s_m = srng.normal(0.0, SIG_MEMBER2, nb + nt)
    d_m = srng.normal(0.0, SIG_DEPTH2, nb)
    return dict(tfac=np.array([np.exp(s_r[r] + s_m[e]) for e, r in enumerate(top["broles"])]), hfac=np.exp(d_m),
                afac=np.array([np.exp(s_r[r] + s_m[nb + k]) for k, r in enumerate(top["troles"])]), s_r={r: float(v) for r, v in s_r.items()})


def het(seed, base, max_attempts=10, max_it=60):
    p, top, ld, st, S0, At0, ev0, info = base; nb = len(top["beams"])
    broles, troles = np.array(top["broles"]), np.array(top["troles"]); srng = np.random.default_rng([seed, A.SECTION_STREAM])
    for attempt in range(1, max_attempts + 1):
        H = het_factors(srng, top); ok = False; n_rep = 0
        for it in range(max_it):
            S, At = sections_het(p, top, st, H)
            At = np.where(troles == "hanger", At0 * H["afac"], At)
            ev = A.evaluate(p, top, S, At, ld)
            ub = ev["u_des"][:nb]; uh = ev["u_code"][nb:]; amin = float(ev["alpha"].min())
            bad_b = ub > 1.0; bad_h = (troles == "hanger") & (uh > A.U_HANGER)
            if not bad_b.any() and not bad_h.any() and amin >= A.ALPHA_T * 0.999: ok = True; break
            n_rep += 1
            H["tfac"][bad_b] *= np.minimum(1.6, ub[bad_b] ** 0.9 * 1.02); H["afac"][bad_h] *= np.minimum(1.6, uh[bad_h] / A.U_HANGER * 1.02)
            if amin < A.ALPHA_T * 0.999:
                f = min(1.15, (A.ALPHA_T / max(amin, 0.05)) ** 0.5 * 1.01); ty = ev["types"][int(np.argmin(ev["alpha"]))]
                grp = ("rib", "portal", "rib_strut") if ty.startswith("OOP") else ("rib", "tie")
                H["tfac"][np.isin(broles, grp)] *= f
                if ty.startswith("OOP"): H["afac"][troles == "rib_brace"] *= f
        if ok: break
    else:
        return None, attempt
    lr = {r_: float(np.std(np.log(S["A"][broles == r_]))) for r_ in A.BEAM_ROLES if (broles == r_).sum() > 1}
    lt = {r_: float(np.std(np.log(At[troles == r_]))) for r_ in A.TRUSS_ROLES if (troles == r_).sum() > 1}
    lall = float(np.std(np.log(S["A"] / S0["A"]))); ltall = float(np.std(np.log(At / At0)))
    base2 = (p, top, ld, st, S, At, ev, info)
    return build(seed, base2, "het", dict(section_attempts=attempt, repair_iterations=n_rep, s_r=H["s_r"], logA_std_within_role=lr,
                                          logA_std_truss_role=lt,
                                          logratio_std_beams=lall, logratio_std_truss=ltall)), attempt


if __name__ == "__main__":
    for s in range(int(sys.argv[1]) if len(sys.argv) > 1 else 4):
        t = time.time(); base, why = _design(9_190_000_000 + s)
        if base is None: print(s, "REJ", why); continue
        r = build(9_190_000_000 + s, base, "homog"); m = r[1]
        rh, att = het(9_190_000_000 + s, base)
        print(s, f"L {m['params']['span']:.0f} alpha {min(m['alpha']):.2f} (pre {m['pre_econ']['alpha_min']:.2f}) u {m['u_des_max']:.2f} steel {m['steel_kg_m2']:.0f} "
              f"econ {m['econ']}/{m['econ_accepted']} Pdes {m['P_des'] / 1e3:.0f} kN het {'ok' if rh else 'FAIL'} "
              f"{({k: round(v, 2) for k, v in rh[1]['logA_std_within_role'].items()} if rh else '')} {time.time() - t:.1f}s", flush=True)
