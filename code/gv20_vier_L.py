"""gv20 vier2: revised steel Vierendeel through / half-through bridge generator (homogeneous and heterogeneous). New file.
Old generator: structfm/physics/gen_vierendeel.py (+ code/gen_het.py); not modified, not imported for labels.

Topology (kept as the old family): two vertical Vierendeel frames (top and bottom chords + posts, all rigid beams), floor
beams (transverse beams) at every bottom panel point, top struts at every top panel point and single alternating truss
diagonals in the bottom and top planes. Changes: span U(40, 100) m; depth = span / U(7, 10); panel length ~ U(0.8, 1.3) x
depth (4-12 m, 6-16 panels); top struts and top bracing only if the depth clears the traffic gauge (depth >= h_cl ~
U(6, 7) m: 'through'); otherwise half-through ('pony': no top struts / top bracing, the top chord is stabilised by U-frame
action of posts and floor beams); end top struts are rigid box portal beams; welded box chords and posts, welded I floor
beams (box end floor beams), CHS bracing; mechanism-free bearings; HL-93 sizing for strength, live-load deflection and
elastic critical load factor >= 5 at Strength I.

Main members (governing set): chords, posts, end posts. Transverse (reported separately, beam_Mcorr): floor beams, end
floor beams, top struts, portals. Bracing: secondary.
"""
from __future__ import annotations
import copy, json, math, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gv20_common_L as G                                                   # noqa: E402
import arch19_fe_L as F                                                     # noqa: E402
from gv20_girder_L import het_factors                                       # noqa: E402

FAM = "vierendeel"
BEAM_ROLES = ["chord_top", "chord_bot", "post", "end_post", "cross", "end_cross", "strut", "portal"]
TRUSS_ROLES = ["brace_bot", "brace_top"]
ROLE_ID = {r: i for i, r in enumerate(BEAM_ROLES + TRUSS_ROLES)}
MAIN = ("chord_top", "chord_bot", "post", "end_post"); TRANSVERSE = ("cross", "end_cross", "strut", "portal")
HET_ROLE = {"chord_bot": 0, "chord_top": 1, "post": 2, "end_post": 2, "cross": 3, "end_cross": 3, "strut": 4, "portal": 4,
            "brace_bot": 11, "brace_top": 11}                                  # gen_het.ROLE_IDS
SPAN = (40.0, 100.0)
T_MIN, T_MAX = 0.012, 0.060; C_T = 80.0
ARR = (("full", "both"), ("half", "both"), ("full", "L"), ("half", "L"))


# ================================================================================================ geometry
def sample_params(rng):
    L = float(rng.uniform(*SPAN)); depth = float(np.clip(L / rng.uniform(7.0, 10.0), 3.5, 15.0))
    n_lanes = int(rng.choice([2, 3], p=[0.7, 0.3])); w_c = 3.5 * n_lanes + 2 * float(rng.uniform(0.5, 1.0))
    n_sw = int(rng.choice([0, 1, 2], p=[0.25, 0.25, 0.5])); w_sw = float(rng.uniform(1.5, 2.5)); edge = float(rng.uniform(0.6, 1.0))
    W = w_c + n_sw * w_sw + 2 * edge
    lam_t = float(np.clip(depth * rng.uniform(0.8, 1.3), 4.0, 12.0)); n = int(np.clip(round(L / lam_t), 6, 16))
    h_cl = float(rng.uniform(6.0, 7.0))
    p = dict(span=L, depth=depth, n_panels=n, n_lanes=n_lanes, w_c=w_c, n_sw=n_sw, w_sw=w_sw, edge=edge, width=W,
             sw_sides={0: (), 1: ("R",), 2: ("L", "R")}[n_sw], h_cl=h_cl, through=bool(depth >= h_cl),
             t_slab=float(rng.uniform(0.22, 0.30)), E=float(rng.choice(G.STEEL_E)))
    p["ch_ratio"] = float(rng.uniform(5.0, 8.0)); p["chb_ratio"] = float(rng.uniform(0.7, 1.1)); p["post_ratio"] = float(rng.uniform(1.0, 1.5))
    p["cross_ratio"] = float(rng.uniform(9.0, 13.0)); p["strut_ratio"] = float(rng.uniform(0.5, 0.8)); p["portal_ratio"] = float(rng.uniform(1.0, 1.4))
    p["P_frac"] = float(rng.uniform(*G.P_FRAC)); p["asym"] = float(rng.uniform(0.7, 1.3)); p["grad"] = float(rng.uniform(-0.3, 0.3))
    return p


def topology(p):
    n, L, W, d = p["n_panels"], p["span"], p["width"], p["depth"]; xs = np.linspace(0.0, L, n + 1); yL, yR = -W / 2, W / 2
    nodes, nid = [], {}
    def add(k, xyz): nid[k] = len(nodes); nodes.append(tuple(float(v) for v in xyz))
    for i, x in enumerate(xs):
        add(("L", "bot", i), (x, yL, 0.0)); add(("R", "bot", i), (x, yR, 0.0)); add(("L", "top", i), (x, yL, d)); add(("R", "top", i), (x, yR, d))
    beams, broles, trusses, troles = [], [], [], []
    def B(a, b, r): beams.append((nid[a], nid[b])); broles.append(r)
    def T(a, b, r): trusses.append((nid[a], nid[b])); troles.append(r)
    for s in ("L", "R"):
        for i in range(n): B((s, "bot", i), (s, "bot", i + 1), "chord_bot"); B((s, "top", i), (s, "top", i + 1), "chord_top")
        for i in range(n + 1): B((s, "top", i), (s, "bot", i), "end_post" if i in (0, n) else "post")
    for i in range(n + 1):
        B(("L", "bot", i), ("R", "bot", i), "end_cross" if i in (0, n) else "cross")
        if p["through"]: B(("L", "top", i), ("R", "top", i), "portal" if i in (0, n) else "strut")
    for i in range(n):
        a, b = (("L", "R") if i % 2 == 0 else ("R", "L"))
        T((a, "bot", i), (b, "bot", i + 1), "brace_bot")
        if p["through"]: T((a, "top", i), (b, "top", i + 1), "brace_top")
    supports = {nid[("L", "bot", 0)]: (1, 1, 1, 0, 0, 0), nid[("R", "bot", 0)]: (1, 0, 1, 0, 0, 0),
                nid[("L", "bot", n)]: (0, 1, 1, 0, 0, 0), nid[("R", "bot", n)]: (0, 0, 1, 0, 0, 0)}
    ids = np.array([[nid[("L", "bot", i)], nid[("R", "bot", i)]] for i in range(n + 1)])
    return dict(P=np.array(nodes), beams=beams, broles=broles, trusses=trusses, troles=troles, supports=supports, xs=xs,
                ys=np.array([yL, yR]), nid=nid, ids=ids, n=n)


# ================================================================================================ loads
def layout(p):
    y = -p["width"] / 2 + p["edge"]; fw = []
    if "L" in p["sw_sides"]: fw.append((y, y + p["w_sw"])); y += p["w_sw"]
    cw = (y, y + p["w_c"]); y += p["w_c"]
    if "R" in p["sw_sides"]: fw.append((y, y + p["w_sw"]))
    return cw, fw


def design_loads(p, top):
    N = len(top["P"]); g = G.Grid(top["xs"], top["ys"], top["ids"], N); W = p["width"]; L = p["span"]; cw, fw = layout(p)
    dc = g.area([(-W / 2, W / 2, p["t_slab"] * G.RHO_C)], 0.0, L) + g.line(-W / 2, G.BARRIER) + g.line(W / 2, G.BARRIER)
    dw = g.area([(-W / 2, W / 2, G.DW_KPA)], 0.0, L)
    xs = top["xs"]; n = top["n"]
    pats = [("full", [(0.0, L)])] + [(f"left{k}", [(0.0, xs[k])]) for k in range(1, n)] + [(f"right{k}", [(xs[k], L)]) for k in range(1, n)]
    xpos = np.linspace(0.0, L, 2 * n + 1)
    live = G.build_live(g, cw[0], cw[1], fw, pats, xpos)
    cfg = live["configs"]; n_dl = live["n_dl"]
    call = [i for i, c in enumerate(cfg) if c["side"] == "L" and c["k"] == n_dl][0]
    kL = max(1, sum(1 for i in range(n_dl) if cw[0] + G.DLANE * (i + 0.5) < 0.0))
    cL = [i for i, c in enumerate(cfg) if c["side"] == "L" and c["k"] == kL][0]
    # the four stability arrangements (unfactored LL + IM with m, + pedestrians on the loaded part)
    Q = []; info = []
    for xr, sd in ARR:
        c = call if sd == "both" else cL; segs = [(0.0, L)] if xr == "full" else [(0.0, L / 2)]
        xt = L / 2 if xr == "full" else L / 4; lanes = cfg[c]["lanes"]; m = cfg[c]["m"]
        f = m * (G.lane_vec(g, lanes, segs) + (1 + G.IM) * G.vehicle_vec(g, lanes, G.TRUCK, xt))
        f += G.ped_vec(g, [w for w in fw if sd == "both" or 0.5 * (w[0] + w[1]) < 0], segs)
        Q.append(f); info.append(dict(arr=f"{xr}_{sd}", lanes=cfg[c]["k"], m=m))
    sup = set(top["supports"]); loadable = np.array([k for k in top["ids"].ravel() if k not in sup])
    P_des = float(-Q[0].sum() / len(loadable))
    # floor beam deck bending (arch2 v2 formula, simply supported on the chords, span b, tributary lam)
    b = W; lam = L / n; m = G.mpf(n_dl)
    r = lambda Qa, s: Qa * max(0.0, (lam - s) / lam)
    R_live = max((1 + G.IM) * (145e3 + r(145e3, 4.3) + r(35e3, 4.3)), (1 + G.IM) * (110e3 + r(110e3, 1.2)))
    M_dc = p["t_slab"] * G.RHO_C * lam * b ** 2 / 8; M_dw = G.DW_KPA * lam * b ** 2 / 8
    M_ll = m * n_dl * (G.LANE_Q * lam * b / 8 + R_live * b / 4)
    M = G.G_DC * M_dc + G.G_DW * M_dw + G.G_LL * M_ll
    return dict(DC_deck=dc, DW=dw, live=live, grid=g, Q=np.array(Q), info=info, P_des=P_des, call=call, loadable=loadable,
                M_cross=M, M_parts=dict(dc=M_dc, dw=M_dw, ll=M_ll), cw=cw, fw=fw, defl_lim=1000.0 if fw else 800.0)


# ================================================================================================ sections
def init_state(p):
    return dict(t={r: T_MIN for r in BEAM_ROLES}, s=dict(cht=1.0, chb=1.0, b=1.0, post=1.0, end_post=1.0, cross=1.0, end_cross=1.0,
                strut=1.0, portal=1.0, brace=1.0))


def role_dims(p, st):
    s = st["s"]; d = p["depth"]; h_ch = d / p["ch_ratio"]; b_ch = max(0.4, p["chb_ratio"] * h_ch) * s["b"]
    h_c = max(0.6, p["width"] / p["cross_ratio"]) * s["cross"]; d_p = p["post_ratio"] * h_ch
    return dict(chord_top=(h_ch * s["cht"], b_ch, 1, False), chord_bot=(h_ch * s["chb"], b_ch, 1, False),
                post=(b_ch, d_p * s["post"], 1, True), end_post=(b_ch, 1.3 * d_p * s["end_post"], 1, True),
                cross=(h_c, max(0.3, 0.35 * h_c), 2, False), end_cross=(1.3 * h_c * s["end_cross"] / s["cross"], max(0.5, 0.45 * 1.3 * h_c), 1, False),
                strut=(max(0.4, p["strut_ratio"] * b_ch) * s["strut"],) * 2 + (1, False),
                portal=(max(0.6, p["portal_ratio"] * h_ch) * s["portal"], b_ch, 1, False))


def sec_of(h, b, kind, t, hfac=1.0, tfac=1.0):
    """Box (kind 1): plates c/t <= 80 (stiffened, arch2 rule), 12-60 mm; I (kind 2): arch2 cross-beam rule. h = extent along
    local z (posts: transverse width), b = extent along local y. het factors applied after the floors (arch2 v2)."""
    h = h * hfac
    if kind == 1:
        tf = min(max(T_MIN, t, b / C_T), 0.22 * h); tw = min(max(T_MIN, t, h / C_T), 0.22 * b)
        if tfac != 1.0: tf = float(np.clip(tf * tfac, 0.008, 0.22 * h)); tw = float(np.clip(tw * tfac, 0.008, 0.22 * b))
        return G.box(h, b, tf, tw)
    tf = max(0.015, t, b / 22.0); tw = max(0.010, h / 120.0)
    if tfac != 1.0: tf = float(np.clip(tf * tfac, 0.008, 0.3 * h)); tw = float(np.clip(tw * tfac, 0.006, 0.5 * b))
    return G.ish(h, b, tf, tw)


KEYS = ("A", "Iy", "Iz", "J", "Wy", "Wz", "h", "b", "tf", "tw", "kind")


def sections(p, top, st, H=None):
    dims = role_dims(p, st); nb = len(top["beams"]); S = {k: np.zeros(nb) for k in KEYS}; P = top["P"]
    for e, r in enumerate(top["broles"]):
        h, b, kind, _sw = dims[r]
        s = sec_of(h, b, kind, st["t"][r], H["hfac"][e] if H else 1.0, H["tfac"][e] if H else 1.0)
        for k in KEYS: S[k][e] = s[k]
    At = np.array([G.brace_area(np.linalg.norm(P[j] - P[i]), st["s"]["brace"]) for (i, j) in top["trusses"]])
    if H: At = At * H["afac"]
    return S, At


# ================================================================================================ evaluation
def evaluate(p, top, S, At, ld, n_sub=G.N_SUB_DESIGN, want_modes=True):
    E = p["E"]; nb = len(top["beams"]); fe = G.fe_model(top, S, At, E, 1)
    sw = G.self_weight(top["P"], top["beams"], top["trusses"], S["A"], At)
    Rdead, _ = G.responses(fe, np.vstack([sw + ld["DC_deck"], ld["DW"]])); Rd = G.G_DC * Rdead[0] + G.G_DW * Rdead[1]
    # stability: four Strength I arrangements
    uls = G.G_DC * (sw + ld["DC_deck"])[None] + G.G_DW * ld["DW"][None] + G.G_LL * ld["Q"]
    fe2 = G.fe_model(top, S, At, E, n_sub); U2 = fe2.solve(G.zvec(fe2, uls)); Nb2, Nt2 = fe2.axial_elements(U2)
    Nb2 = deck_braced(top, fe2, Nb2)
    alpha = np.zeros(len(uls)); types = []
    for c in range(len(uls)):
        lam, Phi = fe2.buckle(Nb2[c], Nt2[c], k=2, vecs=want_modes); alpha[c] = lam[0]
        types.append(fe2.classify(Phi[:, 0])["type"] if want_modes else "")
    amin = float(alpha.min()); amp = 1 / (1 - 1 / amin) if amin > 1.05 else 20.0
    HL = G.live_responses(fe, ld["live"])
    u, uc, arg = G.envelope(Rd, HL, ld["live"], nb, S["A"], S["Wy"], S["Wz"], At, amp, None, S["Iy"], S["Iz"])
    u_lin, _, _ = G.envelope(Rd, HL, ld["live"], nb, S["A"], S["Wy"], S["Wz"], At, 1.0, None)
    br = np.array(top["broles"]); cr = np.isin(br, ("cross", "end_cross")); fac = np.where(br == "end_cross", 0.5, 1.0)
    u_cross_extra = np.zeros(nb); u_cross_extra[cr] = ld["M_cross"] * fac[cr] / (G.FY * S["Wy"][cr])
    u_des = u.copy(); u_des[:nb] += u_cross_extra
    c = ld["call"]; ids = top["ids"]; VZ = HL["VEH_uz"][c, 0]; LZ = HL["LANE_uz"][c][:1]
    cand = np.vstack([VZ, (0.25 * VZ[None] + LZ[:, None]).reshape(-1, VZ.shape[-1])])
    defl = float((-cand[:, ids].mean(2)).max()) * ld["defl_lim"] / p["span"]
    return dict(u=u, u_des=u_des, u_lin=u_lin, u_code=uc, arg=arg, alpha=alpha, types=types, amp=amp, defl=defl, G_sw=sw,
                Rdead=Rdead, u_cross_extra=u_cross_extra)


DECK_BRACED = ("cross", "end_cross")


def deck_braced(top, fe, Nb):
    """Floor beams are continuously braced laterally by the deck slab (as the girder top flanges): their axial force is
    left out of K_g in the buckling analysis (otherwise their weak-axis lateral buckling under U-frame compression governs,
    which the slab prevents). Nb (K, n_el) element axial forces of the n_sub mesh."""
    m = np.isin(np.array(top["broles"])[fe.parent], DECK_BRACED); Nb = np.array(Nb, copy=True); Nb[..., m] = 0.0; return Nb


def role_max(top, u):
    br = np.array(top["broles"]); tr = np.array(top["troles"]); nb = len(br)
    d = {r: float(u[:nb][br == r].max()) for r in BEAM_ROLES if (br == r).any()}
    d.update({r: float(u[nb:][tr == r].max()) for r in TRUSS_ROLES if (tr == r).any()})
    return d


DIMKEY = {"chord_top": "cht", "chord_bot": "chb", "post": "post", "end_post": "end_post", "cross": "cross", "end_cross": "end_cross",
          "strut": "strut", "portal": "portal"}


def size(p, top, ld, max_it=80):
    st = init_state(p); hist = []
    for it in range(max_it):
        S, At = sections(p, top, st); ev = evaluate(p, top, S, At, ld); ru = role_max(top, ev["u_des"])
        amin = float(ev["alpha"].min()); mty = ev["types"][int(np.argmin(ev["alpha"]))]
        hist.append(dict(it=it, ru=ru, alpha=ev["alpha"].tolist(), type=mty, defl=ev["defl"], s=dict(st["s"])))
        stab_ok = amin >= G.ALPHA_T * 0.999; str_ok = all(v <= 1.0005 for v in ru.values()); d_ok = ev["defl"] <= 1.0005
        if stab_ok and str_ok and d_ok: return st, S, At, ev, dict(iterations=it + 1, hist=hist)
        for r, u in ru.items():
            if r in TRUSS_ROLES:
                if u > 1.0: st["s"]["brace"] *= min(1.4, u ** 0.5 * 1.02)
                continue
            if u > 1.0: st["t"][r] *= min(1.6, u ** 0.9 * 1.02)
            tmax = 0.05 if r == "cross" else T_MAX
            while st["t"][r] > tmax: st["s"][DIMKEY[r]] *= 1.12; st["t"][r] /= 1.12
        if not d_ok:
            f = min(1.15, ev["defl"] ** 0.35 * 1.01)
            for k in ("cht", "chb", "post", "end_post"): st["s"][k] *= f
        if not stab_ok:
            f = min(1.15, (G.ALPHA_T / max(amin, 0.05)) ** 0.5 * 1.01)
            if mty.startswith("OOP"):
                st["s"]["b"] *= f; st["s"]["brace"] *= f ** 1.5
                for k in ("strut", "portal", "end_post"): st["s"][k] *= f
                if not p["through"]: st["s"]["cross"] *= f; st["s"]["post"] *= f ** 0.5
            else:
                st["s"]["cht"] *= f; st["s"]["post"] *= f ** 0.5
        dims = role_dims(p, st)
        if dims["chord_top"][0] > p["depth"] / 2.5 or dims["chord_bot"][0] > p["depth"] / 2.5 or st["s"]["b"] > 3.0: return None
    return None


# ================================================================================================ sample
def mcorr(p, top, S, ld):
    """beam_Mcorr (nb, 4, 3) unfactored local My at [i, mid, j], arch2 v2 convention: comp 0 distributed steel self-weight of
    transverse members (fixed-end superposition); comps 1 / 2 / 3 deck DC / DW / HL-93 design live on floor beams (simply
    supported, mid-span; end floor beams half)."""
    P = top["P"]; nb = len(top["beams"]); M = np.zeros((nb, 4, 3)); b = p["width"]; mp = ld["M_parts"]
    for e, ((i, j), r) in enumerate(zip(top["beams"], top["broles"])):
        if r not in TRANSVERSE: continue
        Lm = np.linalg.norm(P[j] - P[i]); w = G.RHO_STEEL * S["A"][e] * (1 + G.KAPPA_B)
        M[e, 0] = [-w * Lm ** 2 / 12, w * Lm ** 2 / 24, -w * Lm ** 2 / 12]
        if r in ("cross", "end_cross"):
            fac = 0.5 if r == "end_cross" else 1.0
            M[e, 1, 1] = fac * mp["dc"]; M[e, 2, 1] = fac * mp["dw"]; M[e, 3, 1] = fac * mp["ll"]
    return M


def stored_pattern(p, top, ld):
    P = top["P"]; loadable = np.zeros(len(P), bool); loadable[ld["loadable"]] = True
    return G.stored_pattern_lines(P, loadable, p["span"], 0.0, p["P"], p["grad"], p["asym"], P[:, 1] > 1e-6)


def build(seed, base, variant, extra=None):
    p, top, ld, st, S, At, ev, info = base; E = p["E"]
    fz = stored_pattern(p, top, ld); dc = ev["G_sw"] + ld["DC_deck"]; dw = ld["DW"]
    nb = len(top["beams"]); br = np.array(top["broles"]); steel = -float(ev["G_sw"].sum()) / 9.81
    main = np.isin(br, MAIN)
    meta = dict(family="vier2", version="gv20", seed=int(seed), variant=variant, params=p, P_des=ld["P_des"], n_dl=ld["live"]["n_dl"],
                role_u=role_max(top, ev["u_des"]), role_u_lin=role_max(top, ev["u_lin"]), u_main_max=float(ev["u_des"][:nb][main].max()),
                u_code_env_max=float(ev["u_code"].max()), alpha=ev["alpha"].tolist(), mode_types=ev["types"], amp=ev["amp"],
                defl_ratio=ev["defl"], defl_lim=ld["defl_lim"], steel_t=steel / 1e3, steel_kg_m2=steel / (p["span"] * p["width"]),
                iterations=info.get("iterations"), econ=info.get("econ_evals"), econ_accepted=info.get("econ_accepted"),
                pre_econ=info.get("pre_econ"), loads=ld["info"], M_cross_uls=ld["M_cross"],
                dims={r: [float(S["h"][br == r][0]), float(S["b"][br == r][0])] for r in BEAM_ROLES if (br == r).any()},
                factors=dict(DC=G.G_DC, DW=G.G_DW, LL=G.G_LL, IM=G.IM), alpha_target=G.ALPHA_T)
    if extra: meta.update(extra)
    extras = {"dead_dc_vec": np.stack([0 * dc, 0 * dc, dc], 1).astype(np.float32), "dead_dw_vec": np.stack([0 * dw, 0 * dw, dw], 1).astype(np.float32),
              "arch2_P_des": np.array(ld["P_des"], np.float32), "beam_Mcorr": mcorr(p, top, S, ld).astype(np.float32),
              "gv20_beam_role": np.array([ROLE_ID[r] for r in top["broles"]], np.int64),
              "gv20_member_role": np.array([ROLE_ID[r] for r in top["troles"]], np.int64),
              "gv20_main_beam": main.astype(np.int8), "gv20_main_member": np.zeros(len(top["troles"]), np.int8)}
    hr = ([HET_ROLE[r] for r in top["broles"]], [HET_ROLE[r] for r in top["troles"]]) if variant == "het" else None
    sample, m2 = G.make_sample(top, S, At, E, fz, dc + dw, extras, meta, hr)
    if sample is None: return None
    return sample, m2


def _geometry(seed):
    rng = np.random.default_rng(seed); p = sample_params(rng); return p, topology(p)


def _design(seed):
    p, top = _geometry(seed); ld = design_loads(p, top); p["P_des"] = ld["P_des"]; p["P"] = p["P_frac"] * ld["P_des"]
    r = size(p, top, ld)
    if r is None: return None, "sizing infeasible (depth/width bound or no convergence)"
    st, S, At, ev, info = r; pre = dict(steel_t=-float(ev["G_sw"].sum()) / 9.81e3, alpha_min=float(ev["alpha"].min()), u_main=float(ev["u_des"].max()))
    st, S, At, ev, ei = economy(p, top, ld, st, S, At, ev); info.update(ei); info["pre_econ"] = pre
    return (p, top, ld, st, S, At, ev, info), None


ECON = [("s", "cht"), ("s", "chb"), ("s", "post"), ("s", "end_post"), ("s", "b"), ("s", "portal"), ("s", "strut"), ("s", "end_cross"),
        ("s", "brace"), ("t", "chord_top"), ("t", "chord_bot"), ("t", "post"), ("t", "end_post"), ("t", "cross"), ("t", "end_cross"),
        ("t", "portal"), ("t", "strut")]


def feasible(ev):
    return float(ev["u_des"].max()) <= 1.0005 and float(ev["alpha"].min()) >= G.ALPHA_T * 0.999 and ev["defl"] <= 1.0005


def economy(p, top, ld, st, S, At, ev, max_eval=100):
    """arch2 v2 economy pass: greedy x 0.92 on each dimension scale / plate thickness, kept if strength, deflection and
    alpha_cr >= 5 still hold; repeated passes until no move is accepted or max_eval evaluations."""
    n_eval = acc = 0
    while n_eval < max_eval:
        any_acc = False
        for kind, key in ECON:
            if n_eval >= max_eval: break
            if kind == "t" and key not in top["broles"]: continue
            if kind == "s" and key in ("portal", "strut") and not p["through"]: continue
            st2 = copy.deepcopy(st)
            if kind == "s":
                if st2["s"][key] <= 0.35: continue
                st2["s"][key] *= 0.92
            else:
                if st2["t"][key] <= T_MIN * 1.0001: continue
                st2["t"][key] = max(T_MIN, st2["t"][key] * 0.92)
            S2, At2 = sections(p, top, st2); ev2 = evaluate(p, top, S2, At2, ld); n_eval += 1
            if feasible(ev2) and -ev2["G_sw"].sum() < -ev["G_sw"].sum():
                st, S, At, ev = st2, S2, At2, ev2; any_acc = True; acc += 1
        if not any_acc: break
    return st, S, At, ev, dict(econ_evals=n_eval, econ_accepted=acc)


def het(seed, base, max_attempts=10, max_it=60):
    p, top, ld, st, S0, At0, ev0, info = base; nb = len(top["beams"]); br = np.array(top["broles"]); tr = np.array(top["troles"])
    srng = np.random.default_rng([seed, G.SECTION_STREAM])
    for attempt in range(1, max_attempts + 1):
        H = het_factors(srng, top); ok = False; n_rep = 0
        for it in range(max_it):
            S, At = sections(p, top, st, H); ev = evaluate(p, top, S, At, ld)
            ub, ut = ev["u_des"][:nb], ev["u_des"][nb:]; amin = float(ev["alpha"].min())
            if ub.max() <= 1.0 and ut.max() <= 1.0 and amin >= G.ALPHA_T * 0.999 and ev["defl"] <= 1.0: ok = True; break
            n_rep += 1
            bad = ub > 1.0; H["tfac"][bad] *= np.minimum(1.6, ub[bad] ** 0.9 * 1.02)
            badt = ut > 1.0; H["afac"][badt] *= np.minimum(1.6, ut[badt] * 1.02)
            if ev["defl"] > 1.0: H["tfac"][np.isin(br, MAIN)] *= min(1.15, ev["defl"] ** 0.5 * 1.01)
            if amin < G.ALPHA_T * 0.999:
                f = min(1.15, (G.ALPHA_T / max(amin, 0.05)) ** 0.5 * 1.01); ty = ev["types"][int(np.argmin(ev["alpha"]))]
                grp = ("chord_top", "post", "end_post", "strut", "portal") + (() if p["through"] else ("cross",)) if ty.startswith("OOP") else ("chord_top", "post")
                H["tfac"][np.isin(br, grp)] *= f
                if ty.startswith("OOP"): H["afac"][tr == "brace_top"] *= f
        if ok: break
    else:
        return None, attempt
    stats = G.het_logstats(S, At, S0, At0, top["broles"], top["troles"])
    return build(seed, (p, top, ld, st, S, At, ev, info), "het", dict(section_attempts=attempt, repair_iterations=n_rep, s_r=H["s_r"], **stats)), attempt


if __name__ == "__main__":
    for s in range(int(sys.argv[1]) if len(sys.argv) > 1 else 4):
        t = time.time(); base, why = _design(9_210_000_000 + s)
        if base is None: print(s, "REJ", why, f"{time.time() - t:.1f}s", flush=True); continue
        r = build(9_210_000_000 + s, base, "homog"); m = r[1]; t1 = time.time() - t
        rh, att = het(9_210_000_000 + s, base); pp = m["params"]
        print(s, f"L {pp['span']:.0f} d {pp['depth']:.1f} n {pp['n_panels']} W {pp['width']:.1f} {'thr' if pp['through'] else 'pony'} "
              f"alpha {min(m['alpha']):.2f} {m['mode_types'][int(np.argmin(m['alpha']))]} defl {m['defl_ratio']:.2f} umain {m['u_main_max']:.2f} "
              f"steel {m['steel_kg_m2']:.0f} it {m['iterations']} {t1:.1f}s | ru {({k: round(v, 2) for k, v in m['role_u'].items()})} "
              f"dims {({k: tuple(round(x, 2) for x in v) for k, v in m['dims'].items()})} | het {'ok' if rh else 'FAIL'} "
              f"{rh[1]['logratio_std_beams'] if rh else 0:.2f} {time.time() - t:.1f}s", flush=True)
