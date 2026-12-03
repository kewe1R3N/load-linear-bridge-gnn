"""ds2 girder: copy of gv20_girder_L (girder2) with SECTION ZONING as a switch (p['zoned']). New file; gv20 files untouched.
Zoning (standard practice: flange plates change along the girder, depth constant): each girder element gets a zone from its
mid-point: 'pier' (within 0.20 L_i of an interior pier: hogging), 'end' (within 0.15 L_i of an abutment), 'span' (rest);
on decks with >= 3 girders exterior and interior girders are zoned separately. Each zone has its own flange (I) or plate
(box) thickness; depth h, flange width bf and web are common to the girder line set. Node / member count is unchanged:
zone boundaries snap to the existing stations; only member properties differ. Uniform variant: one zone (as gv20).
Output keys: ds2 neutral keys (ds2_common_L.finalize) + ds2_zone.
Original gv20 doc:
gv20 girder2: revised multi-girder steel grillage generator (homogeneous and heterogeneous). New file.
Old generator: structfm/physics/gen_girder.py (+ code/gen_het.py); not modified, not imported for labels.

Topology (kept as the old family): n_g longitudinal girder lines (beams) over n_x stations, transverse beams between adjacent
girders at every station (intermediate cross frames / diaphragms, heavier support diaphragms at the bearing lines), single
alternating full-width lateral truss diagonals in the deck plane, 1-3 continuous spans with all girders supported at every
bearing line. Changes: span per span restricted to 25-80 m (total length U(40, 200) m as before), station spacing from a
cross-frame spacing U(4.5, 8) m (n_x <= 30), girders inset from the deck edges at a realistic spacing with cantilever
overhangs, welded I (or rectangular box) girders, welded I diaphragms, CHS bracing, mechanism-free bearings, HL-93 sizing.

Main members (governing set): the longitudinal girders. Transverse (reported separately, beam_Mcorr own-span correction):
cross frames / diaphragms and support diaphragms. Bracing: secondary.
"""
from __future__ import annotations
import json, math, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gv20_common_L as G                                                   # noqa: E402
import ds2_common_L as D                                                    # noqa: E402
import arch19_fe_L as F                                                     # noqa: E402

FAM = "girder"
BEAM_ROLES = ["girder", "cross", "sup_cross"]; TRUSS_ROLES = ["lat_brace"]
ROLE_ID = {r: i for i, r in enumerate(BEAM_ROLES + TRUSS_ROLES)}
MAIN = ("girder",); TRANSVERSE = ("cross", "sup_cross")
HET_ROLE = {"girder": 9, "cross": 10, "sup_cross": 10, "lat_brace": 11}      # gen_het.ROLE_IDS (girder, floor_beam, bracing)
SPAN_I = (25.0, 80.0); L_TOT = (40.0, 200.0); NX_MAX = 30
DEFL_LIM = 800.0
COMPOSITE = False             # flagged option (not used in the pilot): transformed-section girder stiffness
TF_MAX, T_MAX_BOX = 0.080, 0.060
LAMF = 12.0                                      # ds2: AASHTO 6.10.2.2 proportion limit bf/(2 tf) <= 12 (gv20 used the compact limit ~9)
LAMPF = 0.38 * math.sqrt(2.0e11 / G.FY); LAMRF = 0.56 * math.sqrt(2.0e11 / (0.7 * G.FY))   # FLB compact / noncompact limits (6.10.8.2.2)


# ================================================================================================ geometry
def sample_params(rng):
    L = float(rng.uniform(*L_TOT)); ok = [n for n in (1, 2, 3) if SPAN_I[0] <= L / n <= SPAN_I[1]]
    n_spans = int(rng.choice(ok)); Li = L / n_spans
    lam_t = float(rng.uniform(4.5, 8.0)); n_per = max(4, int(round(Li / lam_t)))
    while n_per * n_spans > NX_MAX: n_per -= 1
    n_g = int(rng.integers(2, 5))
    s = float(rng.uniform(5.0, 7.0)) if n_g == 2 else float(rng.uniform(2.7, 4.2))
    e = float(rng.uniform(1.2, 2.2)) if n_g == 2 else float(rng.uniform(0.9, 1.6))
    W = (n_g - 1) * s + 2 * e
    kind = "box" if (Li >= 45.0 and n_g == 2 and rng.random() < 0.5) else "I"   # twin box girders only
    s_ft = s / 0.3048; t_slab = min(0.35, max(0.20, (s_ft + 10.0) / 30.0 * 0.3048)) + float(rng.uniform(0.0, 0.03))
    p = dict(span=L, n_spans=n_spans, span_i=Li, lam_t=lam_t, n_per=n_per, n_x=n_per * n_spans, n_g=n_g, spacing=s, overhang=e,
             width=W, kind=kind, t_slab=t_slab, E=float(rng.choice(G.STEEL_E)))
    cont = n_spans > 1
    p["h_ratio"] = float(rng.uniform(20.0, 30.0) if cont else rng.uniform(18.0, 27.0)) if kind == "I" else float(rng.uniform(25.0, 35.0))
    p["bf_ratio"] = float(rng.uniform(0.20, 0.30)); p["rw"] = float(rng.uniform(130.0, 150.0))   # ds2 (gv20: 0.25-0.35, 110-150)
    p["box_b_ratio"] = float(rng.uniform(0.5, 0.8))
    p["cross_ratio"] = float(rng.uniform(0.5, 0.75)); p["sup_ratio"] = float(rng.uniform(0.8, 0.9))
    p["P_frac"] = float(rng.uniform(*G.P_FRAC)); p["asym"] = float(rng.uniform(0.7, 1.3)); p["grad"] = float(rng.uniform(-0.3, 0.3))
    return p


def topology(p):
    n_x, n_g = p["n_x"], p["n_g"]; L = p["span"]; s = p["spacing"]
    xs = np.linspace(0.0, L, n_x + 1); ys = (np.arange(n_g) - (n_g - 1) / 2) * s
    nodes, nid = [], {}
    for i in range(n_x + 1):
        for j in range(n_g): nid[(i, j)] = len(nodes); nodes.append((float(xs[i]), float(ys[j]), 0.0))
    piers = [k * p["n_per"] for k in range(p["n_spans"] + 1)]; pset = set(piers)
    beams, broles, trusses, troles = [], [], [], []
    zone = []; xp = [xs[k] for k in piers]; ns = p["n_spans"]; Li = p["span_i"]
    for j in range(n_g):
        for i in range(n_x):
            beams.append((nid[(i, j)], nid[(i + 1, j)])); broles.append("girder")
            if not p.get("zoned"): zone.append(0); continue
            xm = 0.5 * (xs[i] + xs[i + 1]); k = min(int(np.searchsorted(xp, xm) - 1), ns - 1); dl, dr = xm - xp[k], xp[k + 1] - xm
            zl = (3 if dl <= 0.20 * Li else 2) if k > 0 else (1 if dl <= 0.15 * Li else 2)
            zr = (3 if dr <= 0.20 * Li else 2) if k < ns - 1 else (1 if dr <= 0.15 * Li else 2)
            z = 3 if 3 in (zl, zr) else (1 if 1 in (zl, zr) else 2)
            zone.append(z + (10 if (n_g >= 3 and 0 < j < n_g - 1) else 0))
    for i in range(n_x + 1):
        for j in range(n_g - 1): beams.append((nid[(i, j)], nid[(i, j + 1)])); broles.append("sup_cross" if i in pset else "cross"); zone.append(0)
    for i in range(n_x):
        if i % 2 == 0: trusses.append((nid[(i, 0)], nid[(i + 1, n_g - 1)]))
        else: trusses.append((nid[(i, n_g - 1)], nid[(i + 1, 0)]))
        troles.append("lat_brace")
    j0 = (n_g - 1) // 2; ifix = piers[0] if p["n_spans"] == 1 else piers[1]; supports = {}
    for ip in piers:
        for j in range(n_g):
            if ip == ifix: supports[nid[(ip, j)]] = (1, 1, 1, 0, 0, 0) if j == j0 else (1, 0, 1, 0, 0, 0)
            else: supports[nid[(ip, j)]] = (0, 1, 1, 0, 0, 0) if j == j0 else (0, 0, 1, 0, 0, 0)
    ids = np.array([[nid[(i, j)] for j in range(n_g)] for i in range(n_x + 1)])
    return dict(P=np.array(nodes), beams=beams, broles=broles, trusses=trusses, troles=troles, supports=supports, xs=xs, ys=ys,
                nid=nid, ids=ids, piers=piers, ifix=ifix, j0=j0, zone=zone)


# ================================================================================================ loads
def design_loads(p, top):
    N = len(top["P"]); g = G.Grid(top["xs"], top["ys"], top["ids"], N); W = p["width"]; L = p["span"]
    y0, y1 = -W / 2 + G.BARRIER_W, W / 2 - G.BARRIER_W
    dc = g.area([(-W / 2, W / 2, p["t_slab"] * G.RHO_C)], 0.0, L) + g.line(-W / 2 + G.BARRIER_W / 2, G.BARRIER) + g.line(W / 2 - G.BARRIER_W / 2, G.BARRIER)
    dw = g.area([(y0, y1, G.DW_KPA)], 0.0, L)
    xp = [top["xs"][k] for k in top["piers"]]; ns = p["n_spans"]
    pats = [("full", [(0.0, L)])] + [(f"span{k}", [(xp[k], xp[k + 1])]) for k in range(ns)] if ns > 1 else [("full", [(0.0, L)])]
    if ns >= 2: pats += [(f"pair{k}", [(xp[k], xp[k + 2])]) for k in range(ns - 1)]
    if ns == 3: pats += [("alt", [(xp[0], xp[1]), (xp[2], xp[3])])]
    two = []
    for k in range(1, ns):
        a = max(0.45 * p["span_i"], 11.8); two.append(([(xp[k - 1], xp[k + 1])], xp[k] - a, xp[k] + a))
    xpos = np.linspace(0.0, L, 2 * p["n_x"] + 1)
    live = G.build_live(g, y0, y1, [], pats, xpos, two)
    sup = set(top["supports"]); loadable = np.array([n for n in range(N) if n not in sup])
    call = [i for i, c in enumerate(live["configs"]) if c["side"] == "L" and c["k"] == live["n_dl"]][0]
    full = live["LANE"][call, 0] + live["VEH"][call, 0, len(xpos) // 2]
    P_des = float(-full.sum() / len(loadable))
    return dict(DC_deck=dc, DW=dw, live=live, grid=g, P_des=P_des, call=call, loadable=loadable, roadway=(y0, y1))


# ================================================================================================ sections
def init_state(p):
    Li = p["span_i"]; h = Li / p["h_ratio"]
    st = dict(h=h, bf=max(0.30, p["bf_ratio"] * h, h / 6), tfz={}, hc=p["cross_ratio"] * h, tfc=0.0,
              hs=p["sup_ratio"] * h, tfs=0.0, sb=1.0)
    return st


def girder_sec(p, st, hfac=1.0, tfac=1.0, zone=0):
    h = st["h"] * hfac; tz = st["tfz"].get(zone, 0.0)
    if p["kind"] == "I":
        tw = max(0.010, h / p["rw"]); bf = max(st["bf"], h / 6, 0.30); tf = max(tz, bf / (2 * LAMF), 1.1 * tw, 0.016)
        if tfac != 1.0: tf = float(np.clip(tf * tfac, 0.008, 0.3 * h)); tw = float(np.clip(tw * tfac, 0.006, 0.5 * bf))
        return G.ish(h, bf, tf, tw)
    b = max(0.8, p["box_b_ratio"] * h); tf = max(0.012, tz, b / 80.0); tw = max(0.012, tz, h / 80.0)
    tf, tw = min(tf, 0.22 * h), min(tw, 0.22 * b)
    if tfac != 1.0: tf = float(np.clip(tf * tfac, 0.008, 0.22 * h)); tw = float(np.clip(tw * tfac, 0.008, 0.22 * b))
    return G.box(h, b, tf, tw)


def cross_sec(h, t, hfac=1.0, tfac=1.0):
    """ds2: light solid-web equivalent of a cross-frame / diaphragm (depth as before, bf = max(0.15, 0.15 h), tw >= h/150,
    tf >= max(bf/24, 10 mm)); gv20 used bf = 0.3 h, tw >= h/120, tf >= 12 mm (minimum-governed, u ~ 0.04)."""
    h = h * hfac; bf = max(0.15, 0.15 * h); tw = max(0.008, h / 150.0); tf = max(t, bf / (2 * LAMF), 0.010)
    if tfac != 1.0: tf = float(np.clip(tf * tfac, 0.008, 0.3 * h)); tw = float(np.clip(tw * tfac, 0.006, 0.5 * bf))
    return G.ish(h, bf, tf, tw)


KEYS = ("A", "Iy", "Iz", "J", "Wy", "Wz", "h", "b", "tf", "tw", "kind")


def sections(p, top, st, H=None):
    nb = len(top["beams"]); S = {k: np.zeros(nb) for k in KEYS}; P = top["P"]
    for e, r in enumerate(top["broles"]):
        hf = H["hfac"][e] if H else 1.0; tf = H["tfac"][e] if H else 1.0
        if r == "girder": s = girder_sec(p, st, hf, tf, top["zone"][e])
        elif r == "cross": s = cross_sec(st["hc"], st["tfc"], hf, tf)
        else: s = cross_sec(st["hs"], st["tfs"], hf, tf)
        for k in KEYS: S[k][e] = s[k]
    At = np.array([G.brace_area(np.linalg.norm(P[j] - P[i]), st["sb"]) for (i, j) in top["trusses"]])
    if H: At = At * H["afac"]
    return S, At


def rho_ltb(p, top, S):
    """AASHTO LRFD 6.10.8.2.3 compression-flange lateral-torsional buckling factor Fnc / Fyc (Cb = 1, Rb = Rh = 1) for the
    bottom flange of I-girders in negative bending, unbraced length = cross-frame spacing. 1 for boxes / other members."""
    E = p["E"]; Lb = p["span"] / p["n_x"]; rho = np.ones(len(top["beams"]))
    for e, r in enumerate(top["broles"]):
        if r != "girder" or S["kind"][e] != 2: continue
        h, bf, tf, tw = S["h"][e], S["b"][e], S["tf"][e], S["tw"][e]; Dc = 0.5 * (h - 2 * tf)
        rt = bf / math.sqrt(12 * (1 + Dc * tw / (3 * bf * tf))); Lp = rt * math.sqrt(E / G.FY); Lr = math.pi * rt * math.sqrt(E / (0.7 * G.FY))
        if Lb <= Lp: rho[e] = 1.0
        elif Lb <= Lr: rho[e] = 1 - 0.3 * (Lb - Lp) / (Lr - Lp)
        else: rho[e] = min(1.0, math.pi ** 2 * E / (Lb / rt) ** 2 / G.FY)
    return rho


# ================================================================================================ evaluation
def rho_flb(top, S):
    """AASHTO 6.10.8.2.2 flange local buckling factor Fnc / Fyc (Rb = Rh = 1, Fyr = 0.7 Fyc) for I-girder flanges with
    lambda_pf < bf / 2tf <= 12 (noncompact). Applied in design to both flanges (conservative in sagging)."""
    r = np.ones(len(top["beams"]))
    for e, ro in enumerate(top["broles"]):
        if ro != "girder" or S["kind"][e] != 2: continue
        lf = S["b"][e] / (2 * S["tf"][e])
        if lf > LAMPF: r[e] = 1 - 0.3 * (lf - LAMPF) / (LAMRF - LAMPF)
    return r


def evaluate(p, top, S, At, ld):
    E = p["E"]; fe = G.fe_model(top, S, At, E, 1); nb = len(top["beams"])
    sw = G.self_weight(top["P"], top["beams"], top["trusses"], S["A"], At)
    Rdead, _ = G.responses(fe, np.vstack([sw + ld["DC_deck"], ld["DW"]]))
    Rd = G.G_DC * Rdead[0] + G.G_DW * Rdead[1]
    HL = G.live_responses(fe, ld["live"]); rho = rho_ltb(p, top, S); rf = rho_flb(top, S)
    rho_h = np.minimum(rho, rf) / rf                                   # hogging capacity = min(LTB, FLB) with W pre-scaled by FLB
    u, uc, arg = G.envelope(Rd, HL, ld["live"], nb, S["A"], S["Wy"] * rf, S["Wz"], At, 1.0, rho_h, S["Iy"], S["Iz"])
    # live-load deflection (AASHTO 3.6.1.3.2: truck alone or 25 % truck + lane, all lanes, IM, m; girders deflect equally)
    c = ld["call"]; ids = top["ids"]; VZ = HL["VEH_uz"][c, 0]; LZ = HL["LANE_uz"][c]
    cand = np.vstack([VZ, (0.25 * VZ[None] + LZ[:, None]).reshape(-1, VZ.shape[-1])])
    dmean = -cand[:, ids].mean(2)                                             # (K, n_x + 1) station mean deflection
    piers = top["piers"]; dr = 0.0
    for k in range(p["n_spans"]):
        a, b = piers[k], piers[k + 1]; Li = top["xs"][b] - top["xs"][a]
        dr = max(dr, float(dmean[:, a:b + 1].max()) * DEFL_LIM / Li)
    return dict(u=u, u_code=uc, arg=arg, defl=dr, rho=np.minimum(rho, rf), rho_ltb=rho, rho_flb=rf, G_sw=sw, Rdead=Rdead)


def role_max(top, u):
    br = np.array(top["broles"]); nb = len(br)
    d = {r: float(u[:nb][br == r].max()) for r in BEAM_ROLES if (br == r).any()}
    d["lat_brace"] = float(u[nb:].max()) if len(u) > nb else 0.0
    return d


def size(p, top, ld, max_it=60, st0=None):
    import copy
    st = init_state(p) if st0 is None else copy.deepcopy(st0); hist = []
    for it in range(max_it):
        S, At = sections(p, top, st); ev = evaluate(p, top, S, At, ld); ru = role_max(top, ev["u"])
        hist.append(dict(it=it, ru=ru, defl=ev["defl"], h=st["h"]))
        if all(v <= 1.0005 for v in ru.values()) and ev["defl"] <= 1.0005:
            return st, S, At, ev, dict(iterations=it + 1, hist=hist)
        br_ = np.array(top["broles"]); zn = np.array(top["zone"]); ug = ev["u"][:len(br_)]; isI = p["kind"] == "I"
        for zk in sorted(set(zn[br_ == "girder"].tolist())):
            sel = (br_ == "girder") & (zn == zk); u = float(ug[sel].max()); e0 = int(np.flatnonzero(sel)[0])
            if u <= 1.0: continue
            cur = S["tf"][e0] if isI else S["tw"][e0]
            st["tfz"][zk] = max(st["tfz"].get(zk, 0.0), cur) * min(1.6, u ** 0.9 * 1.02)
        tmax = TF_MAX if isI else T_MAX_BOX
        while max(st["tfz"].values(), default=0.0) > tmax:
            if isI and st["bf"] < 0.45 * st["h"]: f = 1.15; st["bf"] *= f
            else: f = 1.08 if isI else 1.12; st["h"] *= f
            st["tfz"] = {k: v / f for k, v in st["tfz"].items()}
        if ev["defl"] > 1.0005: st["h"] *= min(1.15, ev["defl"] ** 0.5 * 1.01)
        for r, hk, tk in (("cross", "hc", "tfc"), ("sup_cross", "hs", "tfs")):
            if ru.get(r, 0) > 1.0:
                e = top["broles"].index(r); st[tk] = max(st[tk], S["tf"][e]) * min(1.6, ru[r] ** 0.9 * 1.02)
                while st[tk] > 0.05: st[hk] *= 1.10; st[tk] /= 1.10
        st["hc"] = max(st["hc"], p["cross_ratio"] * st["h"]); st["hs"] = max(st["hs"], p["sup_ratio"] * st["h"])
        if ru["lat_brace"] > 1.0: st["sb"] *= min(1.4, ru["lat_brace"] ** 0.5 * 1.02)
        if st["h"] > p["span_i"] / 8: return None
    return None


# ================================================================================================ sample
def mcorr(p, top, S):
    """beam_Mcorr (nb, 4, 3) unfactored local My at [i, mid, j] (arch2 v2 convention): comp 0 = distributed steel self-weight
    of transverse members (fixed-end superposition -wL^2/12, +wL^2/24); comps 1-3 (deck DC / DW / live own-span bending) are 0:
    the deck reaches the girder lines by the lever rule, the diaphragms carry no deck load in this idealisation."""
    P = top["P"]; nb = len(top["beams"]); M = np.zeros((nb, 4, 3))
    for e, ((i, j), r) in enumerate(zip(top["beams"], top["broles"])):
        if r not in TRANSVERSE: continue
        Lm = np.linalg.norm(P[j] - P[i]); w = G.RHO_STEEL * S["A"][e] * (1 + G.KAPPA_B)
        M[e, 0] = [-w * Lm ** 2 / 12, w * Lm ** 2 / 24, -w * Lm ** 2 / 12]
    return M


def stored_pattern(p, top, ld):
    P = top["P"]; loadable = np.zeros(len(P), bool); loadable[ld["loadable"]] = True
    side_R = np.array([j >= p["n_g"] / 2 for (i, j) in sorted(top["nid"], key=lambda k: top["nid"][k])])
    return G.stored_pattern_lines(P, loadable, p["span"], 0.0, p["P"], p["grad"], p["asym"], side_R)


def build(seed, base, variant, extra=None):
    p, top, ld, st, S, At, ev, info = base; E = p["E"]
    fz = stored_pattern(p, top, ld); dc = ev["G_sw"] + ld["DC_deck"]; dw = ld["DW"]
    nb = len(top["beams"]); br = np.array(top["broles"]); u = ev["u"]
    steel = -float(ev["G_sw"].sum()) / 9.81
    meta = dict(family="girder2", version="gv20", seed=int(seed), variant=variant, params=p, P_des=ld["P_des"],
                n_dl=ld["live"]["n_dl"], role_u=role_max(top, u), u_main_max=float(u[:nb][br == "girder"].max()),
                u_code_env_max=float(ev["u_code"].max()), defl_ratio=ev["defl"], rho_ltb_min=float(ev["rho"].min()),
                steel_t=steel / 1e3, steel_kg_m2=steel / (p["span"] * p["width"]), iterations=info.get("iterations"),
                dims=dict(girder=[float(S["h"][0]), float(S["b"][0]), float(S["tf"][0]), float(S["tw"][0])],
                          h_over_span_i=float(S["h"][0] / p["span_i"])),
                factors=dict(DC=G.G_DC, DW=G.G_DW, LL=G.G_LL, IM=G.IM), defl_lim=DEFL_LIM, composite=COMPOSITE)
    if extra: meta.update(extra)
    extras = {"dead_dc_vec": np.stack([0 * dc, 0 * dc, dc], 1).astype(np.float32), "dead_dw_vec": np.stack([0 * dw, 0 * dw, dw], 1).astype(np.float32),
              "arch2_P_des": np.array(ld["P_des"], np.float32), "beam_Mcorr": mcorr(p, top, S).astype(np.float32),
              "gv20_beam_role": np.array([ROLE_ID[r] for r in top["broles"]], np.int64),
              "gv20_member_role": np.array([ROLE_ID[r] for r in top["troles"]], np.int64),
              "gv20_main_beam": np.array([r in MAIN for r in top["broles"]], np.int8),
              "gv20_main_member": np.zeros(len(top["troles"]), np.int8)}
    hr = ([HET_ROLE[r] for r in top["broles"]], [HET_ROLE[r] for r in top["troles"]]) if variant == "het" else None
    g = br == "girder"; zn = np.array(top["zone"])
    meta.update(version="ds2", family="girder", zoned=bool(p.get("zoned")), u_girder_mean=float(u[:nb][g].mean()), u_girder_max=float(u[:nb][g].max()),
                zone_tf={int(z): float(np.median(S["tf"][g & (zn == z)])) for z in sorted(set(zn[g].tolist()))},
                zone_u_max={int(z): float(u[:nb][g & (zn == z)].max()) for z in sorted(set(zn[g].tolist()))},
                girder_weight_t=float(G.RHO_STEEL * (1 + G.KAPPA_B) * (S["A"][g] * np.linalg.norm(top["P"][[j for i, j in top["beams"]]] - top["P"][[i for i, j in top["beams"]]], axis=1)[g]).sum() / 9.81e3))
    sample, m2 = G.make_sample(top, S, At, E, fz, dc + dw, extras, meta, None)
    if sample is None: return None
    return D.finalize(sample, m2, "girder", top["broles"], top["troles"], variant, zone=top["zone"])


def _geometry(seed, zoned=False):
    rng = np.random.default_rng(seed); p = sample_params(rng); p["zoned"] = bool(zoned); return p, topology(p)


def _design(seed, zoned=False):
    p, top = _geometry(seed, zoned); ld = design_loads(p, top); p["P_des"] = ld["P_des"]; p["P"] = p["P_frac"] * ld["P_des"]
    r = size(p, top, ld)
    if r is None: return None, "sizing infeasible (depth bound or no convergence)"
    r, ei = economy(p, top, ld, r); r[4]["econ"] = ei
    return (p, top, ld) + tuple(r), None


def economy(p, top, ld, r, max_steps=6):
    """Depth economy: try girder depth x 0.94 and x 1.06 (re-sizing the plates from the minimum); keep a step if it is
    feasible and lighter, continue in that direction. Depth bounded by span_i / 12 (deeper is not used in practice)."""
    acc = 0; n = 0
    for f in (0.94, 1.06):
        for _ in range(max_steps):
            st = dict(r[0]); st["h"] *= f
            if st["h"] > p["span_i"] / 12: break
            st["bf"] = max(0.30, p["bf_ratio"] * st["h"], st["h"] / 6); st["tfz"] = {}
            r2 = size(p, top, ld, st0=st); n += 1
            if r2 is None or r2[0]["h"] > st["h"] * 1.0001 or -r2[3]["G_sw"].sum() >= -r[3]["G_sw"].sum() * 0.995: break
            r = r2; acc += 1
    return r, dict(evals=n, accepted=acc)


def het_factors(srng, top):
    roles = sorted(set(top["broles"]) | set(top["troles"])); nb, nt = len(top["beams"]), len(top["trusses"])
    s_r = dict(zip(roles, srng.normal(0.0, G.SIG_ROLE, len(roles)))); s_m = srng.normal(0.0, G.SIG_MEMBER, nb + nt)
    d_m = srng.normal(0.0, G.SIG_DEPTH, nb)
    return dict(tfac=np.array([np.exp(s_r[r] + s_m[e]) for e, r in enumerate(top["broles"])]), hfac=np.exp(d_m),
                afac=np.array([np.exp(s_r[r] + s_m[nb + k]) for k, r in enumerate(top["troles"])]), s_r={r: float(v) for r, v in s_r.items()})


def het(seed, base, max_attempts=10, max_it=60):  # noqa (gv20 scheme)
    """Per-member factors (arch2 v2 scheme) on plate thickness after the plate floors, on depth and on truss areas; repair:
    members with u > 1 thickened, deflection > limit -> all girder depths x f."""
    p, top, ld, st, S0, At0, ev0, info = base; nb = len(top["beams"]); br = np.array(top["broles"])
    srng = np.random.default_rng([seed, G.SECTION_STREAM])
    for attempt in range(1, max_attempts + 1):
        H = het_factors(srng, top); ok = False; n_rep = 0
        for it in range(max_it):
            S, At = sections(p, top, st, H); ev = evaluate(p, top, S, At, ld)
            ub, ut = ev["u"][:nb], ev["u"][nb:]
            if ub.max() <= 1.0 and (ut.max() if len(ut) else 0) <= 1.0 and ev["defl"] <= 1.0: ok = True; break
            n_rep += 1
            bad = ub > 1.0; H["tfac"][bad] *= np.minimum(1.6, ub[bad] ** 0.9 * 1.02)
            badt = ut > 1.0; H["afac"][badt] *= np.minimum(1.6, ut[badt] * 1.02)
            if ev["defl"] > 1.0: H["hfac"][br == "girder"] *= min(1.10, ev["defl"] ** 0.5 * 1.01)
        if ok: break
    else:
        return None, attempt
    stats = G.het_logstats(S, At, S0, At0, top["broles"], top["troles"])
    base2 = (p, top, ld, st, S, At, ev, info)
    return build(seed, base2, "het", dict(section_attempts=attempt, repair_iterations=n_rep, s_r=H["s_r"], **stats)), attempt


if __name__ == "__main__":
    for s in range(int(sys.argv[1]) if len(sys.argv) > 1 else 4):
        t = time.time(); base, why = _design(9_200_000_000 + s, zoned=len(sys.argv) > 2)
        if base is None: print(s, "REJ", why); continue
        r = build(9_200_000_000 + s, base, "homog"); m = r[1]; t1 = time.time() - t
        rh, att = het(9_200_000_000 + s, base)
        pp = m["params"]
        print(s, f"L {pp['span']:.0f} ns {pp['n_spans']} Li {pp['span_i']:.0f} ng {pp['n_g']} {pp['kind']} W {pp['width']:.1f} nx {pp['n_x']} "
              f"h/Li 1/{1 / m['dims']['h_over_span_i']:.1f} dims {np.round(m['dims']['girder'], 3)} u {m['role_u']} defl {m['defl_ratio']:.2f} "
              f"rho {m['rho_ltb_min']:.2f} steel {m['steel_kg_m2']:.0f} it {m['iterations']} Pdes {m['P_des'] / 1e3:.0f}kN {t1:.1f}s "
              f"het {'ok' if rh else 'FAIL'} {({k: round(v, 2) for k, v in rh[1]['logA_std_within_role'].items()} if rh else '')} "
              f"{rh[1]['logratio_std_beams'] if rh else 0:.2f} {time.time() - t:.1f}s", flush=True)
