"""arch19: revised steel tied-arch generator 'arch2' (homogeneous and heterogeneous variants). New file; the existing
generators (structfm/physics/gen_arch.py, code/gen_het.py, gen_vierendeel._solve) are NOT modified and not imported for
label generation (the OpenSees call pattern is copied and extended to separate Iy, Iz, J).

Output: a sample dict with EXACTLY the keys / shapes / dtypes of the existing arch files (gen_arch.generate_one /
gen_het.generate_one_het), so code/real_force_L.load and everything downstream read it unchanged, plus EXTRA keys that the
existing loaders ignore (see FORMAT_EXTRA). Stored load_vec = the old generator's vertical deck-node pattern
(P ~ U(40, 250) kN, gradient g, side factor asym on the loadable deck nodes), labels = OpenSees linear elastic solution
for it (elasticBeamColumn + Truss, Linear transformation, vecxz rule of gen_vierendeel._frame), as before.

Structure ("arch2"): two vertical parabolic box ribs springing from the tie ends; two box ties; floor system of welded
I cross girders at every hanger station (box end cross girders at the bearings) and n_str welded I stringers; vertical or
Nielsen-type inclined hangers (pin-ended, truss); rib struts (box) only where the rib clears the traffic gauge, box
portal beams at the first / last braced station (rigid portal frames with the rib legs), X wind bracing (truss) between
braced stations; deck-plane lateral bracing (truss); four bearings fixed / longitudinally fixed-transversely free /
transversely guided / free (no mechanism). Concrete slab: dead load only (not modelled as stiffness).
Sizing loop: ULS = 1.35 G + 1.35 Q (G = steel self-weight x (1 + kappa) + slab + surfacing + parapets; Q = EN 1991-2 LM1
simplified, 4 arrangements), member utilisation u_des = max(u_code, u_true_amp) <= 1 (see arch19_fe_L), hangers u <= 0.6,
and elastic critical load factor alpha_cr >= ALPHA_T for every ULS arrangement (linearised buckling, beams split in 2).

Usage: generate_arch2(seed) -> (sample, meta) or None ; generate_arch2_het(seed) -> (sample, meta) or None
"""
from __future__ import annotations
import json, math, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arch19_fe_L as F                                                     # noqa: E402

STEEL_E = [200e9, 205e9, 210e9]; NU = 0.3
P_VERTICAL = 1.0            # main pilot: vertical hangers only (topology as the old family); "nielsen" = side option
N_STR_MAIN = 0              # main pilot: no stringers / floor system (coordinator change); > 0 only for the side variant
ALPHA_T = 5.0               # target elastic critical load factor at ULS, every arrangement
U_HANGER = 0.6              # hanger utilisation limit (fatigue / replacement margin; assumption)
KAPPA = 0.20                # steel weight allowance for stiffeners, diaphragms, connections (assumption, see notes)
GAMMA = 1.35                # ULS partial factor on G and on Q (EN 1990 A2, road traffic)
N_SUB_DESIGN = 2
T_MIN_BOX, T_MAX_BOX, T_MAX_I = 0.012, 0.060, 0.050
C_T_BOX = 80.0              # plate width / thickness limit of box plates (longitudinally stiffened panels; notes)
SIG_ROLE, SIG_MEMBER, SIG_DEPTH = 0.30, 0.25, 0.08       # het: as gen_het (role / member, lognormal on plate thickness)
SECTION_STREAM = 7
BEAM_ROLES = ["rib", "tie", "cross", "end_cross", "stringer", "rib_strut", "portal"]
TRUSS_ROLES = ["hanger", "rib_brace", "deck_brace"]
ROLE_ID = {r: i for i, r in enumerate(BEAM_ROLES + TRUSS_ROLES)}

# proportions (see ARCH19_NOTES.md for sources); depth = span / U(lo, hi)
PROP = {
    "vertical": dict(rib=(70.0, 150.0), tie=(45.0, 90.0)),
    "nielsen": dict(rib=(120.0, 200.0), tie=(90.0, 160.0)),
}
FORMAT_EXTRA = ("beam_Wy", "beam_Wz", "beam_sec", "beam_vecxz", "arch2_beam_role", "arch2_member_role",
                "dead_load_vec", "dead_member_N", "dead_beam_basic", "arch2_meta")


# ================================================================================================ geometry
def sample_params(rng):
    span = float(rng.uniform(60.0, 220.0))
    hanger = "vertical" if rng.random() < P_VERTICAL else "nielsen"
    lam_t = float(rng.uniform(6.0, 13.0))                         # target hanger spacing (m)
    n_panels = int(np.clip(round(span / lam_t), 8, 20))
    n_lanes = int(rng.choice([2, 3, 4], p=[0.5, 0.3, 0.2]))
    w_c = 3.5 * n_lanes + 2 * float(rng.uniform(0.5, 1.0))        # carriageway incl. hard strips
    n_sw = int(rng.choice([0, 1, 2], p=[0.25, 0.25, 0.5])); w_sw = float(rng.uniform(1.5, 2.5))
    edge = float(rng.uniform(0.6, 1.0))                           # hanger / barrier zone each side
    width = w_c + n_sw * w_sw + 2 * edge
    sw_sides = {0: (), 1: ("R",), 2: ("L", "R")}[n_sw]
    f_ratio = float(rng.uniform(0.14, 0.20)); h_cl = float(rng.uniform(6.5, 8.0))
    p = dict(span=span, hanger=hanger, n_panels=n_panels, n_lanes=n_lanes, w_c=w_c, n_sw=n_sw, w_sw=w_sw, edge=edge,
             width=width, sw_sides=sw_sides, f_ratio=f_ratio, h_cl=h_cl,
             n_str=N_STR_MAIN if N_STR_MAIN == 0 else int(np.clip(math.ceil(width / 5.0) - 1, 1, 3)),
             t_slab=float(rng.uniform(0.22, 0.30)), E=float(rng.choice(STEEL_E)))
    pr = PROP[hanger]
    split = float(rng.uniform(0.0, 1.0))                          # 0: deep rib + shallow tie ... 1: slender rib + deep (Langer) tie
    p["split"] = split
    p["h_rib"] = span / (pr["rib"][0] + split * (pr["rib"][1] - pr["rib"][0])); p["b_rib_ratio"] = float(rng.uniform(0.8, 1.4))
    p["h_tie"] = span / (pr["tie"][1] - split * (pr["tie"][1] - pr["tie"][0])); p["b_tie_ratio"] = float(rng.uniform(0.4, 0.7))
    p["cross_ratio"] = float(rng.uniform(9.0, 13.0)); p["str_ratio"] = float(rng.uniform(12.0, 18.0))
    p["strut_ratio"] = float(rng.uniform(0.5, 0.8)); p["portal_ratio"] = float(rng.uniform(1.0, 1.4))
    # stored generator load pattern (same distributions as gen_arch)
    p["P"] = float(rng.uniform(40e3, 250e3)); p["asym"] = float(rng.uniform(0.7, 1.3)); p["grad"] = float(rng.uniform(-0.3, 0.3))
    return p


def braced(p):
    x = np.linspace(0, p["span"], p["n_panels"] + 1); f = p["f_ratio"] * p["span"]
    z = 4 * f * x * (p["span"] - x) / p["span"] ** 2
    return [i for i in range(1, p["n_panels"]) if z[i] >= p["h_cl"]], z


def topology(p):
    n, L, b = p["n_panels"], p["span"], p["width"]
    xs = np.linspace(0.0, L, n + 1); br, z = braced(p)
    ys = np.linspace(-b / 2, b / 2, p["n_str"] + 2)               # deck lines: tie L, stringers, tie R
    nodes, nid = [], {}

    def add(key, xyz):
        nid[key] = len(nodes); nodes.append(tuple(float(v) for v in xyz))

    for i in range(n + 1):
        for j, y in enumerate(ys): add(("d", i, j), (xs[i], y, 0.0))
    for i in range(1, n):
        add(("r", i, 0), (xs[i], ys[0], z[i])); add(("r", i, 1), (xs[i], ys[-1], z[i]))
    J = len(ys) - 1
    def rib(i, s): return nid[("r", i, s)] if 0 < i < n else nid[("d", i, 0 if s == 0 else J)]
    beams, broles, trusses, troles = [], [], [], []
    def B(a, c, r): beams.append((a, c)); broles.append(r)
    def T(a, c, r): trusses.append((a, c)); troles.append(r)
    for s in (0, 1):
        for i in range(n):
            B(rib(i, s), rib(i + 1, s), "rib")
            jj = 0 if s == 0 else J
            B(nid[("d", i, jj)], nid[("d", i + 1, jj)], "tie")
    for j in range(1, J):
        for i in range(n): B(nid[("d", i, j)], nid[("d", i + 1, j)], "stringer")
    for i in range(n + 1):
        for j in range(J): B(nid[("d", i, j)], nid[("d", i, j + 1)], "end_cross" if i in (0, n) else "cross")
    for k, i in enumerate(br):
        B(nid[("r", i, 0)], nid[("r", i, 1)], "portal" if k in (0, len(br) - 1) else "rib_strut")
    for i in range(1, n):
        for s in (0, 1):
            jj = 0 if s == 0 else J
            if p["hanger"] == "vertical":
                T(nid[("r", i, s)], nid[("d", i, jj)], "hanger")
            else:
                T(nid[("r", i, s)], nid[("d", i - 1, jj)], "hanger"); T(nid[("r", i, s)], nid[("d", i + 1, jj)], "hanger")
    for q, (a, c) in enumerate(zip(br[:-1], br[1:])):             # single alternating diagonals (as the old family)
        if q % 2 == 0: T(nid[("r", a, 0)], nid[("r", c, 1)], "rib_brace")
        else: T(nid[("r", a, 1)], nid[("r", c, 0)], "rib_brace")
    for i in range(n):
        if i % 2 == 0: T(nid[("d", i, 0)], nid[("d", i + 1, J)], "deck_brace")
        else: T(nid[("d", i, J)], nid[("d", i + 1, 0)], "deck_brace")
    supports = {nid[("d", 0, 0)]: (1, 1, 1, 0, 0, 0),     # fixed
                nid[("d", 0, J)]: (1, 0, 1, 0, 0, 0),     # longitudinally fixed, transversely free
                nid[("d", n, 0)]: (0, 1, 1, 0, 0, 0),     # transversely guided, longitudinally free
                nid[("d", n, J)]: (0, 0, 1, 0, 0, 0)}     # free
    return dict(P=np.array(nodes), beams=beams, broles=broles, trusses=trusses, troles=troles, supports=supports,
                xs=xs, ys=ys, nid=nid, braced=br, n=n, J=J)


# ================================================================================================ sections
def role_dims(p, st):
    """Base dimensions per role (h, b, kind) x current scales; st = sizing state."""
    L, b = p["span"], p["width"]; lam = L / p["n_panels"]
    h_r = p["h_rib"] * st["s"]["rib_h"]; b_r = max(0.6, p["h_rib"] * p["b_rib_ratio"]) * st["s"]["rib_b"]
    h_t = p["h_tie"] * st["s"]["tie"]; b_t = max(0.6, p["h_tie"] * p["b_tie_ratio"]) * st["s"]["tie"]
    h_c = max(0.6, b / p["cross_ratio"]) * st["s"]["cross"]; h_s = max(0.4, lam / p["str_ratio"]) * st["s"]["stringer"]
    h_e = 1.3 * h_c * st["s"]["end_cross"] / st["s"]["cross"]
    h_st = max(0.4, p["strut_ratio"] * b_r) * st["s"]["rib_strut"]
    h_p = max(0.6, p["portal_ratio"] * h_r) * st["s"]["portal"]
    return dict(rib=(h_r, b_r, 1), tie=(h_t, b_t, 1), cross=(h_c, max(0.3, 0.35 * h_c), 2), end_cross=(h_e, max(0.5, 0.45 * h_e), 1),
                stringer=(h_s, max(0.25, 0.4 * h_s), 2), rib_strut=(h_st, h_st, 1), portal=(h_p, b_r, 1))


def sec_of(h, b, kind, t):
    if kind == 1:
        tf = max(T_MIN_BOX, t, b / C_T_BOX); tw = max(T_MIN_BOX, t, h / C_T_BOX)   # stiffened plates up to c/t = C_T_BOX (notes)
        tf = min(tf, 0.22 * h); tw = min(tw, 0.22 * b)
        return F.box(h, b, tf, tw)
    tf = max(0.015, t, b / 22.0); tw = max(0.010, h / 120.0)                    # I: class-3 outstand c/t <= 14 eps
    return F.ish(h, b, tf, tw)


def sections(p, top, st, het=None):
    """Per-beam section arrays and per-truss areas. het: dict(tfac (nb,), hfac (nb,), afac (nt,)) multiplicative."""
    dims = role_dims(p, st); nb = len(top["beams"]); keys = ("A", "Iy", "Iz", "J", "Wy", "Wz", "h", "b", "tf", "tw", "kind")
    S = {k: np.zeros(nb) for k in keys}
    for e, r in enumerate(top["broles"]):
        h, b, kind = dims[r]; t = st["t"][r]
        if het is not None: t = t * het["tfac"][e]; h = h * het["hfac"][e]
        s = sec_of(h, b, kind, t)
        for k in keys: S[k][e] = s[k]
    P = top["P"]; At = np.zeros(len(top["trusses"]))
    for k, ((i, j), r) in enumerate(zip(top["trusses"], top["troles"])):
        Lm = np.linalg.norm(P[j] - P[i])
        if r == "hanger": At[k] = st["A_h"][k] if st["A_h"] is not None else 5e-3
        else:
            D = max(0.2, Lm / 40.0) * st["s"][r]; t = max(0.010, D / 40.0); At[k] = F.chs_area(D, t)    # L / r <= ~115
        if het is not None: At[k] *= het["afac"][k]
    return S, At


# ================================================================================================ loads
def _overlap(a0, a1, b0, b1):
    return np.clip(np.minimum(a1, b1) - np.maximum(a0, b0), 0, None)


class Loads:
    """Nodal vertical loads (N, downward negative) on the deck nodes from area / line / point loads."""

    def __init__(self, p, top):
        self.p, self.top = p, top; xs, ys = top["xs"], top["ys"]; b = p["width"]
        mx = 0.5 * (xs[1:] + xs[:-1]); self.xlo = np.r_[xs[0], mx]; self.xhi = np.r_[mx, xs[-1]]
        my = 0.5 * (ys[1:] + ys[:-1]); self.ylo = np.r_[-b / 2, my]; self.yhi = np.r_[my, b / 2]
        self.ids = np.array([[top["nid"][("d", i, j)] for j in range(len(ys))] for i in range(len(xs))])
        self.N = len(top["P"])
        # transverse layout (y from -b/2): edge | footway L? | carriageway | footway R? | edge
        y = -b / 2 + p["edge"]; self.fw = []
        if "L" in p["sw_sides"]: self.fw.append((y, y + p["w_sw"])); y += p["w_sw"]
        self.cw = (y, y + p["w_c"]); y += p["w_c"]
        if "R" in p["sw_sides"]: self.fw.append((y, y + p["w_sw"]))
        nl = int(p["w_c"] // 3.0); self.lanes = [(self.cw[0] + 3 * k, self.cw[0] + 3 * k + 3) for k in range(nl)]

    def area(self, strips, xa, xb):
        """strips [(y0, y1, q N/m^2)] over x in [xa, xb] -> (N,) nodal loads (downward negative)."""
        f = np.zeros(self.N); ox = _overlap(self.xlo, self.xhi, xa, xb)
        for (y0, y1, q) in strips:
            oy = self._hat(y0, y1)
            f[self.ids] -= q * ox[:, None] * oy[None, :]
        return f

    def _hat(self, y0, y1):
        """Integral over [y0, y1] of the piecewise-linear transverse distribution functions of the deck lines (= lever rule
        between neighbouring lines; with the two tie lines only: cross beam simply supported on the ties)."""
        ys = self.top["ys"]; w = np.zeros(len(ys)); g = np.linspace(y0, y1, 201); dy = (y1 - y0) / 200
        for j in range(len(ys)):
            e = np.zeros(len(ys)); e[j] = 1.0; v = np.interp(g, ys, e); w[j] = dy * (v.sum() - 0.5 * (v[0] + v[-1]))
        return w

    def line(self, j, w, xa=None, xb=None):
        xa = self.top["xs"][0] if xa is None else xa; xb = self.top["xs"][-1] if xb is None else xb
        f = np.zeros(self.N); f[self.ids[:, j]] -= w * _overlap(self.xlo, self.xhi, xa, xb); return f

    def point(self, x, y, Q):
        xs, ys = self.top["xs"], self.top["ys"]; f = np.zeros(self.N)
        i = int(np.clip(np.searchsorted(xs, x) - 1, 0, len(xs) - 2)); j = int(np.clip(np.searchsorted(ys, y) - 1, 0, len(ys) - 2))
        tx = (x - xs[i]) / (xs[i + 1] - xs[i]); ty = (y - ys[j]) / (ys[j + 1] - ys[j])
        for di, wx in ((0, 1 - tx), (1, tx)):
            for dj, wy in ((0, 1 - ty), (1, ty)): f[self.ids[i + di, j + dj]] -= Q * wx * wy
        return f

    def deck_dead(self):
        p = self.p; g = p["t_slab"] * 25e3 + 2.0e3                     # slab + surfacing / waterproofing (N/m^2)
        f = self.area([(-p["width"] / 2, p["width"] / 2, g)], self.top["xs"][0], self.top["xs"][-1])
        J = len(self.top["ys"]) - 1
        return f + self.line(0, 5e3) + self.line(J, 5e3)               # parapets, barriers, edge details 5 kN/m per side

    def lm1(self, xrange, side):
        """EN 1991-2 LM1 (alpha = 1): lane 1 9 kN/m^2 + TS 2 x 300 kN, lane 2 2.5 + 2 x 200, lane 3 2.5 + 2 x 100, remaining
        carriageway 2.5 kN/m^2, footways 3 kN/m^2 (combination value). Lane 1 at the L edge of the carriageway.
        side 'both' or 'L' (only y < 0 loaded). xrange 'full' (TS at mid-span) or 'half' (x < L/2, TS at L/4)."""
        L = self.p["span"]; xa, xb = (0.0, L) if xrange == "full" else (0.0, 0.5 * L); xts = 0.5 * L if xrange == "full" else 0.25 * L
        ymax = 0.0 if side == "L" else self.p["width"]; strips = []
        for k, (y0, y1) in enumerate(self.lanes):
            strips.append((y0, min(y1, ymax), 9e3 if k == 0 else 2.5e3))
        rem0 = self.lanes[-1][1] if self.lanes else self.cw[0]; strips.append((rem0, min(self.cw[1], ymax), 2.5e3))
        for (y0, y1) in self.fw: strips.append((y0, min(y1, ymax), 3e3))
        strips = [s for s in strips if s[1] > s[0]]
        f = self.area(strips, xa, xb)
        for k, (y0, y1) in enumerate(self.lanes[:3]):
            yc = 0.5 * (y0 + y1)
            if yc >= ymax: continue
            Q = (300e3, 200e3, 100e3)[k]
            for dx in (-0.6, 0.6):
                for dy in (-1.0, 1.0): f += self.point(xts + dx, yc + dy, Q / 2)
        return f


ARRANGEMENTS = (("full", "both"), ("half", "both"), ("full", "L"), ("half", "L"))


def self_weight(top, S, At):
    P = top["P"]; f = np.zeros(len(P))
    for e, (i, j) in enumerate(top["beams"]):
        w = F.RHO_STEEL * S["A"][e] * (1 + KAPPA) * np.linalg.norm(P[j] - P[i]); f[i] -= w / 2; f[j] -= w / 2
    for k, (i, j) in enumerate(top["trusses"]):
        w = F.RHO_STEEL * At[k] * 1.10 * np.linalg.norm(P[j] - P[i]); f[i] -= w / 2; f[j] -= w / 2
    return f


def bc_array(top):
    bc = np.zeros((len(top["P"]), 6))
    for k, v in top["supports"].items(): bc[k] = v
    return bc


def fe_model(p, top, S, At, n_sub):
    E = p["E"]; G = E / (2 * (1 + NU))
    beams = [(i, j, S["A"][e], E, G, S["J"][e], S["Iy"][e], S["Iz"][e]) for e, (i, j) in enumerate(top["beams"])]
    trs = [(i, j, At[k], E) for k, (i, j) in enumerate(top["trusses"])]
    return F.FE(top["P"], beams, trs, bc_array(top), n_sub)


def zvec(fe, fz):
    """(K, N0) vertical nodal loads -> (K, nd) global load vectors."""
    fz = np.atleast_2d(fz); out = np.zeros((len(fz), fe.nd)); out[:, 2:6 * fe.n0:6] = fz; return out


# ================================================================================================ evaluation
def evaluate(p, top, S, At, ld, n_sub=N_SUB_DESIGN, want_modes=True):
    """ULS evaluation: returns dict with u_des (nb + nt), u_code, u_true, alpha per arrangement, first-mode type."""
    G_sw = self_weight(top, S, At); Gd = ld["G_deck"]; Q = ld["Q"]
    fz = GAMMA * (G_sw + Gd)[None] + GAMMA * Q                    # (4, N0)
    fe1 = fe_model(p, top, S, At, 1); U = fe1.solve(zvec(fe1, fz)); fl, Nt = fe1.forces(U); qb = fe1.basic_orig(fl)
    uc = F.util_code(qb, Nt, S["A"], S["Iy"], S["Iz"], At)
    fe2 = fe_model(p, top, S, At, n_sub); U2 = fe2.solve(zvec(fe2, fz)); Nb2, Nt2 = fe2.axial_elements(U2)
    alpha = np.zeros(len(fz)); types = []; lam2 = np.zeros(len(fz))
    for c in range(len(fz)):
        lam, Phi = fe2.buckle(Nb2[c], Nt2[c], k=2, vecs=want_modes)
        alpha[c] = lam[0]; lam2[c] = lam[1]
        types.append(fe2.classify(Phi[:, 0])["type"] if want_modes else "")
    amp = np.where(alpha > 1.05, 1 / (1 - 1 / np.maximum(alpha, 1.05)), 20.0)
    ut = F.util_true(qb, Nt, S["A"], S["Wy"], S["Wz"], At, amp)
    ut_lin = F.util_true(qb, Nt, S["A"], S["Wy"], S["Wz"], At, 1.0)
    nb = len(S["A"]); ud = np.maximum(uc, ut)
    ud[:, nb:] = uc[:, nb:]
    if ld.get("M_cross") is not None:                             # deck load on the cross beams (not in the member model)
        cr = np.array([r in ("cross", "end_cross") for r in p["_broles"]])
        mfac = np.array([0.5 if r == "end_cross" else 1.0 for r in p["_broles"]])      # end cross beams: half tributary length
        crf = np.r_[cr, np.zeros(len(At), bool)]
        ud[:, crf] = ud[:, crf] + (ld["M_cross"] * mfac[cr] / (F.FY * S["Wy"][cr]))[None]
    return dict(u_des=ud.max(0), u_code=uc.max(0), u_true=ut.max(0), u_true_lin=ut_lin.max(0), u_code_c=uc, alpha=alpha,
                alpha2=lam2, types=types, G_sw=G_sw, Nt=Nt, qb=qb, amp=amp)


def design_loads(p, top):
    ld = Loads(p, top); p["_broles"] = top["broles"]
    M = None
    if p["n_str"] == 0:
        # cross beam simply supported on the ties (span = width b), tributary length = panel length lam:
        # ULS M = 1.35 (g_deck lam b^2 / 8) + 1.35 (q_LM1,mean lam b^2 / 8 + (300 + 200) kN b / 4)   [TS axles of lanes 1, 2]
        b = p["width"]; lam = p["span"] / p["n_panels"]; g = p["t_slab"] * 25e3 + 2.0e3
        wl = sum((9e3 if k == 0 else 2.5e3) * 3.0 for k in range(len(ld.lanes))) + 2.5e3 * max(0.0, p["w_c"] - 3.0 * len(ld.lanes)) \
            + 3e3 * sum(y1 - y0 for y0, y1 in ld.fw)
        M = GAMMA * (g * lam * b ** 2 / 8) + GAMMA * ((wl / b) * lam * b ** 2 / 8 + (300e3 + (200e3 if len(ld.lanes) > 1 else 0.0)) * b / 4)
    return dict(G_deck=ld.deck_dead(), Q=np.array([ld.lm1(xr, sd) for xr, sd in ARRANGEMENTS]), obj=ld, M_cross=M)


def init_state(top):
    return dict(t={r: T_MIN_BOX for r in BEAM_ROLES}, s={"rib_h": 1.0, "rib_b": 1.0, "tie": 1.0, "cross": 1.0, "end_cross": 1.0,
                "stringer": 1.0, "rib_strut": 1.0, "portal": 1.0, "rib_brace": 1.0, "deck_brace": 1.0},
                A_h=None, lock=set())


def _hangers(top, ev, At):
    """Hanger areas: max ULS force / (U_HANGER fy), at least a 60 mm rod."""
    nb = len(top["beams"]); u = ev["u_code"][nb:]; h = np.array([r == "hanger" for r in top["troles"]])
    A = At.copy(); Nmax = u * F.FY * At
    A[h] = np.maximum(np.pi * 0.03 ** 2, Nmax[h] / (U_HANGER * F.FY)); return A


def size(p, top, ld, max_it=80, log=None):
    """Homogeneous (per-role) sizing loop. Returns (state, S, At, ev, info) or None if infeasible."""
    st = init_state(top); nb = len(top["beams"]); broles = np.array(top["broles"]); hist = []
    S, At = sections(p, top, st)
    for it in range(max_it):
        ev = evaluate(p, top, S, At, ld)
        st["A_h"] = _hangers(top, ev, At)
        ru = {r: float(ev["u_des"][:nb][broles == r].max()) for r in BEAM_ROLES if (broles == r).any()}
        hu = float((ev["u_code"][nb:] * At / np.maximum(st["A_h"], 1e-12))[np.array(top["troles"]) == "hanger"].max())
        amin = float(ev["alpha"].min()); cgov = int(np.argmin(ev["alpha"])); mty = ev["types"][cgov]
        hist.append(dict(it=it, ru=ru, alpha=ev["alpha"].tolist(), type=mty, s=dict(st["s"]), t=dict(st["t"])))
        if log is not None: log.append(hist[-1])
        stab_ok = amin >= ALPHA_T * 0.999
        str_ok = all(u <= 1.0005 for u in ru.values())
        if stab_ok and str_ok and it > 0:
            return st, S, At, ev, dict(iterations=it + 1, hist=hist)
        # ---- strength (thickness only increases from the minimum; dims grow when the plate limit is reached)
        for r, u in ru.items():
            if u > 1.0:
                st["t"][r] *= min(1.6, u ** 0.9 * 1.02)
            tmax = T_MAX_I if r in ("cross", "stringer") else T_MAX_BOX
            while st["t"][r] > tmax:
                key = {"rib": ("rib_b" if mty.startswith("OOP") and st["s"]["rib_b"] < 2.5 else "rib_h")}.get(r, r)
                st["s"][key] *= 1.12; st["t"][r] /= 1.12
        # ---- stability
        if not stab_ok:
            f = min(1.15, (ALPHA_T / max(amin, 0.05)) ** 0.5 * 1.01)
            if mty.startswith("OOP"):
                for key, cap in (("rib_b", 2.5), ("portal", 2.0), ("rib_strut", 2.0), ("end_cross", 2.0)): st["s"][key] = min(cap, st["s"][key] * f)
                st["s"]["rib_brace"] = min(3.0, st["s"]["rib_brace"] * f ** 1.5); st["lock"] |= {"rib", "portal", "rib_strut"}
                if st["s"]["rib_b"] >= 2.5:                                           # width cap reached: thicker rib plates
                    st["t"]["rib"] = max(st["t"]["rib"], sec_of(*role_dims(p, st)["rib"][:2], 1, 0.0)["tf"]) * f ** 1.5
            else:
                st["s"]["rib_h"] *= f; st["s"]["tie"] *= f ** 0.5; st["lock"] |= {"rib", "tie"}
        S, At = sections(p, top, st)
        At = np.where(np.array(top["troles"]) == "hanger", st["A_h"], At)
        if p["h_rib"] * st["s"]["rib_h"] > p["span"] / 30 or p["h_tie"] * st["s"]["tie"] > p["span"] / 20:
            st["fail"] = f"depth bound at it {it}"; return None
    return None


# ================================================================================================ OpenSees labels
def solve_ops(top, S, At, E, fz_nodes):
    """Linear OpenSees solve, gen_het.solve_het pattern with separate Iy, Iz, J. fz_nodes (N,) vertical loads."""
    import openseespy.opensees as ops
    nodes, beams, trusses, supports = top["P"], top["beams"], top["trusses"], top["supports"]; G = E / (2 * (1 + NU))
    ops.wipe()
    try:
        ops.logFile("/dev/null", "-noEcho")
    except Exception:
        pass
    ops.model("basic", "-ndm", 3, "-ndf", 6)
    for k, (x, y, z) in enumerate(nodes): ops.node(k + 1, float(x), float(y), float(z))
    for n, fx in supports.items(): ops.fix(n + 1, *[int(v) for v in fx])
    ops.uniaxialMaterial("Elastic", 1, float(E))
    etag = 1; Rs = np.zeros((len(beams), 3, 3)); vx = np.zeros((len(beams), 3))
    for e, (i, j) in enumerate(beams):
        R, L, v = F.frame(nodes[i], nodes[j]); ops.geomTransf("Linear", etag, *[float(c) for c in v])
        ops.element("elasticBeamColumn", etag, i + 1, j + 1, float(S["A"][e]), float(E), float(G), float(S["J"][e]),
                    float(S["Iy"][e]), float(S["Iz"][e]), etag)
        Rs[e] = R; vx[e] = v; etag += 1
    for t, (i, j) in enumerate(trusses):
        ops.element("Truss", etag, i + 1, j + 1, float(At[t]), 1); etag += 1
    ops.timeSeries("Linear", 1); ops.pattern("Plain", 1, 1)
    for n in np.flatnonzero(fz_nodes != 0): ops.load(int(n) + 1, 0.0, 0.0, float(fz_nodes[n]), 0.0, 0.0, 0.0)
    ops.system("BandGeneral"); ops.numberer("RCM"); ops.constraints("Plain")
    ops.integrator("LoadControl", 1.0); ops.algorithm("Linear"); ops.analysis("Static")
    if ops.analyze(1) != 0: return None
    N = len(nodes); u = np.zeros((N, 3)); th = np.zeros((N, 3))
    for k in range(N):
        d = ops.nodeDisp(k + 1); u[k] = d[:3]; th[k] = d[3:6]
    Mb = len(beams); bef_g = np.zeros((Mb, 2, 6)); bef_l = np.zeros((Mb, 2, 6))
    for b in range(Mb):
        fg = np.array(ops.eleResponse(b + 1, "force")); fl = np.array(ops.eleResponse(b + 1, "localForce"))
        bef_g[b, 0], bef_g[b, 1], bef_l[b, 0], bef_l[b, 1] = fg[:6], fg[6:], fl[:6], fl[6:]
    Nax = np.zeros(len(trusses))
    for t in range(len(trusses)):
        try:
            sig = ops.eleResponse(Mb + t + 1, "material", "stress")[0]
        except Exception:
            sig = ops.eleResponse(Mb + t + 1, "axialForce")[0] / At[t]
        Nax[t] = sig * At[t]
    ops.wipe()
    return u, th, bef_g, bef_l, Rs, Nax, vx


def residual(top, bef_g, Nax, fz):
    """gen_vierendeel._nodal_residual (copied logic): ||free-dof nodal imbalance|| / std(beam end forces)."""
    pos = top["P"]; Nn = len(pos); free = np.ones((Nn, 6), bool)
    for n, fx in top["supports"].items(): free[n] = [not v for v in fx]
    r = np.zeros((Nn, 6))
    for b, (i, j) in enumerate(top["beams"]): r[i] -= bef_g[b, 0]; r[j] -= bef_g[b, 1]
    for t, (i, j) in enumerate(top["trusses"]):
        d = pos[j] - pos[i]; e = d / np.linalg.norm(d); r[i, :3] += Nax[t] * e; r[j, :3] -= Nax[t] * e
    r[:, 2] += fz
    return float(np.linalg.norm(r * free)) / (np.abs(bef_g).std() + 1e-9), free


def basic(bef_l):
    return np.stack([bef_l[:, 1, 0], bef_l[:, 1, 3], bef_l[:, 0, 4], bef_l[:, 1, 4], bef_l[:, 0, 5], bef_l[:, 1, 5]], 1)


def stored_pattern(p, top):
    """Old generator pattern on the loadable deck nodes (deck & free uz): -P (1 + g xi) (asym if y > 0)."""
    P = top["P"]; L = p["span"]; f = np.zeros(len(P)); sup = set(top["supports"]); tol = 1e-4 * L
    for (kind, i, j), n in top["nid"].items():
        if kind != "d" or n in sup: continue
        xi = 2 * P[n, 0] / L - 1; f[n] = -p["P"] * (1 + p["grad"] * xi) * (p["asym"] if P[n, 1] > tol else 1.0)
    return f


def make_sample(p, top, S, At, ev, ld, extra_meta):
    E = p["E"]; G = E / (2 * (1 + NU)); fz = stored_pattern(p, top)
    out = solve_ops(top, S, At, E, fz)
    if out is None: return None, "analysis failed"
    u, th, bef_g, bef_l, Rs, Nax, vx = out
    rel, free = residual(top, bef_g, Nax, fz)
    if not np.isfinite(rel) or rel > 1e-3 or np.abs(u).max() > 10.0: return None, f"gate rel {rel:.1e} umax {np.abs(u).max():.2f}"
    dead = ev["G_sw"] + ld["G_deck"]; outd = solve_ops(top, S, At, E, dead)
    if outd is None: return None, "dead analysis failed"
    pos = top["P"].astype(np.float32); Nn = len(pos)
    x = np.concatenate([pos, np.ones((Nn, 1), np.float32)], 1)
    bc_mask = np.zeros(Nn, np.float32); bc_mask[list(top["supports"])] = 1.0
    load_vec = np.zeros((Nn, 3), np.float32); load_vec[:, 2] = fz
    mi = np.array(top["trusses"], dtype=np.int64).T; bi = np.array(top["beams"], dtype=np.int64).T
    bL = np.linalg.norm(pos[bi[1]] - pos[bi[0]], axis=1).astype(np.float32)
    allm = np.concatenate([mi, bi], 1)
    et = np.concatenate([np.full(mi.shape[1], 2), np.full(bi.shape[1], 1)]).astype(np.int64)
    ei = np.concatenate([allm, allm[::-1]], 1).astype(np.int64); edge_type = np.concatenate([et, et]).astype(np.int64)
    A32 = S["A"].astype(np.float32); Iy32 = S["Iy"].astype(np.float32); mA = At.astype(np.float32)
    sA = np.zeros(Nn); cA = np.zeros(Nn); sI = np.zeros(Nn); cI = np.zeros(Nn)
    for (i, j), a in zip(mi.T, mA): sA[[i, j]] += a; cA[[i, j]] += 1
    for (i, j), a, I in zip(bi.T, A32, Iy32): sA[[i, j]] += a; cA[[i, j]] += 1; sI[[i, j]] += I; cI[[i, j]] += 1
    matsec = np.zeros((Nn, 7), np.float32); matsec[:, 0] = E; matsec[:, 1] = NU
    matsec[:, 2] = sA / np.maximum(cA, 1); matsec[:, 3] = np.where(cI > 0, sI / np.maximum(cI, 1), np.median(Iy32))
    nb = bi.shape[1]
    sample = {
        "pos": pos, "x": x, "y": u.astype(np.float32), "theta": th.astype(np.float32),
        "edge_index": ei, "edge_type": edge_type, "bc_mask": bc_mask, "bc_mask_dof": (~free).astype(np.float32),
        "load_vec": load_vec, "material_section": matsec,
        "member_index": mi, "member_A": mA, "member_E": np.full(mi.shape[1], E, np.float32), "member_N": Nax.astype(np.float32),
        "beam_index": bi, "beam_basic": basic(bef_l).astype(np.float32), "beam_L": bL,
        "beam_endpoint_forces": bef_g.astype(np.float32), "beam_endpoint_forces_local": bef_l.astype(np.float32),
        "beam_local_frame": Rs.astype(np.float32),
        "beam_A": A32, "beam_E": np.full(nb, E, np.float32), "beam_G": np.full(nb, G, np.float32),
        "beam_Iy": Iy32, "beam_Iz": S["Iz"].astype(np.float32), "beam_J": S["J"].astype(np.float32),
        # ---- extra (ignored by the existing loaders)
        "beam_Wy": S["Wy"].astype(np.float32), "beam_Wz": S["Wz"].astype(np.float32),
        "beam_sec": np.stack([S["h"], S["b"], S["tf"], S["tw"], S["kind"]], 1).astype(np.float32),
        "beam_vecxz": vx.astype(np.float32),
        "arch2_beam_role": np.array([ROLE_ID[r] for r in top["broles"]], np.int64),
        "arch2_member_role": np.array([ROLE_ID[r] for r in top["troles"]], np.int64),
        "dead_load_vec": np.stack([np.zeros(Nn), np.zeros(Nn), dead], 1).astype(np.float32),
        "dead_member_N": outd[5].astype(np.float32), "dead_beam_basic": basic(outd[3]).astype(np.float32),
    }
    meta = dict(extra_meta); meta.update(rel_resid=rel, umax=float(np.abs(u).max()), n_nodes=Nn, n_beams=nb, n_truss=mi.shape[1])
    sample["arch2_meta"] = np.array(json.dumps(meta, default=_js))
    return sample, meta


def _js(o):
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, set): return sorted(o)
    return str(o)


def design_meta(p, top, st, ev, info, S, At, ld):
    broles = np.array(top["broles"]); nb = len(broles); dims = role_dims(p, st)
    wt = -(ev["G_sw"].sum()) / 9.81                                   # kg incl. kappa
    deck_area = p["span"] * p["width"]
    m = dict(params={k: v for k, v in p.items() if not k.startswith("_")}, M_cross_uls=ld.get("M_cross"), braced=top["braced"], n_braced=len(top["braced"]),
             dims={r: dims[r][:2] for r in dims}, t={r: st["t"][r] for r in st["t"]}, s=dict(st["s"]), lock=sorted(st["lock"]),
             alpha=ev["alpha"].tolist(), alpha2=ev["alpha2"].tolist(), mode_types=ev["types"],
             u_des_max=float(ev["u_des"].max()), u_code_max=float(ev["u_code"].max()), u_true_max=float(ev["u_true"].max()),
             role_u={r: float(ev["u_des"][:nb][broles == r].max()) for r in BEAM_ROLES if (broles == r).any()},
             steel_t=wt / 1e3, steel_kg_m2=wt / deck_area, iterations=info.get("iterations"),
             G_deck_kN=-float(ld["G_deck"].sum()) / 1e3, G_sw_kN=-float(ev["G_sw"].sum()) / 1e3,
             Q_kN=[-float(q.sum()) / 1e3 for q in ld["Q"]], arrangements=[f"{a}_{b}" for a, b in ARRANGEMENTS],
             hanger_minN_uls=float(ev["Nt"][:, np.array(top["troles"]) == "hanger"].min()),
             alpha_target=ALPHA_T, gamma=GAMMA, kappa=KAPPA)
    return m


# ================================================================================================ public
def _geometry(seed):
    rng = np.random.default_rng(seed)
    p = sample_params(rng); tries = 0
    while len(braced(p)[0]) < 3:                                     # need >= 3 braced stations (portal + strut + portal)
        tries += 1
        if tries > 20: return None, None
        p["f_ratio"] = float(rng.uniform(0.14, 0.20)); p["h_cl"] = float(rng.uniform(6.5, 8.0))
    p["geom_redraws"] = tries
    return p, topology(p)


def _design(seed):
    p, top = _geometry(seed)
    if p is None: return None, "geometry: < 3 braced stations after 20 redraws"
    ld = design_loads(p, top); r = size(p, top, ld)
    if r is None: return None, "sizing infeasible (bound or no convergence)"
    return (p, top, ld) + tuple(r), None


def generate_arch2(seed, base=None):
    t0 = time.time()
    if base is None:
        base, why = _design(seed)
        if base is None: return None
    p, top, ld, st, S, At, ev, info = base
    meta = design_meta(p, top, st, ev, info, S, At, ld); meta.update(seed=int(seed), variant="homog")
    sample, m2 = make_sample(p, top, S, At, ev, ld, meta)
    if sample is None: return None
    m2["gen_s"] = time.time() - t0; sample["arch2_meta"] = np.array(json.dumps(m2, default=_js))
    return sample, m2


def het_factors(srng, top):
    roles = sorted(set(top["broles"]) | set(top["troles"]))
    s_r = dict(zip(roles, srng.normal(0.0, SIG_ROLE, len(roles))))
    nb, nt = len(top["beams"]), len(top["trusses"])
    s_m = srng.normal(0.0, SIG_MEMBER, nb + nt); d_m = srng.normal(0.0, SIG_DEPTH, nb)
    tfac = np.array([np.exp(s_r[r] + s_m[e]) for e, r in enumerate(top["broles"])])
    afac = np.array([np.exp(s_r[r] + s_m[nb + k]) for k, r in enumerate(top["troles"])])
    return dict(tfac=tfac, hfac=np.exp(d_m), afac=afac, s_r={r: float(v) for r, v in s_r.items()})


def generate_arch2_het(seed, max_attempts=10, max_it=60, base=None):
    """Same geometry, loads and homogeneous design as generate_arch2(seed) (pairing by seed); per-member lognormal factors on
    plate thickness (role + member, as gen_het) and on depth; then repair: members with u_des > 1 thickened, alpha_cr
    restored by thickening the implicated role group. Hangers keep their factor unless u > U_HANGER."""
    t0 = time.time()
    if base is None:
        base, why = _design(seed)
        if base is None: return None
    p, top, ld, st, S0, At0, ev0, info0 = base
    srng = np.random.default_rng([seed, SECTION_STREAM]); nb = len(top["beams"]); broles = np.array(top["broles"])
    troles = np.array(top["troles"])
    for attempt in range(1, max_attempts + 1):
        H = het_factors(srng, top); H["afac"] = H["afac"].copy(); ok = False; n_rep = 0
        At_base = At0.copy()
        for it in range(max_it):
            S, At = sections(p, top, st, H)
            At = np.where(troles == "hanger", At_base * H["afac"], At)
            ev = evaluate(p, top, S, At, ld)
            ub = ev["u_des"][:nb]; uh = ev["u_code"][nb:]; amin = float(ev["alpha"].min())
            bad_b = ub > 1.0; bad_h = (troles == "hanger") & (uh > U_HANGER)
            if not bad_b.any() and not bad_h.any() and amin >= ALPHA_T * 0.999: ok = True; break
            n_rep += 1
            H["tfac"][bad_b] *= np.minimum(1.6, ub[bad_b] ** 0.9 * 1.02)
            H["afac"][bad_h] *= np.minimum(1.6, (uh[bad_h] / U_HANGER) * 1.02)
            if amin < ALPHA_T * 0.999:
                f = min(1.15, (ALPHA_T / max(amin, 0.05)) ** 0.5 * 1.01); ty = ev["types"][int(np.argmin(ev["alpha"]))]
                grp = ("rib", "portal", "rib_strut") if ty.startswith("OOP") else ("rib", "tie")
                sel = np.isin(broles, grp); H["tfac"][sel] *= f
                if ty.startswith("OOP"): H["afac"][troles == "rib_brace"] *= f
        if ok: break
    else:
        return None
    meta = design_meta(p, top, st, ev, dict(iterations=info0["iterations"]), S, At, ld)
    lr = {r_: float(np.std(np.log(S["A"][broles == r_] / np.median(S["A"][broles == r_])))) for r_ in BEAM_ROLES if (broles == r_).any()}
    meta.update(seed=int(seed), variant="het", section_attempts=attempt, repair_iterations=n_rep, s_r=H["s_r"],
                logA_std_within_role=lr, het_tfac_final_logstd=float(np.std(np.log(H["tfac"]))))
    sample, m2 = make_sample(p, top, S, At, ev, ld, meta)
    if sample is None: return None
    m2["gen_s"] = time.time() - t0; sample["arch2_meta"] = np.array(json.dumps(m2, default=_js))
    return sample, m2


if __name__ == "__main__":
    for s in range(int(sys.argv[1]) if len(sys.argv) > 1 else 3):
        t = time.time(); r = generate_arch2(8_190_000_000 + s)
        if r is None: print(s, "REJECTED", f"{time.time() - t:.1f}s"); continue
        sm, m = r
        print(s, f"L {m['params']['span']:.0f} {m['params']['hanger']} n {m['params']['n_panels']} b {m['params']['width']:.1f} nodes {m['n_nodes']} "
              f"beams {m['n_beams']} truss {m['n_truss']} alpha {np.round(m['alpha'], 2)} {m['mode_types']} u {m['u_des_max']:.2f} "
              f"steel {m['steel_kg_m2']:.0f} kg/m2 it {m['iterations']} {time.time() - t:.1f}s", flush=True)
        print("   role_u", {k: round(v, 2) for k, v in m["role_u"].items()}, "dims", {k: tuple(round(x, 2) for x in v) for k, v in m["dims"].items()},
              "t", {k: round(v * 1e3) for k, v in m["t"].items()})
