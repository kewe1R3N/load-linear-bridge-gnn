"""gv20: shared design machinery for the revised girder ('girder2') and Vierendeel ('vier2') generators. New file.

Re-used unchanged (imported, NOT patched): arch19_fe_L (thin-walled sections, vectorised FE, stab18-matrix buckling,
util_code / util_true) and arch19_gen_L (OpenSees label solve solve_ops, nodal residual, basic forces, json helper).
Nothing in either module is modified; arch19v2_gen_L is NOT imported (it re-points arch19_gen_L hooks).

Loading convention (identical to arch2 v2 = arch19v2_gen_L):
  AASHTO LRFD HL-93: design truck 35 + 145 + 145 kN, axle spacing 4.3 m / 4.3 m (minimum rear spacing), wheel lines 1.8 m;
  design tandem 2 x 110 kN at 1.2 m; design lane load 9.3 kN/m over 3.0 m; IM = 33 % on truck / tandem only; design lanes
  = INT(clear roadway / 3.6 m); multiple presence m = 1.20 / 1.00 / 0.85 / 0.65 for 1 / 2 / 3 / >3 loaded lanes;
  pedestrians 3.6 kPa on footways > 0.6 m (no m). Strength I: 1.25 DC + 1.50 DW + 1.75 (LL + IM).
  DC = steel (77.0 kN/m3 x A x (1 + kappa), kappa 0.20 beams / 0.10 trusses, lumped at member ends) + slab 23.6 kN/m3 +
  barriers / parapets 5 kN/m per side; DW = wearing surface 2.0 kPa.
  Deck stiffness neglected; deck loads reach the deck lines by the transverse lever rule (piecewise-linear distribution
  between neighbouring lines, linearly extrapolated over cantilever overhangs) and the deck nodes by the longitudinal lever
  rule (tributary length for area loads, linear interpolation between stations for wheel loads).
Utilisation (arch19_fe_L): u_true = |N|/(fy A) + amp max_end(|My|/(fy Wy) + |Mz|/(fy Wz)) with the true elastic moduli
(design criterion here); u_code = the existing real_force_L.util formula (stored for comparison).
"""
from __future__ import annotations
import json, math, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arch19_fe_L as F                                                     # noqa: E402
import arch19_gen_L as A                                                    # noqa: E402

Y2R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FY = F.FY; NU = 0.3; STEEL_E = [200e9, 205e9, 210e9]
RHO_STEEL = 77.0e3            # 0.490 kcf
KAPPA_B, KAPPA_T = 0.20, 0.10 # detail allowance (as arch2)
RHO_C = 23.6e3                # 0.150 kcf
DW_KPA = 2.0e3; BARRIER = 5.0e3
G_DC, G_DW, G_LL = 1.25, 1.50, 1.75
IM = 0.33
MPF = {1: 1.20, 2: 1.00, 3: 0.85}
TRUCK = ((-4.3, 35e3), (0.0, 145e3), (4.3, 145e3))
TRUCK_R = ((-4.3, 145e3), (0.0, 145e3), (4.3, 35e3))
TANDEM = ((-0.6, 110e3), (0.6, 110e3))
WHEEL = 1.8; LANE_Q = 9.3e3; LANE_W = 3.0; DLANE = 3.6; PED = 3.6e3; BARRIER_W = 0.5
P_FRAC = (0.3, 1.3)
SIG_ROLE, SIG_MEMBER, SIG_DEPTH = 0.30, 0.30, 0.10       # het (arch2 v2 values)
SECTION_STREAM = 7
ALPHA_T = 5.0
N_SUB_DESIGN = 2


def mpf(k):
    return MPF.get(k, 0.65) if k > 0 else 0.0


# ------------------------------------------------------------------------------------------------ sections
def ish(h, b, tf, tw):
    return F.ish(h, b, tf, tw)


def box(h, b, tf, tw):
    return F.box(h, b, tf, tw)


def oriented(s, swap):
    """swap=True: the section's 'h' plate pair lies along local y (vertical posts: local y = global X = in-plane). Swaps the
    y / z properties so that Iy is bending about local y with the extent along local z."""
    if not swap: return s
    t = dict(s); t["Iy"], t["Iz"] = s["Iz"], s["Iy"]; t["Wy"], t["Wz"] = s["Wz"], s["Wy"]; t["h"], t["b"] = s["b"], s["h"]
    t["tf"], t["tw"] = s["tw"], s["tf"]; return t


def chs_area(D, t):
    return F.chs_area(D, t)


def brace_area(Lm, s=1.0):
    """CHS bracing, D >= L/40 (L/r ~ 115), t >= D/40 (arch2 rule)."""
    D = max(0.2, Lm / 40.0) * s; t = max(0.010, D / 40.0); return chs_area(D, t)


# ------------------------------------------------------------------------------------------------ deck grid loads
def _overlap(a0, a1, b0, b1):
    return np.clip(np.minimum(a1, b1) - np.maximum(a0, b0), 0, None)


class Grid:
    """Deck grid: stations xs (n+1), lines ys (m), node ids ids[i, j]; N = total node count."""

    def __init__(self, xs, ys, ids, N):
        self.xs, self.ys, self.ids, self.N = np.asarray(xs, float), np.asarray(ys, float), np.asarray(ids), N
        mx = 0.5 * (self.xs[1:] + self.xs[:-1]); self.xlo = np.r_[self.xs[0], mx]; self.xhi = np.r_[mx, self.xs[-1]]

    def hat(self, y):
        """Transverse lever-rule weights (m,) of a unit load at y (linear between lines, extrapolated outside)."""
        ys = self.ys; k = int(np.clip(np.searchsorted(ys, y) - 1, 0, len(ys) - 2)); t = (y - ys[k]) / (ys[k + 1] - ys[k])
        w = np.zeros(len(ys)); w[k] = 1 - t; w[k + 1] = t; return w

    def hat_strip(self, y0, y1, n=201):
        g = np.linspace(y0, y1, n); W = np.array([self.hat(y) for y in g]); dy = (y1 - y0) / (n - 1)
        return dy * (W.sum(0) - 0.5 * (W[0] + W[-1]))

    def area(self, strips, xa, xb):
        f = np.zeros(self.N); ox = _overlap(self.xlo, self.xhi, xa, xb)
        for (y0, y1, q) in strips:
            if y1 <= y0: continue
            f[self.ids] -= q * ox[:, None] * self.hat_strip(y0, y1)[None, :]
        return f

    def line(self, y, w, xa=None, xb=None):
        xa = self.xs[0] if xa is None else xa; xb = self.xs[-1] if xb is None else xb
        f = np.zeros(self.N); f[self.ids] -= w * _overlap(self.xlo, self.xhi, xa, xb)[:, None] * self.hat(y)[None, :]; return f

    def point(self, x, y, Q):
        f = np.zeros(self.N); xs = self.xs
        if x < xs[0] - 1e-9 or x > xs[-1] + 1e-9: return f                 # axle off the bridge
        i = int(np.clip(np.searchsorted(xs, x) - 1, 0, len(xs) - 2)); tx = (x - xs[i]) / (xs[i + 1] - xs[i])
        w = self.hat(y); f[self.ids[i]] -= Q * (1 - tx) * w; f[self.ids[i + 1]] -= Q * tx * w
        return f


def lane_configs(y0, y1):
    """Design-lane placements on the clear roadway [y0, y1]: k = 1..n_dl lanes packed from the left kerb and from the right
    kerb. Each lane: (lane-load strip (a, b), wheel lines (w1, w2)); wheels 0.6 m from the lane edge on the kerb side."""
    n_dl = int((y1 - y0) // DLANE); out = []
    for side in ("L", "R"):
        for k in range(1, n_dl + 1):
            lanes = []
            for i in range(k):
                if side == "L":
                    a = y0 + DLANE * i; lanes.append(((a, a + LANE_W), (a + 0.6, a + 0.6 + WHEEL)))
                else:
                    b = y1 - DLANE * i; lanes.append(((b - LANE_W, b), (b - 0.6 - WHEEL, b - 0.6)))
            out.append(dict(side=side, k=k, m=mpf(k), lanes=lanes))
    return out, n_dl


def vehicle_vec(g, lanes, axles, xc):
    f = np.zeros(g.N)
    for _strip, (w1, w2) in lanes:
        for dx, Q in axles:
            f += g.point(xc + dx, w1, Q / 2) + g.point(xc + dx, w2, Q / 2)
    return f


def lane_vec(g, lanes, segs):
    f = np.zeros(g.N)
    for (a, b), _w in lanes:
        for xa, xb in segs: f += g.area([(a, b, LANE_Q / LANE_W)], xa, xb)
    return f


def ped_vec(g, footways, segs):
    f = np.zeros(g.N)
    for (a, b) in footways:
        if b - a > 0.6:
            for xa, xb in segs: f += g.area([(a, b, PED)], xa, xb)
    return f


def build_live(g, y0, y1, footways, patterns, xpos, two_truck=()):
    """Unfactored HL-93 (LL + IM, with m) nodal vectors.
    patterns: list of (name, [(xa, xb), ...]) longitudinal lane-load patterns.
    Returns dict: configs, n_dl, LANE (C, P, N) = m * lane, VEH (C, V, X, N) = m (1 + IM) vehicle, PED (P, N),
    TWO (C, T, N) = 0.9 m (lane + (1 + IM)(2 trucks)) + ped (two-truck negative-moment cases), names."""
    cfg, n_dl = lane_configs(y0, y1)
    vehs = (("truck", TRUCK), ("truck_r", TRUCK_R), ("tandem", TANDEM))
    LANE = np.array([[c["m"] * lane_vec(g, c["lanes"], segs) for _n, segs in patterns] for c in cfg])
    VEH = np.array([[[c["m"] * (1 + IM) * vehicle_vec(g, c["lanes"], ax, x) for x in xpos] for _v, ax in vehs] for c in cfg])
    PEDv = np.array([ped_vec(g, footways, segs) for _n, segs in patterns])
    TWO = []
    for c in cfg:
        row = []
        for (segs, xa, xb) in two_truck:
            f = 0.9 * c["m"] * (lane_vec(g, c["lanes"], segs) + (1 + IM) * (vehicle_vec(g, c["lanes"], TRUCK, xa) + vehicle_vec(g, c["lanes"], TRUCK, xb)))
            row.append(f + ped_vec(g, footways, segs))
        TWO.append(row)
    TWO = np.array(TWO) if two_truck else np.zeros((len(cfg), 0, g.N))
    return dict(configs=cfg, n_dl=n_dl, LANE=LANE, VEH=VEH, PED=PEDv, TWO=TWO, patterns=[n for n, _ in patterns],
                vehicles=[v for v, _ in vehs], xpos=np.asarray(xpos))


# ------------------------------------------------------------------------------------------------ FE helpers
def self_weight(P, beams, trusses, A_b, A_t):
    f = np.zeros(len(P))
    for e, (i, j) in enumerate(beams):
        w = RHO_STEEL * A_b[e] * (1 + KAPPA_B) * np.linalg.norm(P[j] - P[i]); f[i] -= w / 2; f[j] -= w / 2
    for k, (i, j) in enumerate(trusses):
        w = RHO_STEEL * A_t[k] * (1 + KAPPA_T) * np.linalg.norm(P[j] - P[i]); f[i] -= w / 2; f[j] -= w / 2
    return f


def bc_array(N, supports):
    bc = np.zeros((N, 6))
    for k, v in supports.items(): bc[k] = v
    return bc


def fe_model(top, S, At, E, n_sub=1):
    G = E / (2 * (1 + NU))
    beams = [(i, j, S["A"][e], E, G, S["J"][e], S["Iy"][e], S["Iz"][e]) for e, (i, j) in enumerate(top["beams"])]
    trs = [(i, j, At[k], E) for k, (i, j) in enumerate(top["trusses"])]
    return F.FE(top["P"], beams, trs, bc_array(len(top["P"]), top["supports"]), n_sub)


def zvec(fe, fz):
    fz = np.atleast_2d(fz); out = np.zeros((len(fz), fe.nd)); out[:, 2:6 * fe.n0:6] = fz; return out


def responses(fe, fz):
    """(K, N0) vertical nodal loads -> response rows (K, 6 nb + nt) = [beam basic flattened, truss N] and uz (K, N0)."""
    U = fe.solve(zvec(fe, fz)); fl, Nt = fe.forces(U); qb = fe.basic_orig(fl)
    return np.concatenate([qb.reshape(len(qb), -1), Nt], 1), U[:, 2:6 * fe.n0:6]


def util_rows(R, nb, A_, Wy, Wz, At, amp=1.0, rho_hog=None):
    """Utilisation (K, nb + nt) [beams, trusses] from response rows R (K, 6 nb + nt), true elastic moduli.
    rho_hog (nb,) or None: capacity factor (<= 1) on the My term at ends in HOGGING (compression bottom flange of a
    longitudinal beam oriented +x with local z up: My_i < 0 at end i, My_j > 0 at end j) - lateral-torsional buckling."""
    q = R[:, :6 * nb].reshape(len(R), nb, 6); aq = np.abs(q); tN = R[:, 6 * nb:]
    my_i = aq[..., 2] / (FY * Wy); my_j = aq[..., 3] / (FY * Wy)
    if rho_hog is not None:
        my_i = np.where(q[..., 2] < 0, my_i / rho_hog, my_i); my_j = np.where(q[..., 3] > 0, my_j / rho_hog, my_j)
    ub = aq[..., 0] / (FY * A_) + amp * np.maximum(my_i + aq[..., 4] / (FY * Wz), my_j + aq[..., 5] / (FY * Wz))
    return np.concatenate([ub, np.abs(tN) / (FY * At)], 1)


def util_code_rows(R, nb, A_, Iy, Iz, At):
    q = R[:, :6 * nb].reshape(len(R), nb, 6); return F.util_code(q, R[:, 6 * nb:], A_, Iy, Iz, At)


def envelope(Rd, HL, live, nb, A_, Wy, Wz, At, amp=1.0, rho_hog=None, Iy=None, Iz=None):
    """Strength I envelope. Rd: factored dead response row (6 nb + nt). HL = response of the live vectors:
    dict LANE (C, P, R), VEH (C, V, X, R), PED (P, R), TWO (C, T, R). Combos per config c: Rd + 1.75 (LANE[c, p] + VEH[c, v, x]
    + PED[p]) for all p, v, x; and Rd + 1.75 TWO[c, t]. Returns u_max (nb + nt), u_code_max, governing (c, kind, idx)."""
    best = None; bestc = None; arg = None
    C = HL["LANE"].shape[0]
    for c in range(C):
        L = HL["LANE"][c] + HL["PED"]                                          # (P, R)
        V = HL["VEH"][c].reshape(-1, HL["VEH"].shape[-1])                       # (V X, R)
        R = Rd[None, None] + G_LL * (L[:, None] + V[None])                     # (P, VX, R)
        R = R.reshape(-1, R.shape[-1])
        if HL["TWO"].shape[1]: R = np.vstack([R, Rd[None] + G_LL * HL["TWO"][c]])
        u = util_rows(R, nb, A_, Wy, Wz, At, amp, rho_hog); um = u.max(0)
        if Iy is not None:
            ucm = util_code_rows(R, nb, A_, Iy, Iz, At).max(0); bestc = ucm if bestc is None else np.maximum(bestc, ucm)
        if best is None: best = um; arg = np.full(len(um), c)
        else: arg = np.where(um > best, c, arg); best = np.maximum(best, um)
    return best, bestc, arg


def live_responses(fe, live):
    """Response rows of all live vectors (one multi-RHS solve). Also returns uz responses for the deflection check."""
    C, P, N = live["LANE"].shape; V, X = live["VEH"].shape[1:3]; T = live["TWO"].shape[1]
    allf = np.concatenate([live["LANE"].reshape(-1, N), live["VEH"].reshape(-1, N), live["PED"], live["TWO"].reshape(-1, N)])
    R, Uz = responses(fe, allf); o = 0; out = {}
    for k, shp in (("LANE", (C, P)), ("VEH", (C, V, X)), ("PED", (P,)), ("TWO", (C, T))):
        n = int(np.prod(shp)); out[k] = R[o:o + n].reshape(*shp, R.shape[1]); out[k + "_uz"] = Uz[o:o + n].reshape(*shp, Uz.shape[1]); o += n
    return out


# ------------------------------------------------------------------------------------------------ sample writer
def make_sample(top, S, At, E, fz, dead, extras, meta, het_roles=None):
    """Existing-format sample (keys / dtypes of gen_girder / gen_vierendeel / gen_het files) + extra keys.
    fz: stored vertical load pattern (N,); dead: (N,) unfactored DC + DW (stored as extra case with labels)."""
    G = E / (2 * (1 + NU)); out = A.solve_ops(top, S, At, E, fz)
    if out is None: return None, "analysis failed"
    u, th, bef_g, bef_l, Rs, Nax, vx = out
    rel, free = A.residual(top, bef_g, Nax, fz)
    if not np.isfinite(rel) or rel > 1e-3 or np.abs(u).max() > 10.0: return None, f"gate rel {rel:.1e} umax {np.abs(u).max():.2f}"
    outd = A.solve_ops(top, S, At, E, dead)
    if outd is None: return None, "dead analysis failed"
    pos = top["P"].astype(np.float32); Nn = len(pos)
    x = np.concatenate([pos, np.ones((Nn, 1), np.float32)], 1)
    bc_mask = np.zeros(Nn, np.float32); bc_mask[list(top["supports"])] = 1.0
    load_vec = np.zeros((Nn, 3), np.float32); load_vec[:, 2] = fz
    mi = np.array(top["trusses"], dtype=np.int64).reshape(-1, 2).T; bi = np.array(top["beams"], dtype=np.int64).T
    bL = np.linalg.norm(pos[bi[1]] - pos[bi[0]], axis=1).astype(np.float32)
    allm = np.concatenate([mi, bi], 1)
    et = np.concatenate([np.full(mi.shape[1], 2), np.full(bi.shape[1], 1)]).astype(np.int64)
    ei = np.concatenate([allm, allm[::-1]], 1).astype(np.int64); edge_type = np.concatenate([et, et]).astype(np.int64)
    A32 = S["A"].astype(np.float32); Iy32 = S["Iy"].astype(np.float32); mA = np.asarray(At).astype(np.float32)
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
        "beam_index": bi, "beam_basic": A.basic(bef_l).astype(np.float32), "beam_L": bL,
        "beam_endpoint_forces": bef_g.astype(np.float32), "beam_endpoint_forces_local": bef_l.astype(np.float32),
        "beam_local_frame": Rs.astype(np.float32),
        "beam_A": A32, "beam_E": np.full(nb, E, np.float32), "beam_G": np.full(nb, G, np.float32),
        "beam_Iy": Iy32, "beam_Iz": S["Iz"].astype(np.float32), "beam_J": S["J"].astype(np.float32),
    }
    if het_roles is not None:                                       # existing het files carry gen_het role ids
        sample["beam_role"] = np.asarray(het_roles[0], np.int64); sample["member_role"] = np.asarray(het_roles[1], np.int64)
    sample.update({
        "beam_Wy": S["Wy"].astype(np.float32), "beam_Wz": S["Wz"].astype(np.float32),
        "beam_sec": np.stack([S["h"], S["b"], S["tf"], S["tw"], S["kind"]], 1).astype(np.float32),
        "beam_vecxz": vx.astype(np.float32),
        "dead_load_vec": np.stack([np.zeros(Nn), np.zeros(Nn), dead], 1).astype(np.float32),
        "dead_member_N": outd[5].astype(np.float32), "dead_beam_basic": A.basic(outd[3]).astype(np.float32),
    })
    for k, v in extras.items(): sample[k] = v
    qb = sample["beam_basic"].astype(float)[None]; tN = sample["member_N"].astype(float)[None]
    sample["util_true"] = F.util_true(qb, tN, S["A"], S["Wy"], S["Wz"], At)[0].astype(np.float32)
    sample["util_code"] = F.util_code(qb, tN, S["A"], S["Iy"], S["Iz"], At)[0].astype(np.float32)
    m = dict(meta); m.update(rel_resid=rel, umax=float(np.abs(u).max()), n_nodes=Nn, n_beams=nb, n_truss=mi.shape[1])
    sample["gv20_meta"] = np.array(json.dumps(m, default=A._js))
    return sample, m


def stored_pattern_lines(P, loadable, span, x0, P_load, grad, asym, side_R):
    """Old generator pattern: -P (1 + g xi) (asym on side R), xi = 2 (x - x0) / span - 1, on the loadable nodes."""
    f = np.zeros(len(P)); xi = 2 * (P[:, 0] - x0) / span - 1
    f[loadable] = (-P_load * (1 + grad * xi) * np.where(side_R, asym, 1.0))[loadable]
    return f


def het_logstats(S, At, S0, At0, broles, troles):
    br, tr = np.array(broles), np.array(troles)
    lr = {r: float(np.std(np.log(S["A"][br == r]))) for r in sorted(set(broles)) if (br == r).sum() > 1}
    lt = {r: float(np.std(np.log(At[tr == r]))) for r in sorted(set(troles)) if (tr == r).sum() > 1}
    return dict(logA_std_within_role=lr, logA_std_truss_role=lt, logratio_std_beams=float(np.std(np.log(S["A"] / S0["A"]))),
                logratio_std_truss=float(np.std(np.log(At / At0))) if len(At) else 0.0)
