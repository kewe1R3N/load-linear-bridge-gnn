"""diag13 (development set, exploratory, inference only): shared helpers. New file; nothing existing is modified.

Builds on diag10_common_L (real_force_L prefix exec -> load / util / fe are the evaluation's own functions) and on the
exact FE unit-response cache pilot_L/diag10/feH_edit.pkl (state edit, the 600 dev test structures of
pilot_L/multiload/test_*.pkl; rows = loadable nodes, -1 N downward unit load; columns q = [truss N | beam basic x 6]).

Coefficient convention (as diag10/11): a (n_ld,) on the loadable nodes, a_j > 0 = downward load a_j [N]; q(a) = a @ H.

Mirror map R (geometry only): ymid = midpoint of the deck y-range (loadcases_L.Deck), node i -> (x_i, 2 ymid - y_i, z_i);
R(i) = the loadable node at that point within TOL_R = 1e-4 span (the Deck tolerance); valid iff every loadable node has
exactly one partner, R is a permutation and R(R(i)) = i.

Loads (all on loadable deck nodes, downward, normalised to the same total force F_TOT per structure):
  one-side windows on the strictly-left deck lines (y < ymid - tol; a 3-line girder's centre line is never loaded by
  a one-sided base): lumped UDL over [xa, xa + c span] exactly as loadcases_L.Deck.patch (tributary overlap fraction),
  shares on support nodes dropped, c in {0.15, 0.40} at sup (xa = x0) / qtr (centre 0.25 span) / mid (centre 0.5 span),
  and c = 1.0 (whole span);
  two-axle analogue: 2 axles, spacing h = mean panel length (as sw_axle2), pair centre at 0.1 / 0.25 / 0.5 span, lever
  rule as Deck.axles, support shares dropped, both axles on the strictly-left lines.
  Each base f (left side) and its mirror image Rf (right side) are used as bases. f_s = (f + Rf)/2, f_a = (f - Rf)/2,
  f(alpha) = f_s + alpha f_a, alpha in ALPHAS.
F_TOT = 0.4 * n_ld * P_ref (P_ref = generator P of the stored pattern, pickle field); only N depends on the scale.
"""
import os, pickle, types
import numpy as np
import diag10_common_L as C
import diag11_common_L as D11

Y2R = C.Y2R
OUT = f"{Y2R}/pilot_L/diag13"
FAMS = C.FAMS
TESTSETS = C.TESTSETS
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
LAYOUTS = [("c15", "sup"), ("c15", "qtr"), ("c15", "mid"), ("c40", "sup"), ("c40", "qtr"), ("c40", "mid"), ("c100", "all"),
           ("ax2", "sup"), ("ax2", "qtr"), ("ax2", "mid")]
COV = {"c15": 0.15, "c40": 0.40, "c100": 1.0}
AX_CENTRE = {"sup": 0.10, "qtr": 0.25, "mid": 0.50}
SIDES = ("L", "R")
TOL_REL = 1e-4


def fe_cache():
    return pickle.load(open(f"{Y2R}/pilot_L/diag10/feH_edit.pkl", "rb"))


def multiload(ts):
    return pickle.load(open(f"{Y2R}/pilot_L/multiload/test_{ts}.pkl", "rb"))


def iter_structs(cache=None, sets=TESTSETS, n_max=None):
    """Yields (ts, gi, G, b, be, ld, H) in the order of the feH cache (= pickle order)."""
    cache = cache or fe_cache()
    for ts in sets:
        D = multiload(ts)
        for gi, (G, c) in enumerate(zip(D["graphs"][:n_max], cache[ts][:n_max])):
            assert G["file"] == c["file"] and G["e"] == c["e"]
            b = C.load(G["file"]); be = C.edited(b, G["e"]); ld = C.loadable(b)
            assert np.array_equal(ld, c["ld"])
            yield ts, gi, G, b, be, ld, c["H"]


# ------------------------------------------------------------------------------------------------ geometry
class Mirror:
    def __init__(self, b, ld):
        p = b.pos.numpy().astype(np.float64); self.dk = dk = C.LC.Deck(p, b.bc_mask_dof.numpy())
        self.tol = TOL_REL * dk.span; deck = np.abs(p[:, 2] - p[:, 2].min()) < self.tol
        ys = p[deck, 1]; self.ymid = 0.5 * (ys.min() + ys.max()); self.p = p; self.ld = ld
        q = p.copy(); q[:, 1] = 2 * self.ymid - p[:, 1]; self.q = q
        # loadable map
        P = p[ld]; Q = q[ld]; d = np.linalg.norm(Q[:, None] - P[None], axis=2)
        j = d.argmin(1); dmin = d[np.arange(len(ld)), j]
        d2 = d.copy(); d2[np.arange(len(ld)), j] = np.inf; d2nd = d2.min(1) if len(ld) > 1 else np.full(len(ld), np.inf)
        self.R_dmax = float(dmin.max() / dk.span); self.R_second_min = float(d2nd.min() / dk.span)
        ok = dmin < self.tol
        self.perm = j if ok.all() else None
        self.reason = ""
        if not ok.all():
            self.reason = f"{int((~ok).sum())} loadable nodes without a loadable mirror partner within tol"
        elif len(np.unique(j)) != len(ld):
            self.perm = None; self.reason = "mirror map not one-to-one"
        elif not np.array_equal(j[j], np.arange(len(ld))):
            self.perm = None; self.reason = "R(R(i)) != i"
        # side of each loadable node
        y = P[:, 1]; self.left = y < self.ymid - self.tol; self.right = y > self.ymid + self.tol; self.centre = ~(self.left | self.right)
        self.valid = self.perm is not None

    def struct_symmetric(self, s, rtol=1e-6, ignore_ux=False, beams_only=False):
        """Is the structure s (sections, supports, members) mirror-symmetric under (x, y, z) -> (x, 2 ymid - y, z)?
        ignore_ux: compare supports without the longitudinal (x-translation) restraint column."""
        p, q = self.p, self.q; d = np.linalg.norm(q[:, None] - p[None], axis=2); j = d.argmin(1)
        if d[np.arange(len(p)), j].max() > self.tol or len(np.unique(j)) != len(p):
            return False, "node set not mirror-symmetric"
        bc = s.bc_mask_dof.numpy()[:, 1:] if ignore_ux else s.bc_mask_dof.numpy()
        if not np.array_equal(bc[j], bc):
            return False, "supports differ"
        def emap(idx):
            idx = idx.numpy(); key = {tuple(sorted(e)): k for k, e in enumerate(idx.T)}
            m = [key.get(tuple(sorted((j[a], j[b_])))) for a, b_ in idx.T]
            return None if any(v is None for v in m) else np.array(m)
        mb, mt = emap(s.beam_index), emap(s.member_index)
        if beams_only: mt = np.zeros(0, int)
        if mb is None or mt is None:
            return False, "member set not mirror-symmetric"
        for k in ("beam_A", "beam_E", "beam_G", "beam_Iy", "beam_Iz", "beam_J"):
            v = getattr(s, k).numpy().astype(np.float64)
            if not np.allclose(v[mb], v, rtol=rtol, atol=0): return False, f"{k} differs"
        for k in ("member_A", "member_E"):
            v = getattr(s, k).numpy().astype(np.float64)
            if len(mt) and not np.allclose(v[mt], v, rtol=rtol, atol=0): return False, f"{k} differs"
        return True, "symmetric"


def _x_all(dk):
    x = np.zeros(dk.n)
    for ids, xl, *_ in dk.lines: x[ids] = xl
    return x


def base_loads(mir):
    """dict layout_key -> left-side base coefficient vector (n_ld,), unnormalised (non-negative)."""
    dk, ld = mir.dk, mir.ld; p = mir.p; out = {}
    left_lines = [ln for ln in dk.lines if p[ln[0][0], 1] < mir.ymid - mir.tol]
    for cov, pos in LAYOUTS:
        fz = np.zeros(dk.n)
        if cov == "ax2":
            xc = dk.x0 + AX_CENTRE[pos] * dk.span; xs = [xc - 0.5 * dk.h, xc + 0.5 * dk.h]
            for xa in xs:
                for ids, xl, lo, hi, s in left_lines:
                    k = int(np.clip(np.searchsorted(xl, xa, side="right") - 1, 0, len(xl) - 2))
                    t = float(np.clip((xa - xl[k]) / (xl[k + 1] - xl[k]), 0, 1))
                    fz[ids[k]] -= 1 - t; fz[ids[k + 1]] -= t
        else:
            l = COV[cov] * dk.span
            xa = {"sup": dk.x0, "qtr": dk.x0 + 0.25 * dk.span - 0.5 * l, "mid": dk.x0 + 0.5 * dk.span - 0.5 * l, "all": dk.x0}[pos]
            for ids, xl, lo, hi, s in left_lines:
                ov = np.clip(np.minimum(hi, xa + l) - np.maximum(lo, xa), 0, None) / np.maximum(hi - lo, 1e-12)
                fz[ids] -= ov
        fz = np.where(dk.loadable, fz, 0.0)
        a = -fz[ld]; assert (a >= 0).all() and a.sum() > 0, (cov, pos)
        out[f"{cov}_{pos}"] = a
    return out


def load_set(mir, F_tot):
    """Rows: list of dict(layout, cov, pos, side, alpha | 'fs' | 'fa') and matrix A (K, n_ld).
    alpha rows are non-negative with total F_tot; 'fa' rows are the signed antisymmetric parts (same scale)."""
    B = base_loads(mir); perm = mir.perm; rows, A = [], []
    for key, a in B.items():
        cov, pos = key.split("_")
        for side in SIDES:
            f = a / a.sum() * F_tot
            if side == "R": f = f[perm]
            fs = 0.5 * (f + f[perm]); fa = 0.5 * (f - f[perm])
            for al in ALPHAS:
                v = fs + al * fa; assert v.min() >= -1e-9 * F_tot and abs(v.sum() - F_tot) < 1e-9 * F_tot
                rows.append(dict(layout=key, cov=cov, pos=pos, side=side, comp="alpha", alpha=al)); A.append(np.maximum(v, 0.0))
            rows.append(dict(layout=key, cov=cov, pos=pos, side=side, comp="fa", alpha=np.nan)); A.append(fa)
    return rows, np.array(A)


def ref_load(mir, F_tot):
    """Full symmetric uniform load (c100 base symmetrised) with total F_tot."""
    a = base_loads(mir)["c100_all"]; f = a / a.sum() * F_tot; return 0.5 * (f + f[mir.perm])


# ------------------------------------------------------------------------------------------------ metrics
def metrics(s, Q_pred, Q_true, U_ref):
    """Per row: gn (standard), eb = max_e |u_pred - u_FE| / U_ref, ew = max_e util(|dq|) / U_ref (seminorm),
    dmax = (max u_pred - max u_FE) / U_ref (signed), umax = max u_FE / U_ref."""
    f = D11.util_w(s)
    uP, uF = f(Q_pred), f(Q_true); uE = f(Q_pred - Q_true)
    gn, _ = D11.gn_batch(uP, uF)
    return dict(gn=gn, eb=np.abs(uP - uF).max(1) / U_ref, ew=uE.max(1) / U_ref, dmax=(uP.max(1) - uF.max(1)) / U_ref, umax=uF.max(1) / U_ref)
