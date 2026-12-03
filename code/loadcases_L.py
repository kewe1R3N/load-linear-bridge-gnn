"""Multi-load-case generator for the F0 member-force surrogate (vertical loads on deck nodes only).

Deck identification (from the data alone, matches the original generators gen_vierendeel / gen_arch / gen_girder):
  span coordinate x = pos[:, 0] (generators: panel stations x = linspace(0, span, n+1));
  deck nodes = nodes at the lowest z (vierendeel bottom chord, arch tie, girder grid; all z = 0);
  loadable   = deck nodes whose vertical translation is free (bc_mask_dof[:, 2] == 0) -> excludes end supports and piers;
  lines      = deck nodes grouped by y (2 lines for vierendeel / arch, n_g = 2..4 girder lines);
  sides      = 'R' if y > y_mid (midpoint of the deck y-range), else 'L'  (generators: R = yR side resp. girder j >= n_g/2,
               the centre line of a 3-line girder is 'L', exactly as the generator applies asym).
Original pattern (generator): F_z = -P (1 + g xi) (asym if side R else 1), xi = 2 (x - x_min) / span - 1, g ~ U(-0.3, 0.3),
  asym ~ U(0.7, 1.3), P ~ U(40, 250) kN (vierendeel, arch), U(30, 200) kN (girder). `check_original` reconstructs it.
Families (all magnitudes in N, same ranges as the generator P):
  full    : fresh draw of the generator pattern (P, g, asym).
  patch   : contiguous segment [x_a, x_a + l] of the span, l ~ U(0.1, 1.0) * span, x_a ~ U(x_min, x_max - l); nodal load
            -q * (overlap of the segment with the node's tributary interval / tributary length) [lumped UDL of intensity
            q / panel], q ~ U(P range); sides: both (p 0.5, factor 1 on L, asym ~ U(0.7, 1.3) on R), L only (0.25), R only (0.25).
  axles   : 1-3 axles (uniform), group load Q ~ U(P range) per axle per loaded line, per-axle factor U(0.6, 1.0), spacing
            s ~ U(0.5, 2.0) * mean panel length h, group fully on the span (trailing axle ~ U(x_min, x_max - (n-1) s));
            an axle at x between stations x_k <= x <= x_k+1 of a line is split by the lever rule:
            Q (1 - t) to node k and Q t to node k+1, t = (x - x_k) / (x_k+1 - x_k); shares landing on a support node go
            straight into the reaction and are dropped (the data never load supports). Sides as for patch.
  deadlive: full pattern with P (1 - rho) plus a patch (as above) with q = rho P, rho ~ U(0.2, 0.7) (live fraction).
  orig    : the structure's own stored load vector (training only).
Draws with no load on any loadable node are redrawn.
"""
import numpy as np

P_RANGE = {"vierendeel": (40e3, 250e3), "arch": (40e3, 250e3), "girder": (30e3, 200e3)}
TRAIN_MIX = (("orig", 0.25), ("full", 0.10), ("patch", 0.25), ("axles", 0.20), ("deadlive", 0.20))


class Deck:
    def __init__(self, pos, bc_mask_dof):
        p = np.asarray(pos, dtype=np.float64); bc = np.asarray(bc_mask_dof)
        self.n = len(p); x = p[:, 0]; self.x0, self.x1 = float(x.min()), float(x.max()); self.span = self.x1 - self.x0
        tol = 1e-4 * self.span
        deck = np.abs(p[:, 2] - p[:, 2].min()) < tol
        self.loadable = deck & (bc[:, 2] < 0.5)
        yk = np.round(p[:, 1] / tol).astype(np.int64)
        ys = p[deck, 1]; ymid = 0.5 * (ys.min() + ys.max())
        self.lines = []                                   # (node ids sorted by x, x, tributary lo, hi, side)
        for y in np.unique(yk[deck]):
            ids = np.flatnonzero(deck & (yk == y)); ids = ids[np.argsort(x[ids])]; xl = x[ids]
            mid = 0.5 * (xl[1:] + xl[:-1]); lo = np.r_[xl[0], mid]; hi = np.r_[mid, xl[-1]]
            self.lines.append((ids, xl, lo, hi, "R" if p[ids[0], 1] > ymid + tol else "L"))
        self.side = np.array([""] * self.n, dtype=object)
        for ids, *_r, s in self.lines: self.side[ids] = s
        self.h = float(np.mean([np.mean(np.diff(l[1])) for l in self.lines]))   # mean panel length
        self.xi = 2 * (x - self.x0) / self.span - 1

    def _fac(self, sides, asym):
        return {"both": {"L": 1.0, "R": asym}, "L": {"L": 1.0, "R": 0.0}, "R": {"L": 0.0, "R": 1.0}}[sides]

    def full(self, P, g, asym):
        fz = -P * (1 + g * self.xi) * np.where(self.side == "R", asym, 1.0)
        return np.where(self.loadable, fz, 0.0)

    def patch(self, xa, l, q, sides="both", asym=1.0):
        fz = np.zeros(self.n); fac = self._fac(sides, asym)
        for ids, xl, lo, hi, s in self.lines:
            ov = np.clip(np.minimum(hi, xa + l) - np.maximum(lo, xa), 0, None) / np.maximum(hi - lo, 1e-12)
            fz[ids] -= q * fac[s] * ov
        return np.where(self.loadable, fz, 0.0)

    def axles(self, xs, Qs, sides="both", asym=1.0):
        fz = np.zeros(self.n); fac = self._fac(sides, asym)
        for xa, Q in zip(xs, Qs):
            for ids, xl, lo, hi, s in self.lines:
                k = int(np.clip(np.searchsorted(xl, xa, side="right") - 1, 0, len(xl) - 2))
                t = float(np.clip((xa - xl[k]) / (xl[k + 1] - xl[k]), 0, 1))
                fz[ids[k]] -= Q * fac[s] * (1 - t); fz[ids[k + 1]] -= Q * fac[s] * t
        return np.where(self.loadable, fz, 0.0)

    # ---- random draws -------------------------------------------------------------------------------------------
    def _sides(self, rs):
        u = rs.random(); return ("both", float(rs.uniform(0.7, 1.3))) if u < 0.5 else (("L", 1.0) if u < 0.75 else ("R", 1.0))

    def draw(self, kind, rs, prange):
        for _ in range(100):
            P = float(rs.uniform(*prange))
            if kind == "full":
                g, asym = float(rs.uniform(-0.3, 0.3)), float(rs.uniform(0.7, 1.3)); fz = self.full(P, g, asym)
                meta = dict(P=P, g=g, asym=asym)
            elif kind == "patch":
                l = float(rs.uniform(0.1, 1.0)) * self.span; xa = float(rs.uniform(self.x0, self.x1 - l)); sd, asym = self._sides(rs)
                fz = self.patch(xa, l, P, sd, asym); meta = dict(q=P, xa=xa, l=l, sides=sd, asym=asym)
            elif kind == "axles":
                na = int(rs.integers(1, 4)); s = float(rs.uniform(0.5, 2.0)) * self.h
                x0 = float(rs.uniform(self.x0, self.x1 - (na - 1) * s)); xs = [x0 + k * s for k in range(na)]
                Qs = [P * float(rs.uniform(0.6, 1.0)) for _ in range(na)]; sd, asym = self._sides(rs)
                fz = self.axles(xs, Qs, sd, asym); meta = dict(xs=xs, Qs=Qs, sides=sd, asym=asym)
            elif kind == "deadlive":
                rho, g, asym = float(rs.uniform(0.2, 0.7)), float(rs.uniform(-0.3, 0.3)), float(rs.uniform(0.7, 1.3))
                l = float(rs.uniform(0.1, 1.0)) * self.span; xa = float(rs.uniform(self.x0, self.x1 - l)); sd, asym2 = self._sides(rs)
                fz = self.full(P * (1 - rho), g, asym) + self.patch(xa, l, rho * P, sd, asym2)
                meta = dict(P=P, rho=rho, g=g, asym=asym, xa=xa, l=l, sides=sd, asym_live=asym2)
            else:
                raise ValueError(kind)
            if np.abs(fz).max() > 1e-6 * P:
                return fz, dict(kind=kind, **meta)
        raise RuntimeError("no non-zero load drawn")

    def draw_mix(self, rs, prange, mix=TRAIN_MIX):
        names, w = zip(*mix); kind = names[int(rs.choice(len(names), p=np.array(w) / sum(w)))]
        return (None, dict(kind="orig")) if kind == "orig" else self.draw(kind, rs, prange)

    # ---- fixed sweeps -----------------------------------------------------------------------------------------
    def sweep_patch(self, q, frac=0.2, npos=20):
        l = frac * self.span
        return [(self.patch(xa, l, q), dict(kind="sw_patch", xa=float(xa), l=l, q=q)) for xa in np.linspace(self.x0, self.x1 - l, npos)]

    def sweep_axles(self, Q, npos=20):
        s = self.h                                         # 2 axles, spacing = mean panel length, both sides, equal load
        return [(self.axles([xa - s, xa], [Q, Q]), dict(kind="sw_axle2", xs=[float(xa - s), float(xa)], Q=Q, s=s))
                for xa in np.linspace(self.x0 + s, self.x1, npos)]


def to_load_vec(fz):
    X = np.zeros((len(fz), 3)); X[:, 2] = fz; return X


def check_original(deck, F):
    """Least-squares fit of the generator pattern to a stored load F (Nn, 3); returns (P, g, asym, max rel residual)."""
    v = -F[:, 2]; K = deck.loadable; L_ = K & (deck.side == "L"); R_ = K & (deck.side == "R")
    c, d = np.linalg.lstsq(np.c_[np.ones(L_.sum()), deck.xi[L_]], v[L_], rcond=None)[0]; P, g = c, d / c
    asym = float(np.median(v[R_] / (P * (1 + g * deck.xi[R_]))))
    rec = deck.full(P, g, asym)
    loaded_ok = bool(np.array_equal(np.abs(F[:, 2]) > 0, K)) and bool(np.abs(F[:, :2]).max() == 0)
    return float(P), float(g), asym, float(np.abs(rec - F[:, 2]).max() / np.abs(F[:, 2]).max()), loaded_ok
