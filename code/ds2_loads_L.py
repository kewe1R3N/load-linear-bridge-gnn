"""ds2 dataset load cases (all three families). New module; loadcases_L / eaai_loads_L / build_multiload_L / arch19v2_loads_L
are imported, NOT edited. Behaviour is exactly arch19v2_loads_L except that the design level is read from the neutral key:
  prange(z) = (0.3, 1.3) x z['ds2_P_des']  (unfactored HL-93 live load per loadable node); dead(z) = z['ds2_dead_load_vec'][:, 2].
OPTIONAL extra kind 'lines' (OFF by default; p_lines = 0 reproduces arch19v2_loads_L draw for draw, RNG stream untouched):
  a contiguous subset of deck lines (sorted by y; one or several adjacent lines, a proper subset when there are >= 2 lines) is
  loaded, the other lines not -- an HL-93-like lane placement that excites within-side line differences, which the existing
  kinds never do on multi-line decks (op16). Sub-kind 'patch' (p 0.6: segment length U(0.1, 1) span, intensity q ~ prange) or
  'axles' (p 0.4: 1-3 axles, spacing U(0.5, 2) panel, Q ~ prange x U(0.6, 1)); lever rule along x as Deck.axles.
"""
import numpy as np
import loadcases_L as LC
import eaai_loads_L as EL
import build_multiload_L as BM

F_LO, F_HI = 0.3, 1.3


def prange(z):
    P = float(np.asarray(z["ds2_P_des"])); return (F_LO * P, F_HI * P)


def dead(z):
    return np.asarray(z["ds2_dead_load_vec"], dtype=np.float64)[:, 2]


def dead_parts(z):
    return np.asarray(z["ds2_dead_dc_vec"], np.float64)[:, 2], np.asarray(z["ds2_dead_dw_vec"], np.float64)[:, 2]


def draw_lines(dk, rs, pr):
    """'lines' kind: contiguous proper subset of deck lines loaded (patch or axles)."""
    m = len(dk.lines)
    for _ in range(100):
        if m >= 2:
            sub = [(a, b) for a in range(m) for b in range(a, m) if not (a == 0 and b == m - 1)]
            a, b = sub[int(rs.integers(len(sub)))]
        else:
            a, b = 0, 0
        on = set(range(a, b + 1)); P = float(rs.uniform(*pr)); fz = np.zeros(dk.n)
        if rs.random() < 0.6:
            l = float(rs.uniform(0.1, 1.0)) * dk.span; xa = float(rs.uniform(dk.x0, dk.x1 - l))
            for q, (ids, xl, lo, hi, s) in enumerate(dk.lines):
                if q in on: fz[ids] -= P * np.clip(np.minimum(hi, xa + l) - np.maximum(lo, xa), 0, None) / np.maximum(hi - lo, 1e-12)
            meta = dict(sub="patch", xa=xa, l=l, q=P)
        else:
            na = int(rs.integers(1, 4)); s_ = float(rs.uniform(0.5, 2.0)) * dk.h; x0 = float(rs.uniform(dk.x0, dk.x1 - (na - 1) * s_))
            xs = [x0 + k * s_ for k in range(na)]; Qs = [P * float(rs.uniform(0.6, 1.0)) for _ in range(na)]
            for xa, Q in zip(xs, Qs):
                for q, (ids, xl, lo, hi, s) in enumerate(dk.lines):
                    if q not in on: continue
                    k = int(np.clip(np.searchsorted(xl, xa, side="right") - 1, 0, len(xl) - 2)); t = float(np.clip((xa - xl[k]) / (xl[k + 1] - xl[k]), 0, 1))
                    fz[ids[k]] -= Q * (1 - t); fz[ids[k + 1]] -= Q * t
            meta = dict(sub="axles", xs=xs, Qs=Qs)
        fz = np.where(dk.loadable, fz, 0.0)
        if np.abs(fz).max() > 1e-6 * P: return fz, dict(kind="lines", lines=(a, b), **meta)
    raise RuntimeError("no non-zero 'lines' load drawn")


def sample_train(dk, rs, z, sampler="R0", p_lines=0.0):
    """eaai_loads_L.sample_train with the per-structure range; with p_lines > 0 a 'lines' case is drawn with probability p_lines
    (one extra rs.random() per draw, only when p_lines > 0)."""
    if p_lines > 0 and rs.random() < p_lines: return draw_lines(dk, rs, prange(z))
    return EL.sample_train(dk, rs, prange(z), sampler)


def cases(dk, P_ref, z, rs):
    """build_multiload_L.cases with the per-structure range (= arch19v2_loads_L.cases)."""
    pr = prange(z)
    out = dk.sweep_patch(P_ref, 0.2, 20) + dk.sweep_axles(P_ref, 20) + [dk.draw(k, rs, pr) for k in BM.RAND_KINDS]
    return [o[0] for o in out], [o[1]["kind"] if o[1]["kind"] not in BM.RAND_KINDS else "rand_" + o[1]["kind"] for o in out], [o[1] for o in out]
