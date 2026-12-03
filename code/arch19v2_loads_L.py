"""arch19 v2 dataset load cases with per-structure, design-tied magnitudes. New module; loadcases_L.py, eaai_loads_L.py and
build_multiload_L.py are imported, NOT edited.

What changes (and nothing else):
  The random-case magnitude range `prange` that the existing draws take as an argument (loadcases_L.Deck.draw / draw_mix,
  eaai_loads_L.sample_train / draw_oneside / draw_offset) is no longer the fixed family constant loadcases_L.P_RANGE['arch'] =
  (40, 250) kN but a per-structure range
        prange(structure) = (F_LO * P_des, F_HI * P_des),  F_LO, F_HI = 0.3, 1.3,
  where P_des = arch2_P_des stored in the file = unfactored HL-93 live load (LL + IM, multiple presence, full span, all
  design lanes) / number of loadable deck nodes. So a 'full' case carries between 0.3 and 1.3 x the design live load in total
  (times the generator gradient / side factor), a 'patch' of length l carries the same intensity over l, etc.
  The sweeps (sw_patch / sw_axle2) keep their definition q = Q = P_ref, with P_ref fitted from the stored pattern as before;
  the v2 generator draws the stored P as U(0.3, 1.3) x P_des, so the sweeps are also design-tied.
  Kinds, kind probabilities (R0 / R1), RNG consumption order, sweep positions and patterns are unchanged (the same code runs,
  only `prange` differs).
Dead load: dead(z) returns the stored unfactored DC + DW nodal load (dead_load_vec); being a load vector, the surrogate's
prediction for it is simply H f_dead, and dead + live = H (f_dead + f_live) (linearity).
"""
import numpy as np
import loadcases_L as LC
import eaai_loads_L as EL
import build_multiload_L as BM

F_LO, F_HI = 0.3, 1.3


def prange(z):
    P = float(np.asarray(z["arch2_P_des"])); return (F_LO * P, F_HI * P)


def dead(z):
    return np.asarray(z["dead_load_vec"], dtype=np.float64)[:, 2]


def sample_train(dk, rs, z, sampler="R0"):
    """eaai_loads_L.sample_train with the per-structure range (R0 = Deck.draw_mix, R1 adds oneside / offset kinds)."""
    return EL.sample_train(dk, rs, prange(z), sampler)


def cases(dk, P_ref, z, rs):
    """build_multiload_L.cases with the per-structure range: 20 sw_patch + 20 sw_axle2 (q = Q = P_ref) + 10 random."""
    pr = prange(z)
    out = dk.sweep_patch(P_ref, 0.2, 20) + dk.sweep_axles(P_ref, 20) + [dk.draw(k, rs, pr) for k in BM.RAND_KINDS]
    return [o[0] for o in out], [o[1]["kind"] if o[1]["kind"] not in BM.RAND_KINDS else "rand_" + o[1]["kind"] for o in out], [o[1] for o in out]
