"""Ablation abl14m: CAPACITY-MATCHED versions of the abl14 propagation ablations (abl14_models_L.py, NOT edited).

abl14 removes one propagation path of GNNLoadLin's load round T_k = I + M_k + S_k + Dcol_k Crow_k:
  L-local  : T_k = I + M_k + S_k          (gather/scatter removed)  -> 147,584 fewer parameters than L
  L-global : T_k = I + S_k + Dcol_k Crow_k (edge_mix removed)       ->  73,792 fewer parameters than L
abl14m gives the REMAINING propagation terms more basis matrices so that the parameter count equals L's:
every term is a models_loadlin_L._Basis(d_t, c, R, gain 0.3) per round (alpha: Linear(d_t, R) = (d_t + 1) R params;
W: R c c params) -> (d_t + 1 + c^2) R = 1153 R parameters per round and term (d_t 128, c 32), i.e. 9,224 R over K = 8.
L has 4 terms x R 8 = 32 "rank units" per round; the ablations keep 16 (local) / 24 (global). Matched allocation
(total rank per round restored to 4 R = 32, so the count equals L EXACTLY, difference 0):
  L-local-m  : edge_mix R 16, self_mix R 16                (2 terms x 2R)
  L-global-m : self_mix R 10, gather R 11, scatter R 11    (4R split over 3 terms; the remainder goes to the
               factored global term Dcol Crow, whose gather and scatter factors are kept balanced)
Nothing else changes: same encoder, trunks, lift, read-out, c, K, gain, forward code (GNNLoadLinAbl.loads, whose
einsums are rank-agnostic), no new layers or nonlinearities; strictly load-linear and node-permutation equivariant
exactly as L / abl14 (the coefficient heads alpha are functions of the structure trunk only).

Initialisation: the FULL GNNLoadLin is built first and the removed path deleted (GNNLoadLinAbl, i.e. identical RNG
consumption to L, so encoder / trunks / lift / read-out have exactly L's initial values for the same seed); then the
remaining propagation ModuleLists are replaced by fresh higher-rank _Basis modules (same class, same gain; the
1/sqrt(c R) scale keeps the variance of sum_r alpha_r W_r h independent of R) drawn inside torch.random.fork_rng, i.e.
from a copy of the global CPU RNG state right after L's construction, which is then restored. Hence the global RNG
stream after construction (dropout, everything downstream) is the same as for L and abl14. The propagation modules of
abl14m necessarily differ from L's (different shapes).
"""
from __future__ import annotations
import torch
import torch.nn as nn
import models_loadlin_L as LL
import abl14_models_L as AB

ABLM = ("local", "global")
TERMS = ("edge_mix", "self_mix", "gather", "scatter")       # construction order in GNNLoadLin


def ranks(ablate, R=8):
    """Basis rank per remaining term so that the total rank per round is 4 R (= L's)."""
    if ablate == "local":
        return dict(edge_mix=2 * R, self_mix=2 * R)
    if ablate == "global":
        g = -(-4 * R // 3)                                     # ceil(4R/3) for gather and scatter, rest to self_mix
        return dict(self_mix=4 * R - 2 * g, gather=g, scatter=g)
    raise ValueError(ablate)


class GNNLoadLinAblM(AB.GNNLoadLinAbl):
    def __init__(self, *args, ablate="local", **kw):
        assert ablate in ABLM, ablate
        super().__init__(*args, ablate=ablate, **kw)           # full L built (RNG as L), removed path deleted
        d_t, c, K, g = self.lift.in_features, self.c, self.K, 0.3
        self.ranks = ranks(ablate, self.R)
        with torch.random.fork_rng(devices=[]):
            for name in TERMS:
                if name in self.ranks:
                    assert hasattr(self, name)
                    setattr(self, name, nn.ModuleList([LL._Basis(d_t, c, self.ranks[name], g) for _ in range(K)]))
        for name in TERMS:
            if name not in self.ranks: assert not hasattr(self, name), name


def build(ablate, d=256, **kw):
    return GNNLoadLinAblM(d=d, ablate=ablate, **kw)
