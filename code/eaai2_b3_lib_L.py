"""Batch-3 building blocks (new file; nothing existing is edited): the R3 sampler and the torsion-weighted loss B, as
factories around the UNCHANGED eaai2_loads_L functions. Used by code/eaai2_b3_train_L.py (in-process rebinding) and
code/eaai2_b3_checks_L.py (unit checks).
"""
import numpy as np

FAMS = ("vierendeel", "arch", "girder")


def make_draw_train_r3(draw_train, prange, p_single=0.15, mag="node"):
    """R3 = (1 - p) x <draw_train as given, i.e. the run's R2> + p x 'single'. Per case, on the structure's stream rs:
    u = rs.random(); u < p -> P = rs.uniform(*prange), node = loadable[rs.integers(n_loadable)], fz[node] = -kappa P
    (kappa 1 for mag 'node', 0.5 n_loadable for 'halfdeck'); else draw_train(dk, rs, b, fam, a) unchanged."""
    assert mag in ("node", "halfdeck") and 0.0 < p_single < 1.0

    def draw_train_r3(dk, rs, b, fam, a):
        if rs.random() < p_single:
            pr = prange(b, fam, a); ld = np.flatnonzero(dk.loadable)
            P = float(rs.uniform(*pr)); k = int(ld[rs.integers(len(ld))])
            kap = 0.5 * len(ld) if mag == "halfdeck" else 1.0
            fz = np.zeros(dk.n); fz[k] = -kap * P
            return fz, dict(kind="single", node=k, P=P, kap=kap)
        return draw_train(dk, rs, b, fam, a)
    return draw_train_r3


def torsion_term(it, d, q, y, s, mt, a):
    """sum over beam torsion entries of w_member x smoothL1(T_pred / s, T_FE / s), divided by loss_b's force-term denominator
    (number of q entries, or the sum of the member weights wq when --loss_members main | weighted)."""
    import torch
    mb = it.beam_index.shape[1]
    if mb == 0: return q.sum() * 0.0
    idx = mt + 1 + 6 * torch.arange(mb, device=q.device)                  # q order [truss N | beam N, T, My_i, My_j, Mz_i, Mz_j]
    lt = torch.nn.functional.smooth_l1_loss(q[idx] / s[idx], y[idx] / s[idx], reduction="none")
    wm = None
    if a.loss_members != "all" and getattr(d, "main", None) is not None:
        wm = d.main if a.loss_members == "main" else d.main + a.loss_nonmain_w * (1 - d.main)
    if wm is None: return lt.sum() / q.numel()
    return (wm[:mb] * lt).sum() / (wm[mb:].sum() + 6 * wm[:mb].sum())


def make_loss_b_tors(loss_b, w):
    """loss = loss_b(...) (unchanged) + (w - 1) x torsion_term(...): the torsion entries' smooth-L1 terms of loss B's force term
    are multiplied by w, everything else (other components, utilisation term, member weights, --loss_weight) unchanged."""
    def loss_b_tors(it, d, q, y, s, e, mt, util, a, dev):
        return loss_b(it, d, q, y, s, e, mt, util, a, dev) + (w - 1.0) * torsion_term(it, d, q, y, s, mt, a)
    return loss_b_tors
