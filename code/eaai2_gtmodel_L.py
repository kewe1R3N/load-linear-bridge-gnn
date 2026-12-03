"""Graph-Transformer baseline "T" for EAAI v2 batch 2 (new file; models_L.py is NOT edited).

GraphGPS-style direct force predictor (Rampasek et al., NeurIPS 2022, "Recipe for a General, Powerful, Scalable Graph
Transformer"): every layer runs a LOCAL message-passing block and a GLOBAL multi-head self-attention block over all nodes of
the same graph in parallel, sums them and applies a feed-forward block:

    h_loc  = MPLayer(h)                                   (models_L.MPLayer: message MLP on [h_i, h_j, e_ij], mean agg., residual + LN)
    h_att  = LN(h + Dropout(MHA(h, h, h; key_padding_mask)))   per graph (dense batch with padding mask; no cross-graph attention)
    h      = LN(h_sum + FFN(h_sum)),  h_sum = h_loc + h_att

Inputs, scales, encoders and output heads are those of model F (models_L.GNNForceL, decode 'direct'): node inputs = graph-centred
coordinates / L_ref, load / s_F, bc mask (12); edge inputs = direction, L / L_ref, relative stiffness (6), truss flag (11);
member heads on [h_i, h_j, e_ij]; outputs scaled by s_F (N) and s_F L_ref (moments) -> degree-1 homogeneous in the load, as F.
No positional encoding beyond the node coordinates that every other model receives; nothing is derived from labels.

Default hyper-parameters (d 216, 5 layers, 8 heads, FFN 2d, dropout 0.05) give 3,682,969 parameters (L: 3,682,784, +0.005 %).
"""
from __future__ import annotations
import torch
import torch.nn as nn
import models_L as L

T_DEFAULT = dict(d=216, n_layers=5, heads=8, ffn_mult=2, dropout=0.05)


def dense_batch(h, batch):
    """(n, d) node features of contiguous graphs -> (G, Nmax, d) zero-padded and the (G, Nmax) validity mask.
    Requires nodes of each graph to be contiguous and graphs in increasing order (models_L / real_force2_L collate)."""
    G = int(batch.max()) + 1
    cnt = torch.bincount(batch, minlength=G)
    ptr = torch.zeros(G + 1, dtype=torch.long, device=h.device); ptr[1:] = torch.cumsum(cnt, 0)
    idx = torch.arange(h.shape[0], device=h.device) - ptr[batch]
    nmax = int(cnt.max())
    x = h.new_zeros(G, nmax, h.shape[1]); x[batch, idx] = h
    mask = torch.zeros(G, nmax, dtype=torch.bool, device=h.device); mask[batch, idx] = True
    return x, mask, idx


class GPSLayer(nn.Module):
    def __init__(self, d, d_e, heads, ffn_mult, dropout):
        super().__init__()
        self.local = L.MPLayer(d, d_e, "mean")
        self.att = nn.MultiheadAttention(d, heads, dropout=0.0, batch_first=True)
        self.ln_att = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, ffn_mult * d), nn.SiLU(), nn.Dropout(dropout), nn.Linear(ffn_mult * d, d))
        self.ln_ffn = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, h, src, dst, e, batch):
        h_loc = self.drop(self.local(h, src, dst, e))
        x, mask, idx = dense_batch(h, batch)
        y, _ = self.att(x, x, x, key_padding_mask=~mask, need_weights=False)
        h_att = self.ln_att(h + self.drop(y[batch, idx]))
        s = h_loc + h_att
        return self.ln_ffn(s + self.drop(self.ffn(s)))


class GNNGraphTransformer(L.GNNForceL):
    """Model T. Re-uses GNNForceL's feature construction (_scales, _edges), its heads (_direct) and forward_all; only the
    encoder stack differs. global_mode is 'none' for the parent (no virtual node / attention blocks of GNNForceL)."""
    def __init__(self, d=216, n_layers=5, heads=8, ffn_mult=2, dropout=0.05, **_ignored):
        nn.Module.__init__(self)
        assert d % heads == 0 and d % 4 == 0
        self.d_glob = 0; self.global_mode = "gps"; self.use_stiffness = True; self.invariant = True
        self.decode = "direct"; self.refine_steps = 0
        self.hp = dict(d=d, n_layers=n_layers, heads=heads, ffn_mult=ffn_mult, dropout=dropout)
        self.node_enc = L._mlp(L.D_NODE, d, d, 2)
        self.edge_enc = L._mlp(L.D_EDGE, d // 4, d // 4, 2)
        self.gps = nn.ModuleList([GPSLayer(d, d // 4, heads, ffn_mult, dropout) for _ in range(n_layers)])
        self.drop = nn.Dropout(dropout)
        dm = 2 * d + L.D_EDGE
        self.truss_head = L._mlp(dm, d, 1, 3, dropout)
        self.beam_head = L._mlp(dm, d, 6, 3, dropout)

    def _encode(self, b, sF, Lref, kref):
        x = L.node_inputs(b, sF, Lref)
        src, dst, e, M = self._edges(b, kref, Lref)
        ee = self.edge_enc(e)
        h = self.node_enc(x)
        for layer in self.gps:
            h = layer(h, src, dst, ee, b.batch)
        return h, src, dst, e, M, x


def build_T(**kw):
    hp = dict(T_DEFAULT); hp.update(kw)
    return GNNGraphTransformer(**hp)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


if __name__ == "__main__":
    import models_loadlin_L as LL
    nL = n_params(LL.GNNLoadLin(d=256)); m = build_T(); nT = n_params(m)
    print(f"T {nT} parameters, L {nL}, ratio {nT / nL:.4f}, hp {m.hp}")
