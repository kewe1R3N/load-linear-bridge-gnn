"""AGNO-derived baseline "A": the attention-based graph neural operator of Vo and Lee (Eng. Appl. Artif. Intell. 180 (2026)
115232; public code github.com/duytrungvo/AGNO, MIT licence, commit 04d9fb1, file lib/model_graph.py, class AGNO), adapted
to the cross-structure member-force task. New file, written after the v2 freeze (2026-11-26); exploratory baseline.

Kept from the published model (re-implemented without torch_geometric, same operations):
  encoder        x -> GELU(Linear(x))
  N_layer times  GNOBlock: W_ij = phi(edge features) reshaped (C, C), phi = Linear-ReLU-Linear-ReLU-Linear with hidden width
                 ker_width, symmetrised 0.5 (W + W^T); message m_{j->i} = x_j W_ij; SUM over neighbours; x <- LayerNorm(x + sum)
                 GlobalAttentionBlock: score = Linear-Tanh-Linear(x); softmax over the nodes of the graph; context = sum of
                 alpha x; x <- LayerNorm(x + MLP([x, context]))  (MLP = Linear-GELU-Linear)
  N_layer = 6 (published); width C: 64 published ("pub", 1 934 285 parameters), 81 for parameter parity with L ("aligned", default; 3 658 578 against 3 682 784)
Changed, because the published model predicts nodal displacements of ONE fixed graph with fixed sections and supports from
[coordinates, load]:
  node input     models_L.node_inputs (12): graph-centred position / L_ref, load / s_F, the six restraint flags
                 (published: 4 = coordinates and one load component; supports were not an input)
  edge features  the 11 of models_L.GNNForceL._edges: direction, L / L_ref, relative stiffness (6), truss flag
                 (published edge_dim 4; sections were fixed)
  output         member forces through the heads of the generic baseline GNNForceL (MLP on [h_i, h_j, e_ij] -> truss N,
                 beam 6 basic forces), scaled by s_F and L_ref as in every model of this study
                 (published: Linear head to nodal displacements, zeroed at supports)
The load enters as a node input, so the model is NOT linear in the load (as published).
Interface: forward_all(b) -> {"truss": (Mt,), "beam": (Mb, 6)} like GNNForceL / GNNLoadLin; constructor accepts and ignores
the GNNLoadLin keywords so that the L trainer can build it (eaai2_agno_train_L.py).
"""
from __future__ import annotations
import torch
import torch.nn as nn
import models_L as L

WIDTH = {"aligned": 81, "pub": 64}


def _softmax_per_graph(s, batch, G):
    mx = s.new_full((G,), -1e30).scatter_reduce(0, batch, s, reduce="amax", include_self=True)
    e = torch.exp(s - mx[batch]); z = s.new_zeros(G).index_add_(0, batch, e)
    return e / z[batch]


class GNOBlock(nn.Module):
    def __init__(self, width, ker_in, ker_width):
        super().__init__()
        self.width = width
        self.phi = nn.Sequential(nn.Linear(ker_in, ker_width), nn.ReLU(), nn.Linear(ker_width, ker_width), nn.ReLU(), nn.Linear(ker_width, width * width))
        self.ln = nn.LayerNorm(width)

    def forward(self, x, src, dst, e):
        C = self.width; W = self.phi(e).view(-1, C, C); W = 0.5 * (W + W.transpose(-1, -2))
        m = torch.bmm(x[src].unsqueeze(1), W).squeeze(1)
        return self.ln(x + torch.zeros_like(x).index_add_(0, dst, m))


class GlobalAttentionBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.att_mlp = nn.Sequential(nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 1))
        self.msg_mlp = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, width))
        self.ln = nn.LayerNorm(width)

    def forward(self, x, batch, G):
        alpha = _softmax_per_graph(self.att_mlp(x).squeeze(-1), batch, G)
        ctx = x.new_zeros(G, x.shape[1]).index_add_(0, batch, x * alpha.unsqueeze(-1))
        return self.ln(x + self.msg_mlp(torch.cat([x, ctx[batch]], -1)))


class GNNAgno(nn.Module):
    VARIANT = "aligned"

    def __init__(self, d=256, n_layers=6, width=None, dropout=0.05, **_ignored):
        super().__init__()
        C = width or WIDTH[self.VARIANT]; self.C = C
        self.global_mode = "agno"; self.invariant = True; self.decode = "direct"; self.refine_steps = 0
        self.enc = nn.Sequential(nn.Linear(L.D_NODE, C), nn.GELU())
        self.gno = nn.ModuleList([GNOBlock(C, L.D_EDGE, C) for _ in range(n_layers)])
        self.glob = nn.ModuleList([GlobalAttentionBlock(C) for _ in range(n_layers)])
        dm = 2 * C + L.D_EDGE
        self.truss_head = L._mlp(dm, d, 1, 3, dropout)
        self.beam_head = L._mlp(dm, d, 6, 3, dropout)

    def forward_all(self, b, refine_steps=None):
        sF, Lref, kref = L.graph_scales(b); G = sF.shape[0]
        mem = torch.cat([b.member_index.long(), b.beam_index.long()], 1); M = mem.shape[1]; Mt = b.member_index.shape[1]
        src = torch.cat([mem[0], mem[1]]); dst = torch.cat([mem[1], mem[0]])
        dv = b.pos[dst].float() - b.pos[src].float(); Ln = dv.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        gm = L.graph_of_members(b); k = L.member_stiffness_rel(b, kref, Lref)
        e = torch.cat([dv / Ln, Ln / Lref[torch.cat([gm, gm])].unsqueeze(-1), torch.cat([k, k], 0)], -1)
        x = self.enc(L.node_inputs(b, sF, Lref))
        for gno, glob in zip(self.gno, self.glob):
            x = glob(gno(x, src, dst, e), b.batch, G)
        z = torch.cat([x[src[:M]], x[dst[:M]], e[:M]], -1)
        s = sF[gm[Mt:]].unsqueeze(-1); scale = torch.cat([s, s * Lref[gm[Mt:]].unsqueeze(-1).expand(-1, 5)], -1)
        return {"truss": self.truss_head(z[:Mt]).squeeze(-1) * sF[gm[:Mt]], "beam": self.beam_head(z[Mt:]) * scale}

    def forward_force(self, b):
        return self.forward_all(b)

    def forward(self, b):
        return self.forward_all(b)


class GNNAgnoPub(GNNAgno):
    VARIANT = "pub"


if __name__ == "__main__":
    for cls in (GNNAgno, GNNAgnoPub):
        m = cls(); print(cls.__name__, "width", m.C, "parameters", sum(p.numel() for p in m.parameters()),
                         "heads", sum(p.numel() for n_, p in m.named_parameters() if "head" in n_))
