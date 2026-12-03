"""Ablation abl14: propagation-path ablations of the load-linear model GNNLoadLin (models_loadlin_L.py, NOT edited).

GNNLoadLin's load round k (models_loadlin_L.GNNLoadLin.loads) is
    h <- h + m + s + gout            i.e.  T_k = I + M_k + S_k + Dcol_k Crow_k
  M_k  (edge_mix[k], coefficients ae[k] = edge_mix[k].alpha(t_ij) per DIRECTED member edge j->i):
         m_i = mean_{j: (j->i) member edge} sum_r a^k_r(t_ji) U^k_r h_j            neighbour (member-graph) message
  S_k  (self_mix[k], bs[k] = self_mix[k].alpha(t_i)):  s_i = sum_r b^k_r(t_i) V^k_r h_i          self / node update
  Dcol_k Crow_k (gather[k] + scatter[k], cg[k], ds[k]):
         g_G = mean_{i in G} sum_r c^k_r(t_i) P^k_r h_i  (Crow: c x (n c) gather into a c-dim graph state)
         gout_i = sum_r d^k_r(t_i) Q^k_r g_G               (Dcol: (n c) x c scatter back)  -> rank <= c per graph
The structure encoder (node_enc, edge_enc, MPLayer x5 + VirtualNode x5, trunks) and lift / read-out are unchanged.

GNNLoadLinAbl(ablate=...):
  "none"   : identical computation to GNNLoadLin (same state_dict; used for the bit-identity check)
  "local"  : L-local, T_k = I + M_k + S_k        (gather / scatter modules and their coefficient heads removed)
  "global" : L-global, T_k = I + S_k + Dcol Crow (edge_mix modules and their coefficient heads removed)
Construction: the FULL GNNLoadLin is built first (so torch's init RNG stream is consumed exactly as for L and every
shared parameter has the same initial value as in L with the same seed); the unused ModuleLists are then deleted.
"""
from __future__ import annotations
import torch
import models_L as L
import models_loadlin_L as LL

_Orig = LL.GNNLoadLin          # captured at import (abl14_train_L may later rebind LL.GNNLoadLin to a factory)
ABL = ("none", "local", "global")


class GNNLoadLinAbl(_Orig):
    def __init__(self, *args, ablate="none", **kw):
        super().__init__(*args, **kw)
        assert ablate in ABL, ablate
        assert not self.nonlin, "abl14 is defined for the linear model only"
        self.ablate = ablate
        self.use_edge = ablate != "global"
        self.use_glob = ablate != "local"
        if not self.use_edge: del self.edge_mix
        if not self.use_glob: del self.gather; del self.scatter

    def structure(self, b):
        _, Lref, kref = L.graph_scales(b)
        G = Lref.shape[0]
        x = L.node_inputs(b, torch.ones_like(Lref), Lref)
        x = torch.cat([x[:, :3], torch.zeros_like(x[:, 3:6]), x[:, 6:]], -1)
        src, dst, e, M = L.GNNForceL._edges(self, b, kref, Lref)
        ee = self.edge_enc(e); h = self.node_enc(x); gv = self.g0.expand(G, -1)
        for i, layer in enumerate(self.layers):
            h = self.drop(layer(h, src, dst, ee))
            h, gv = self.vnodes[i](h, b.batch, gv)          # encoder virtual node: kept in every variant
        t_n = self.node_trunk(h)
        t_e = self.edge_trunk(torch.cat([h[src], h[dst], e], -1))
        Mt = b.member_index.shape[1]
        tm = torch.cat([t_e[:M], t_e[M:]], -1)
        S = dict(G=G, Lref=Lref, src=src, dst=dst, M=M, Mt=Mt, batch=b.batch, n=b.pos.shape[0],
                 lift=self.lift(t_n).view(-1, self.c, 3),
                 ae=[m.coeff(t_e) for m in self.edge_mix] if self.use_edge else None,
                 bs=[m.coeff(t_n) for m in self.self_mix],
                 cg=[m.coeff(t_n) for m in self.gather] if self.use_glob else None,
                 ds=[m.coeff(t_n) for m in self.scatter] if self.use_glob else None,
                 Rt=self.truss_ro(tm[:Mt]).view(-1, 1, 2 * self.c), Rb=self.beam_ro(tm[Mt:]).view(-1, 6, 2 * self.c))
        S["gm"] = L.graph_of_members(b)
        return S

    def loads(self, S, F):
        C = F.shape[0]; batch, G = S["batch"], S["G"]
        fmag = F.norm(dim=-1)
        sF = fmag.new_zeros(C, G).scatter_reduce(1, batch.expand(C, -1), fmag, reduce="amax", include_self=True).clamp(min=1e-9)
        h = torch.einsum("nab,Cnb->Cna", S["lift"], F / sF[:, batch].unsqueeze(-1))
        src, dst, n = S["src"], S["dst"], S["n"]
        for k in range(self.K):
            if self.use_edge:
                Wh = self.edge_mix[k].apply_nodes(h)
                msg = torch.einsum("er,Cerc->Cec", S["ae"][k], Wh[:, src])
                m = LL._scatter_mean(msg, dst, n, 1)
            s = torch.einsum("nr,Cnrc->Cnc", S["bs"][k], self.self_mix[k].apply_nodes(h))
            if self.use_glob:
                gin = torch.einsum("nr,Cnrc->Cnc", S["cg"][k], self.gather[k].apply_nodes(h))
                gG = LL._scatter_mean(gin, batch, G, 1)
                gout = torch.einsum("nr,Cnrc->Cnc", S["ds"][k], self.scatter[k].apply_nodes(gG)[:, batch])
            # same summation order as the parent (h + m + s + gout) so that "none" is bit-identical
            if self.use_edge and self.use_glob:
                h = h + m + s + gout
            elif self.use_edge:
                h = h + m + s
            else:
                h = h + s + gout
        M, Mt = S["M"], S["Mt"]
        hm = torch.cat([h[:, src[:M]], h[:, dst[:M]]], -1)
        qt = torch.einsum("moc,Cmc->Cmo", S["Rt"], hm[:, :Mt]).squeeze(-1)
        qb = torch.einsum("moc,Cmc->Cmo", S["Rb"], hm[:, Mt:])
        gm = S["gm"]; Lr = S["Lref"]
        truss = qt * sF[:, gm[:Mt]]
        s_ = sF[:, gm[Mt:]].unsqueeze(-1)
        scale = torch.cat([s_, s_ * Lr[gm[Mt:]].view(1, -1, 1).expand(C, -1, 5)], -1)
        return {"truss": truss, "beam": qb * scale}


def build(ablate, d=256, **kw):
    return GNNLoadLinAbl(d=d, ablate=ablate, **kw)
