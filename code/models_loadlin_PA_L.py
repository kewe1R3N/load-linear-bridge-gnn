"""Two controls for the stiffness-gated model GNNLoadLinK (new file, written after the v2 freeze, 2026-11-24; exploratory).
The network of both is GNNLoadLin (models_loadlin_L, not modified): same streams, mean aggregation, c = 32, K = 8.

GNNLoadLinP  "L + mechanics filter" (knowledge as a RULE in front of an unchanged network)
    models_loadlin_K_L.mechanics(b) gives the members with zero coupling to the active DOFs and the active-and-free mask P.
    Those members are removed from the graph given to GNNLoadLin, the 6 restraint flags are replaced by 1 - P, and the removed
    members get force 0. Nothing else changes (no stiffness gating, no DOF-typed state, no sum aggregation).

GNNLoadLinA  "L + coupling feature + augmentation" (knowledge as INFORMATION plus EXAMPLES)
    The graph keeps every member. One extra edge feature says whether the member couples an active DOF (0 / 1, from the same
    mechanics). In training mode only, the zero-coupling TRUSS members of every graph are randomly changed (FE targets are
    unaffected because such members carry no force):
        25 % unchanged | 25 % all removed | 25 % a random subset removed | 25 % a random subset removed and random new ones added
    New members join two nodes of the graph that have equal height, in-plane translations inactive at both, and a distance of at
    most 1.5 x the longest existing zero-coupling member; section of a random existing one. Removed members get output 0; added
    members have no output. At evaluation nothing is changed.
Both keep the exact load linearity of GNNLoadLin. GNNLoadLinP is invariant to zero-coupling members by construction; GNNLoadLinA
is not (it can only learn it).
"""
from __future__ import annotations
import copy
import torch
import torch.nn as nn
import models_L as L
import models_loadlin_L as LL
import models_loadlin_K_L as LK


def _subset(b, keep_t, keep_b, extra=None):
    """Shallow copy of batch b with trusses / beams restricted to boolean masks; extra = (index (2, k), A (k,), E (k,)) trusses appended."""
    c = copy.copy(b); Mt, Mb = b.member_index.shape[1], b.beam_index.shape[1]
    for k, v in list(vars(b).items()):
        if not torch.is_tensor(v): continue
        if k == "member_index": setattr(c, k, v[:, keep_t])
        elif k == "beam_index": setattr(c, k, v[:, keep_b])
        elif k.startswith("member_") and v.shape[0] == Mt: setattr(c, k, v[keep_t])
        elif k.startswith("beam_") and v.shape[0] == Mb: setattr(c, k, v[keep_b])
    if extra is not None and extra[0].shape[1] > 0:
        idx, A, E = extra; n_old = c.member_index.shape[1]
        for k, v in list(vars(c).items()):
            if torch.is_tensor(v) and k.startswith("member_") and k != "member_index" and v.shape[0] == n_old:
                add = A.to(v.dtype) if k == "member_A" else E.to(v.dtype) if k == "member_E" else v.new_zeros((idx.shape[1],) + v.shape[1:])
                setattr(c, k, torch.cat([v, add]))
        c.member_index = torch.cat([c.member_index, idx.to(c.member_index.dtype)], 1)
    return c


class GNNLoadLinP(LL.GNNLoadLin):
    def structure(self, b):
        mech = LK.mechanics(b); keep, Mt = mech["keep"], mech["Mt"]
        b2 = _subset(b, keep[:Mt], keep[Mt:]); b2.bc_mask_dof = (1.0 - mech["P"]).to(b.bc_mask_dof.dtype)
        S = super().structure(b2); S["_full"] = (keep, Mt, mech["M"])
        return S

    def loads(self, S, F):
        o = super().loads(S, F); keep, Mt, M = S["_full"]; C = F.shape[0]
        truss = o["truss"].new_zeros(C, Mt); beam = o["beam"].new_zeros(C, M - Mt, 6)
        truss[:, keep[:Mt]] = o["truss"]; beam[:, keep[Mt:]] = o["beam"]
        return {"truss": truss, "beam": beam}


class GNNLoadLinA(LL.GNNLoadLin):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        d = self.g0.shape[0]; d_t = self.lift.in_features
        self.edge_enc = L._mlp(L.D_EDGE + 1, d // 4, d // 4, 2)
        self.edge_trunk = nn.Sequential(L._mlp(2 * d + L.D_EDGE + 1, d_t, d_t, 2), nn.LayerNorm(d_t))
        self.augment = True

    @torch.no_grad()
    def _augment(self, b, mech):
        """Returns (b2, flag (M2,), keep_t (Mt,) bool of surviving original trusses)."""
        keep, P, Mt = mech["keep"], mech["P"], mech["Mt"]; dev = b.pos.device
        zero_t = ~keep[:Mt]; mi = b.member_index.long(); gt = b.batch[mi[0]]
        keep_t = torch.ones(Mt, dtype=torch.bool, device=dev); add_idx, add_A, add_E = [], [], []
        if bool(zero_t.any()):
            Lm = (b.pos[mi[1]] - b.pos[mi[0]]).norm(dim=-1)
            inplane_off = (P[:, 0] < 0.5) & (P[:, 1] < 0.5)
            for g in torch.unique(gt[zero_t]).tolist():
                zt = torch.nonzero(zero_t & (gt == g)).flatten(); r = float(torch.rand(()))
                if r < 0.25: continue
                if r < 0.50: keep_t[zt] = False; continue
                keep_t[zt] = torch.rand(len(zt), device=dev) >= float(torch.rand(()))
                if r < 0.75: continue
                nodes = torch.nonzero((b.batch == g) & inplane_off).flatten()
                if len(nodes) < 2: continue
                n_add = int(torch.randint(0, len(zt) + 1, ())); dmax = 1.5 * float(Lm[zt].max())
                for _ in range(n_add):
                    for _try in range(8):
                        i, j = nodes[torch.randint(0, len(nodes), (2,), device=dev)].tolist()
                        d = b.pos[j] - b.pos[i]
                        if i != j and abs(float(d[2])) < 1e-6 * dmax and 1e-3 * dmax < float(d.norm()) <= dmax:
                            src = int(zt[torch.randint(0, len(zt), ())]); add_idx.append((i, j)); add_A.append(b.member_A[src]); add_E.append(b.member_E[src]); break
        extra = None
        if add_idx:
            extra = (torch.tensor(add_idx, device=dev).T, torch.stack(add_A), torch.stack(add_E))
        b2 = _subset(b, keep_t, torch.ones(b.beam_index.shape[1], dtype=torch.bool, device=dev), extra)
        n_add = len(add_idx)
        flag = torch.cat([keep[:Mt][keep_t].float(), keep.new_zeros(n_add).float(), keep[Mt:].float()])
        return b2, flag, keep_t

    def structure(self, b):
        mech = LK.mechanics(b); Mt, M = mech["Mt"], mech["M"]
        if self.training and self.augment: b2, flag, keep_t = self._augment(b, mech)
        else: b2, flag, keep_t = b, mech["keep"].float(), torch.ones(Mt, dtype=torch.bool, device=b.pos.device)
        _, Lref, kref = L.graph_scales(b2); G = Lref.shape[0]
        x = L.node_inputs(b2, torch.ones_like(Lref), Lref)
        x = torch.cat([x[:, :3], torch.zeros_like(x[:, 3:6]), x[:, 6:]], -1)
        src, dst, e, M2 = L.GNNForceL._edges(self, b2, kref, Lref)
        e = torch.cat([e, torch.cat([flag, flag]).unsqueeze(-1)], -1)        # extra feature: couples an active DOF
        ee = self.edge_enc(e); h = self.node_enc(x); gv = self.g0.expand(G, -1)
        for i, layer in enumerate(self.layers):
            h = self.drop(layer(h, src, dst, ee))
            h, gv = self.vnodes[i](h, b2.batch, gv)
        t_n = self.node_trunk(h); t_e = self.edge_trunk(torch.cat([h[src], h[dst], e], -1))
        Mt2 = b2.member_index.shape[1]; tm = torch.cat([t_e[:M2], t_e[M2:]], -1)
        S = dict(G=G, Lref=Lref, src=src, dst=dst, M=M2, Mt=Mt2, batch=b2.batch, n=b2.pos.shape[0],
                 lift=self.lift(t_n).view(-1, self.c, 3),
                 ae=[m.coeff(t_e) for m in self.edge_mix], bs=[m.coeff(t_n) for m in self.self_mix],
                 cg=[m.coeff(t_n) for m in self.gather], ds=[m.coeff(t_n) for m in self.scatter],
                 Rt=self.truss_ro(tm[:Mt2]).view(-1, 1, 2 * self.c), Rb=self.beam_ro(tm[Mt2:]).view(-1, 6, 2 * self.c))
        S["gm"] = L.graph_of_members(b2); S["_map"] = (keep_t, Mt, int(keep_t.sum()))
        return S

    def loads(self, S, F):
        o = super().loads(S, F); keep_t, Mt, nk = S["_map"]; C = F.shape[0]
        truss = o["truss"].new_zeros(C, Mt); truss[:, keep_t] = o["truss"][:, :nk]
        return {"truss": truss, "beam": o["beam"]}
