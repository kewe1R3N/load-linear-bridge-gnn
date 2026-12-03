"""Stiffness-gated load-linear member-force surrogate (arm LOADLIN-K). New file, written AFTER the v2 freeze (2026-11-24);
models_loadlin_L.py and models_L.py are imported and not modified. Exploratory: not part of the frozen comparison.

Motivation (eaai_v2/external/fhwa_ex2/DIAG_20261124.md): the frozen L and N change their predictions several-fold when
members that carry no force are added to or removed from the graph. Here the graph edges are not trusted; what may exchange
information is decided by the exact element stiffness.

q_hat(G, f) = H_theta(G) f  exactly, as GNNLoadLin. Differences:
  1. Exact mechanics, no parameters (float64, no gradient): element stiffness blocks K_ij (6 x 6, global axes), nodal blocks
     D_i = sum_e K_ii^e. ACTIVE DOFs = closure, under the sparsity of K, of the free vertical translations (the load DOFs of
     this task: vertical nodal loads). Inactive or restrained DOFs are masked everywhere.
  2. Normalised coupling A_ij = D_i^{-1/2} K_ij D_j^{-1/2} restricted to the active DOFs. A member whose A_ij is identically zero
     (it couples no active DOF, e.g. a horizontal brace in a planar grillage) is REMOVED from the structure stream, from the
     per-graph reference scales, from the load stream, and its force is predicted as exactly 0.
  3. Load stream on a DOF-typed state h_i in R^{6 x c}: the load enters its own translational DOF rows; one round is
        m_i^a = SUM_{j in N(i)} sum_b A_ij[a, b] * (sum_r a^k_r(t_ji) U^k_r h_j^b)        (sum, not mean: no degree normaliser)
        s_i^a = sum_r b^k_r(t_i) V^k_r h_i^a
        g^a   = mean_{i in G} sum_r c^k_r(t_i) P^k_r h_i^a ;  h_i^a <- mask_i^a (h_i^a + m_i^a + s_i^a + sum_r d^k_r(t_i) Q^k_r g^a)
     so information moves between DOF a of node i and DOF b of node j only if the structure couples them, with the exact
     relative strength as a fixed factor; the learned, structure-generated matrices act on the channel index only.
  4. Node inputs: the 6 restraint flags are replaced by (1 - active-and-free mask).
By construction (checked in test_loadlin_K_L.py): exact linearity in the load; the prediction is unchanged when members with
zero active coupling are added or removed, and when restraints of inactive DOFs change.
Not claimed: accuracy. This is neither a displacement solver nor a residual iteration (see pilot_L/PILOT_SYNTH_NOTES.md for why).
"""
from __future__ import annotations
import torch
import torch.nn as nn
import models_L as L
import models_loadlin_L as LL

TOL = 1e-9


@torch.no_grad()
def mechanics(b):
    """Exact stiffness data. Returns dict: A (2M, 6, 6) float32 normalised coupling of the directed edges (first M: stored
    orientation src = i -> dst = j; then reversed), keep (M,) bool member mask, P (n, 6) float32 active-and-free mask."""
    dt = torch.float64; pos = b.pos.to(dt); n = pos.shape[0]; dev = pos.device
    mi, bi = b.member_index.long(), b.beam_index.long(); Mt, Mb = mi.shape[1], bi.shape[1]; M = Mt + Mb
    K = torch.zeros(M, 12, 12, dtype=dt, device=dev)
    if Mt:
        d = pos[mi[1]] - pos[mi[0]]; Lm = d.norm(dim=-1); ex = d / Lm.unsqueeze(-1)
        ee = (b.member_E.to(dt) * b.member_A.to(dt) / Lm).view(-1, 1, 1) * ex.unsqueeze(2) * ex.unsqueeze(1)
        K[:Mt, 0:3, 0:3] = ee; K[:Mt, 6:9, 6:9] = ee; K[:Mt, 0:3, 6:9] = -ee; K[:Mt, 6:9, 0:3] = -ee
    if Mb:
        vec = getattr(b, "beam_vecxz", None)
        vec = L.default_vecxz(pos[bi[1]] - pos[bi[0]]) if vec is None else vec.to(dt)
        R, Lb = L.local_frames(pos, bi, vec); cast = lambda k: getattr(b, k).to(dt)
        kl = torch.zeros(Mb, 12, 12, dtype=dt, device=dev)
        for k in range(12):
            dl = torch.zeros(Mb, 12, dtype=dt, device=dev); dl[:, k] = 1.0
            kl[:, :, k] = L.beam_local_forces(dl, Lb, cast("beam_E"), cast("beam_G"), cast("beam_A"), cast("beam_Iy"), cast("beam_Iz"), cast("beam_J"))
        T = torch.zeros(Mb, 12, 12, dtype=dt, device=dev)
        for q in range(4): T[:, 3 * q:3 * q + 3, 3 * q:3 * q + 3] = R
        K[Mt:] = T.transpose(1, 2) @ kl @ T
    mem = torch.cat([mi, bi], 1); i_, j_ = mem[0], mem[1]
    scale = K.abs().amax(dim=(1, 2), keepdim=True).clamp(min=1e-300)
    nz = (K.abs() > TOL * scale).to(dt)                                   # sparsity pattern of every element matrix
    free = 1.0 - b.bc_mask_dof.to(dt)
    # closure of the free vertical translations under the coupling pattern (restrained DOFs do not transmit)
    act = torch.zeros(n, 6, dtype=dt, device=dev); act[:, 2] = free[:, 2]
    for _ in range(4 * 64):
        new = act.clone()
        ai, aj = act[i_], act[j_]
        new.index_add_(0, i_, torch.einsum("mab,mb->ma", nz[:, 0:6, 0:6], ai) + torch.einsum("mab,mb->ma", nz[:, 0:6, 6:12], aj))
        new.index_add_(0, j_, torch.einsum("mab,mb->ma", nz[:, 6:12, 0:6], ai) + torch.einsum("mab,mb->ma", nz[:, 6:12, 6:12], aj))
        new = (new > 0).to(dt) * free
        if bool((new == act).all()): break
        act = new
    P = act                                                               # active and free
    D = torch.zeros(n, 6, 6, dtype=dt, device=dev)
    D.index_add_(0, i_, K[:, 0:6, 0:6]); D.index_add_(0, j_, K[:, 6:12, 6:12])
    eye = torch.eye(6, dtype=dt, device=dev)
    D = D * P.unsqueeze(-1) * P.unsqueeze(-2) + eye * (1 - P).unsqueeze(-1)
    w, V = torch.linalg.eigh(D); wmax = w.amax(dim=-1, keepdim=True)
    isq = torch.where(w > 1e-12 * wmax, w.clamp(min=1e-300).rsqrt(), torch.zeros_like(w))
    Dis = (V * isq.unsqueeze(-2)) @ V.transpose(1, 2) * P.unsqueeze(-1) * P.unsqueeze(-2)
    Aji = Dis[j_] @ K[:, 6:12, 0:6] @ Dis[i_]                             # message i -> j (src = i, dst = j)
    Aij = Dis[i_] @ K[:, 0:6, 6:12] @ Dis[j_]                             # message j -> i
    keep = (Aji.abs().amax(dim=(1, 2)) > 1e-7) | (Aij.abs().amax(dim=(1, 2)) > 1e-7)
    return dict(A=torch.cat([Aji, Aij], 0).float(), keep=keep, P=P.float(), M=M, Mt=Mt)


class GNNLoadLinK(LL.GNNLoadLin):
    def __init__(self, d=256, n_layers=5, c=12, K=8, R=8, d_t=128, dropout=0.05, agg="mean", nonlin=False, nl_norm="none", c_dof=12):
        assert not nonlin, "GNNLoadLinK has no nonlinear twin"
        super().__init__(d=d, n_layers=n_layers, c=c_dof, K=K, R=R, d_t=d_t, dropout=dropout, agg=agg)
        c = c_dof; self.c = c
        self.lift = nn.Linear(d_t, c)                                    # alpha(t_i) in R^c, applied to each loaded DOF row
        self.truss_ro = L._mlp(2 * d_t, d_t, 1 * 12 * c, 2)
        self.beam_ro = L._mlp(2 * d_t, d_t, 6 * 12 * c, 2)
        for head in (self.truss_ro, self.beam_ro):
            nn.init.normal_(head[-1].weight, std=0.3 / (d_t * 12 * c) ** 0.5); nn.init.zeros_(head[-1].bias)

    # ------------------------------------------------------------------ structure stream on the coupled sub-structure
    def structure(self, b):
        mech = mechanics(b); keep, P, M, Mt = mech["keep"], mech["P"], mech["M"], mech["Mt"]
        G = int(b.batch.max()) + 1; gm = L.graph_of_members(b)
        Lm = L.member_lengths(b).float()
        EA = torch.cat([b.member_E * b.member_A, b.beam_E * b.beam_A]).float()
        Lref = L._per_graph_median(Lm[keep], gm[keep], G); kref = L._per_graph_median((EA / Lm)[keep], gm[keep], G)
        x = L.node_inputs(b, torch.ones_like(Lref), Lref)
        x = torch.cat([x[:, :3], torch.zeros_like(x[:, 3:6]), 1.0 - P], -1)       # no load; restraint flags -> inactive-or-fixed flags
        src, dst, e, _ = L.GNNForceL._edges(self, b, kref, Lref)
        k2 = torch.cat([keep, keep]); src, dst, e, A = src[k2], dst[k2], e[k2], mech["A"][k2]
        Mk = int(keep.sum()); Mtk = int(keep[:Mt].sum())
        ee = self.edge_enc(e); h = self.node_enc(x); gv = self.g0.expand(G, -1)
        for i, layer in enumerate(self.layers):
            h = self.drop(layer(h, src, dst, ee))
            h, gv = self.vnodes[i](h, b.batch, gv)
        t_n = self.node_trunk(h); t_e = self.edge_trunk(torch.cat([h[src], h[dst], e], -1))
        tm = torch.cat([t_e[:Mk], t_e[Mk:]], -1)
        c = self.c
        return dict(G=G, Lref=Lref, src=src, dst=dst, M=M, Mt=Mt, Mk=Mk, Mtk=Mtk, keep=keep, batch=b.batch, n=b.pos.shape[0], A=A, P=P,
                    lift=self.lift(t_n), ae=[m.coeff(t_e) for m in self.edge_mix], bs=[m.coeff(t_n) for m in self.self_mix],
                    cg=[m.coeff(t_n) for m in self.gather], ds=[m.coeff(t_n) for m in self.scatter],
                    Rt=self.truss_ro(tm[:Mtk]).view(-1, 1, 12 * c), Rb=self.beam_ro(tm[Mtk:]).view(-1, 6, 12 * c), gm=gm)

    # ------------------------------------------------------------------ load stream (linear in F)
    def loads(self, S, F):
        F = F.to(S["lift"].dtype)
        C = F.shape[0]; batch, G, n, c = S["batch"], S["G"], S["n"], self.c; P = S["P"].unsqueeze(0).unsqueeze(-1)   # (1, n, 6, 1)
        fmag = F.norm(dim=-1)
        sF = fmag.new_zeros(C, G).scatter_reduce(1, batch.expand(C, -1), fmag, reduce="amax", include_self=True).clamp(min=1e-9)
        f = F / sF[:, batch].unsqueeze(-1)                                   # (C, n, 3)
        h = F.new_zeros(C, n, 6, c); h[:, :, :3] = f.unsqueeze(-1) * S["lift"].view(1, n, 1, c); h = h * P
        src, dst, A = S["src"], S["dst"], S["A"]
        ap = lambda mod, x: torch.einsum("rxy,Cnay->Cnarx", mod.W, x)       # (C, n, 6, R, c)
        for k in range(self.K):
            Wh = ap(self.edge_mix[k], h)
            mix = torch.einsum("er,Cebrx->Cebx", S["ae"][k], Wh[:, src])    # (C, E, 6, c)
            msg = torch.einsum("eab,Cebx->Ceax", A, mix)
            m = torch.zeros_like(h).index_add_(1, dst, msg)                 # SUM aggregation
            s = torch.einsum("nr,Cnarx->Cnax", S["bs"][k], ap(self.self_mix[k], h))
            gin = torch.einsum("nr,Cnarx->Cnax", S["cg"][k], ap(self.gather[k], h))
            gG = LL._scatter_mean(gin, batch, G, 1)                         # (C, G, 6, c)
            gout = torch.einsum("nr,Cnarx->Cnax", S["ds"][k], ap(self.scatter[k], gG)[:, batch])
            h = (h + m + s + gout) * P
        Mk, Mtk, keep, Mt = S["Mk"], S["Mtk"], S["keep"], S["Mt"]
        hf = h.reshape(C, n, 6 * c)
        hm = torch.cat([hf[:, src[:Mk]], hf[:, dst[:Mk]]], -1)              # (C, Mk, 12c)
        qt = torch.einsum("moc,Cmc->Cmo", S["Rt"], hm[:, :Mtk]).squeeze(-1)
        qb = torch.einsum("moc,Cmc->Cmo", S["Rb"], hm[:, Mtk:])
        gm = S["gm"]; Lr = S["Lref"]; Mb = S["M"] - Mt
        truss = F.new_zeros(C, Mt); beam = F.new_zeros(C, Mb, 6)
        kt, kb = keep[:Mt], keep[Mt:]
        truss[:, kt] = qt * sF[:, gm[:Mt][kt]]
        s = sF[:, gm[Mt:][kb]].unsqueeze(-1)
        beam[:, kb] = qb * torch.cat([s, s * Lr[gm[Mt:][kb]].view(1, -1, 1).expand(C, -1, 5)], -1)
        return {"truss": truss, "beam": beam}
