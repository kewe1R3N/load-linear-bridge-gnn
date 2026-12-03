"""split15: mirror-split propagation of the load-linear model GNNLoadLin (models_loadlin_L.py, NOT edited).
DEVELOPMENT, EXPLORATORY. New file.

Mirror map R (geometry only, computed inside structure() from b.pos per graph -> node-permutation equivariant):
  per graph: span = x-range, tol = 1e-4 span (loadcases_L.Deck tolerance), deck = nodes with |z - z_min| < tol,
  ymid = midpoint of the deck y-range; node i -> point (x_i, 2 ymid - y_i, z_i); R(i) = j if j is the nearest node of
  the same graph to that point, at distance < tol, AND i is the nearest node to the mirror point of j (mutual);
  otherwise R(i) = i (no partner; centre-line nodes map to themselves since their mirror point is themselves).
  R is therefore an involution (a permutation with R(R(i)) = i) on every graph.
  Action on a nodal load vector f_i = (Fx, Fy, Fz)_i (the three components the model reads, load_vec[:, :3]):
      (R f)_i = Mdiag f_{R(i)},  Mdiag = diag(+1, -1, +1)
  (the mirror y -> 2 ymid - y reverses the lateral component Fy, keeps the longitudinal Fx and the vertical Fz).
  P_s = (I + R)/2, P_a = (I - R)/2 (complementary projectors since R^2 = I).

GNNLoadLinSplit(mode=...):  c load channels split into two groups of c/2 (g = 0 "s", g = 1 "a").
  lift      : the same Linear(d_t, 3c) head as L; channels [0, c/2) take P_s f, channels [c/2, c) take P_a f
              (mode "split") or both take f (mode "2branch", control).
              h_g^0 = A_g(t_i) (u_g)_i / s_F,  u_0 = P_s f, u_1 = P_a f   (split)   |   u_0 = u_1 = f   (2branch)
  round k   : for each group g separately (no mixing between groups in ANY term):
              h_g <- h_g + m_g + s_g + gout_g
              m_g = mean_{j->i} sum_r a^{k,g}_r(t_ji) U^{k,g}_r h_g,j        (edge_mix[k][g]: own head + own U, c/2 x c/2)
              s_g = sum_r b^{k,g}_r(t_i) V^{k,g}_r h_g,i                     (self_mix[k][g])
              gG_g = mean_i sum_r c^{k,g}_r(t_i) P^{k,g}_r h_g,i  in R^{c/2} (gather[k][g]; global rank c/2 per group)
              gout_g = sum_r d^{k,g}_r(t_i) Q^{k,g}_r gG_g                  (scatter[k][g])
              i.e. every operator is block-diagonal over the two channel groups.
  read-out  : the same L read-out q_e = Rd(t_ij, t_ji) [h_i^K ; h_j^K] on all c channels (both groups);
              as it is linear, q_e = Rd_s [h_s,i ; h_s,j] + Rd_a [h_a,i ; h_a,j] = H_s(G) P_s f + H_a(G) P_a f (split).
              Both group outputs cover every member output (no symmetry is assumed for the outputs).
  s_F = largest nodal load norm of f per graph (as L; invariant under R), output times s_F -> exactly linear in f.
Construction: the FULL GNNLoadLin is built first (so encoder, trunks, lift and read-out get exactly L's initial values
for the same torch seed), then its four basis ModuleLists are replaced by the per-group ones (new RNG draws).
"split" and "2branch" therefore have identical parameter sets AND identical initial values for the same seed.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import models_L as L
import models_loadlin_L as LL

_Orig = LL.GNNLoadLin           # captured at import (split15_train_L may later rebind LL.GNNLoadLin to a factory)
MODES = ("split", "2branch")
MSIGN = (1.0, -1.0, 1.0)        # mirror y -> 2 ymid - y acting on (Fx, Fy, Fz)
TOL_REL = 1e-4


@torch.no_grad()
def mirror_perm(pos, batch, G=None, tol_rel=TOL_REL, return_stats=False):
    """Geometric mirror involution R (n,) long, per graph (see module doc). pos (n, 3), batch (n,) sorted graph ids."""
    p = pos.detach().double(); n = p.shape[0]; dev = p.device
    if G is None: G = int(batch.max()) + 1 if n else 0
    cnt = torch.zeros(G, dtype=torch.long, device=dev).index_add_(0, batch, torch.ones_like(batch))
    ptr = torch.cat([cnt.new_zeros(1), cnt.cumsum(0)[:-1]])
    loc = torch.arange(n, device=dev) - ptr[batch]
    assert bool((loc >= 0).all()) and bool((loc < cnt[batch]).all()), "batch vector must be sorted / contiguous"
    big = torch.finfo(torch.float64).max
    xmin = torch.full((G,), big, dtype=p.dtype, device=dev).scatter_reduce(0, batch, p[:, 0], "amin")
    xmax = torch.full((G,), -big, dtype=p.dtype, device=dev).scatter_reduce(0, batch, p[:, 0], "amax")
    zmin = torch.full((G,), big, dtype=p.dtype, device=dev).scatter_reduce(0, batch, p[:, 2], "amin")
    tol = tol_rel * (xmax - xmin)
    deck = (p[:, 2] - zmin[batch]).abs() < tol[batch]
    yd = torch.where(deck, p[:, 1], torch.full_like(p[:, 1], big))
    ymin = torch.full((G,), big, dtype=p.dtype, device=dev).scatter_reduce(0, batch, yd, "amin")
    yd = torch.where(deck, p[:, 1], torch.full_like(p[:, 1], -big))
    ymax = torch.full((G,), -big, dtype=p.dtype, device=dev).scatter_reduce(0, batch, yd, "amax")
    ymid = 0.5 * (ymin + ymax)
    q = p.clone(); q[:, 1] = 2 * ymid[batch] - p[:, 1]
    nmax = int(cnt.max()) if G else 0
    P = torch.full((G, nmax, 3), float("nan"), dtype=p.dtype, device=dev); P[batch, loc] = p
    Q = torch.full((G, nmax, 3), float("nan"), dtype=p.dtype, device=dev); Q[batch, loc] = q
    D = torch.cdist(Q.nan_to_num(1e9), P.nan_to_num(-1e9), compute_mode="donot_use_mm_for_euclid_dist")  # padding: far away
    dmin, j = D.min(-1)                                         # (G, nmax) nearest node (local index) to the mirror point
    jn = j[batch, loc]; dn = dmin[batch, loc]
    cand = jn + ptr[batch]                                      # global index
    ok = dn < tol[batch]
    mutual = cand[cand] == torch.arange(n, device=dev)
    ok = ok & mutual & ok[cand]
    R = torch.where(ok, cand, torch.arange(n, device=dev))
    assert bool((R[R] == torch.arange(n, device=dev)).all())
    if not return_stats:
        return R
    self_map = R == torch.arange(n, device=dev)
    on_centre = (p[:, 1] - ymid[batch]).abs() < tol[batch]
    return R, dict(n_nodes=n, partnered=int((~self_map).sum()), self_centre=int((self_map & on_centre).sum()),
                   self_unpartnered=int((self_map & ~on_centre).sum()),
                   unpartnered_per_graph=torch.zeros(G, dtype=torch.long, device=dev).index_add_(0, batch, (self_map & ~on_centre).long()).tolist(),
                   deck=deck, on_centre=on_centre)


def apply_R(F, R):
    """(R f) for F (C, n, 3): (R f)_i = diag(1, -1, 1) f_{R(i)}."""
    return F[:, R] * F.new_tensor(MSIGN)


class GNNLoadLinSplit(_Orig):
    def __init__(self, *args, mode="split", **kw):
        super().__init__(*args, **kw)
        assert mode in MODES, mode
        assert not self.nonlin, "split15 is defined for the linear model only"
        assert self.c % 2 == 0
        self.mode = mode; self.cg = cg = self.c // 2
        d_t = self.lift.in_features; g = 0.3
        del self.edge_mix, self.self_mix, self.gather, self.scatter
        mk = lambda: nn.ModuleList([nn.ModuleList([LL._Basis(d_t, cg, self.R, g) for _ in range(2)]) for _ in range(self.K)])
        self.edge_mix = mk(); self.self_mix = mk(); self.gather = mk(); self.scatter = mk()

    # ------------------------------------------------------------------ structure stream (unchanged except heads per group)
    def structure(self, b):
        _, Lref, kref = L.graph_scales(b)
        G = Lref.shape[0]
        x = L.node_inputs(b, torch.ones_like(Lref), Lref)
        x = torch.cat([x[:, :3], torch.zeros_like(x[:, 3:6]), x[:, 6:]], -1)   # load channels removed (load-blind encoder)
        src, dst, e, M = L.GNNForceL._edges(self, b, kref, Lref)
        ee = self.edge_enc(e); h = self.node_enc(x); gv = self.g0.expand(G, -1)
        for i, layer in enumerate(self.layers):
            h = self.drop(layer(h, src, dst, ee))
            h, gv = self.vnodes[i](h, b.batch, gv)
        t_n = self.node_trunk(h)
        t_e = self.edge_trunk(torch.cat([h[src], h[dst], e], -1))
        Mt = b.member_index.shape[1]
        tm = torch.cat([t_e[:M], t_e[M:]], -1)
        co = lambda mods, t: [[mods[k][gg].coeff(t) for gg in range(2)] for k in range(self.K)]
        S = dict(G=G, Lref=Lref, src=src, dst=dst, M=M, Mt=Mt, batch=b.batch, n=b.pos.shape[0],
                 lift=self.lift(t_n).view(-1, self.c, 3),
                 ae=co(self.edge_mix, t_e), bs=co(self.self_mix, t_n), cg=co(self.gather, t_n), ds=co(self.scatter, t_n),
                 Rt=self.truss_ro(tm[:Mt]).view(-1, 1, 2 * self.c), Rb=self.beam_ro(tm[Mt:]).view(-1, 6, 2 * self.c))
        S["gm"] = L.graph_of_members(b)
        S["Rmir"] = mirror_perm(b.pos, b.batch, G)
        return S

    # ------------------------------------------------------------------ load stream
    def group_inputs(self, S, Fn):
        if self.mode == "split":
            RF = apply_R(Fn, S["Rmir"])
            return 0.5 * (Fn + RF), 0.5 * (Fn - RF)
        return Fn, Fn

    def loads(self, S, F, groups=(0, 1), return_states=False):
        """F (C, n, 3) physical nodal loads -> truss (C, Mt), beam (C, Mb, 6). groups: which channel groups feed the
        read-out (diagnostics only; default both = the model). return_states: also the per-group states per round."""
        C = F.shape[0]; batch, G = S["batch"], S["G"]; cg = self.cg
        fmag = F.norm(dim=-1)
        sF = fmag.new_zeros(C, G).scatter_reduce(1, batch.expand(C, -1), fmag, reduce="amax", include_self=True).clamp(min=1e-9)
        Fn = F / sF[:, batch].unsqueeze(-1)
        U = self.group_inputs(S, Fn)
        hs = [torch.einsum("nab,Cnb->Cna", S["lift"][:, gg * cg:(gg + 1) * cg], U[gg]) for gg in range(2)]
        src, dst, n = S["src"], S["dst"], S["n"]
        states = [[h.detach().clone() for h in hs]] if return_states else None
        for k in range(self.K):
            for gg in range(2):
                h = hs[gg]
                Wh = self.edge_mix[k][gg].apply_nodes(h)
                msg = torch.einsum("er,Cerc->Cec", S["ae"][k][gg], Wh[:, src])
                m = LL._scatter_mean(msg, dst, n, 1)
                s = torch.einsum("nr,Cnrc->Cnc", S["bs"][k][gg], self.self_mix[k][gg].apply_nodes(h))
                gin = torch.einsum("nr,Cnrc->Cnc", S["cg"][k][gg], self.gather[k][gg].apply_nodes(h))
                gG = LL._scatter_mean(gin, batch, G, 1)
                gout = torch.einsum("nr,Cnrc->Cnc", S["ds"][k][gg], self.scatter[k][gg].apply_nodes(gG)[:, batch])
                hs[gg] = h + m + s + gout
            if return_states: states.append([h.detach().clone() for h in hs])
        hs = [hs[gg] if gg in groups else torch.zeros_like(hs[gg]) for gg in range(2)]
        h = torch.cat(hs, -1)
        M, Mt = S["M"], S["Mt"]
        hm = torch.cat([h[:, src[:M]], h[:, dst[:M]]], -1)
        qt = torch.einsum("moc,Cmc->Cmo", S["Rt"], hm[:, :Mt]).squeeze(-1)
        qb = torch.einsum("moc,Cmc->Cmo", S["Rb"], hm[:, Mt:])
        gm = S["gm"]; Lr = S["Lref"]
        truss = qt * sF[:, gm[:Mt]]
        s_ = sF[:, gm[Mt:]].unsqueeze(-1)
        scale = torch.cat([s_, s_ * Lr[gm[Mt:]].view(1, -1, 1).expand(C, -1, 5)], -1)
        out = {"truss": truss, "beam": qb * scale}
        if return_states: out["states"] = states
        return out


def build(mode, d=256, **kw):
    return GNNLoadLinSplit(d=d, mode=mode, **kw)
