"""Load-linear member-force surrogate (arm LOADLIN). New file; models_L.py is not modified.

q_hat(G, f) = H_theta(G) f   exactly (up to float round-off), nonlinear in the structure G.

Structure stream (identical to GNNForceL(global_mode="vnode")'s encoder, same parameter names, so the structure part of a
trained F0 checkpoint can be loaded with strict=False): node inputs of models_L.node_inputs with the three load channels
set to 0 -> node_enc, edge_enc, n_layers x (MPLayer + VirtualNode) -> node embeddings z_i (d). No load enters here.

Load stream (all maps linear in the load, no bias, no h-dependent normalisation; every coefficient is a function of z only):
  t_i  = LN(MLP_n(z_i))                          node trunk   (d_t)
  t_ij = LN(MLP_e([z_i, z_j, e_ij]))             edge trunk   (d_t), directed edges, e_ij = existing edge features
  h_i^0 = A(t_i) (f_i / s_F)                     A(t_i) in R^{c x 3}          (s_F = largest nodal load of the graph/case)
  round k = 1..K:
    m_i   = mean_{j in N(i)} sum_r a^k_r(t_ji) U^k_r h_j          (edge mixing, R basis matrices U^k_r in R^{c x c})
    s_i   = sum_r b^k_r(t_i) V^k_r h_i                            (self)
    g_G   = mean_{i in G} sum_r c^k_r(t_i) P^k_r h_i               (linear virtual node: structure-gated gather)
    h_i  <- h_i + m_i + s_i + sum_r d^k_r(t_i) Q^k_r g_G(i)        (linear residual; scatter back)
  readout per member e = (i, j) (stored orientation): q_e = R(t_ij, t_ji) [h_i^K ; h_j^K],  R in R^{n_out x 2c}
  physical outputs: truss N = q * s_F;  beam (N, T, My_i, My_j, Mz_i, Mz_j) = q * [s_F, s_F L_ref x 5]  (as GNNForceL._direct)
Since h is homogeneous of degree 1 in f/s_F and the output is multiplied by s_F, q = H(G) f for any s_F > 0 (s_F only
keeps the internal activations O(1)); additivity holds because every operation applied to h is a fixed linear map given G.

Invariances (same as GNNForceL): translation (centred positions), uniform E scaling (relative stiffness features),
uniform geometric scaling of positions (positions / L_ref; moments carry L_ref), load scaling (now exactly linear, incl.
sign and superposition). NOT invariant to rotations (global-frame positions, edge directions and load components).

Ablation "nonlinear twin" (nonlin=True, arm LOADNL; default nonlin=False leaves everything above unchanged): same
structure stream, trunks, hypernetworks, c, K, R, virtual node and readout; in the load stream
  h_i^0 = gelu(A(t_i) (f_i / s_F) + beta_0)
  h_i  <- gelu(h_i + m_i + s_i + sum_r d^k_r(t_i) Q^k_r g_G(i) + beta_k)      (k = 1..K)
  q_e   = R(t_ij, t_ji) [h_i^K ; h_j^K] + rho                                (rho: 1 truss / 6 beam output biases)
with learned bias vectors beta_0..beta_K in R^c and rho (zero-initialised; c (K+1) + 7 extra parameters). Optional state
normalisation nl_norm="rms": h <- h / sqrt(mean_c h^2 + eps) after each gelu (no parameters). Input f/s_F and output
times s_F are kept, so the twin is positively homogeneous of degree 1 (q(a f) = a q(f), a > 0) but not additive.

Interface: forward_all(b, refine_steps=None) -> {"truss": (Mt,), "beam": (Mb, 6)}; forward_force(b) idem.
Fast paths: forward_multi(b, F) with F (C, n_nodes, 3) [physical units] -> {"truss": (C, Mt), "beam": (C, Mb, 6)}, the
structure stream runs once; influence(b) -> {"truss": (Mt, n, 3), "beam": (Mb, 6, n, 3)} (H explicitly, unit loads).
"""
from __future__ import annotations
import torch
import torch.nn as nn
import models_L as L


def _scatter_mean(x, idx, n, dim):
    """Mean of x along `dim` grouped by idx (len = x.shape[dim]) into n groups."""
    shape = list(x.shape); shape[dim] = n
    out = x.new_zeros(shape).index_add_(dim, idx, x)
    cnt = x.new_zeros(n).index_add_(0, idx, torch.ones_like(idx, dtype=x.dtype)).clamp(min=1)
    view = [1] * x.dim(); view[dim] = n
    return out / cnt.view(view)


class _Basis(nn.Module):
    """Structure-dependent linear map h -> sum_r alpha_r(t) W_r h, W_r in R^{c x c}; alpha from a bias-free-in-h head."""
    def __init__(self, d_t, c, R, gain):
        super().__init__()
        self.alpha = nn.Linear(d_t, R)
        self.W = nn.Parameter(torch.randn(R, c, c) * gain / (c * R) ** 0.5)

    def coeff(self, t):
        return self.alpha(t)                                          # (N, R)

    def apply_nodes(self, h):
        """h (C, n, c) -> (C, n, R, c) = W_r h for every basis matrix (computed once per node, gathered later)."""
        return torch.einsum("rab,Cnb->Cnra", self.W, h)


class GNNLoadLin(nn.Module):
    def __init__(self, d=256, n_layers=5, c=32, K=8, R=8, d_t=128, dropout=0.05, agg="mean", nonlin=False, nl_norm="none"):
        super().__init__()
        self.global_mode = "vnode"; self.invariant = True; self.decode = "direct"; self.refine_steps = 0
        self.c, self.K, self.R = c, K, R
        # ---- structure stream (names as in GNNForceL)
        self.node_enc = L._mlp(L.D_NODE, d, d, 2)
        self.edge_enc = L._mlp(L.D_EDGE, d // 4, d // 4, 2)
        self.layers = nn.ModuleList([L.MPLayer(d, d // 4, agg) for _ in range(n_layers)])
        self.vnodes = nn.ModuleList([L.VirtualNode(d) for _ in range(n_layers)])
        self.g0 = nn.Parameter(torch.zeros(d))
        self.drop = nn.Dropout(dropout)
        # ---- trunks (structure only)
        self.node_trunk = nn.Sequential(L._mlp(d, d_t, d_t, 2), nn.LayerNorm(d_t))
        self.edge_trunk = nn.Sequential(L._mlp(2 * d + L.D_EDGE, d_t, d_t, 2), nn.LayerNorm(d_t))
        # ---- load stream
        self.lift = nn.Linear(d_t, 3 * c)                              # A(t_i) in R^{c x 3}
        g = 0.3
        self.edge_mix = nn.ModuleList([_Basis(d_t, c, R, g) for _ in range(K)])
        self.self_mix = nn.ModuleList([_Basis(d_t, c, R, g) for _ in range(K)])
        self.gather = nn.ModuleList([_Basis(d_t, c, R, g) for _ in range(K)])
        self.scatter = nn.ModuleList([_Basis(d_t, c, R, g) for _ in range(K)])
        # ---- readout hypernetworks: member (t_ij, t_ji) -> R in R^{n_out x 2c}
        self.truss_ro = L._mlp(2 * d_t, d_t, 1 * 2 * c, 2)
        self.beam_ro = L._mlp(2 * d_t, d_t, 6 * 2 * c, 2)
        for head in (self.truss_ro, self.beam_ro):
            nn.init.normal_(head[-1].weight, std=0.3 / (d_t * 2 * c) ** 0.5); nn.init.zeros_(head[-1].bias)
        # ---- ablation: nonlinear twin (parameters created only when enabled -> default state_dict / RNG stream unchanged)
        self.nonlin, self.nl_norm = bool(nonlin), nl_norm
        assert nl_norm in ("none", "rms")
        if self.nonlin:
            self.nl_bias = nn.Parameter(torch.zeros(K + 1, c))          # beta_0 (after lift), beta_1..beta_K (rounds)
            self.nl_ro_bias_t = nn.Parameter(torch.zeros(1))
            self.nl_ro_bias_b = nn.Parameter(torch.zeros(6))

    def _act(self, h, k):
        """Twin only: pointwise gelu(h + beta_k) [+ optional parameter-free RMS state normalisation over channels]."""
        h = torch.nn.functional.gelu(h + self.nl_bias[k])
        if self.nl_norm == "rms":
            h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6)
        return h

    # ------------------------------------------------------------------ structure stream (run once per structure)
    def structure(self, b):
        _, Lref, kref = L.graph_scales(b)                              # s_F is not used by the structure stream
        G = Lref.shape[0]
        x = L.node_inputs(b, torch.ones_like(Lref), Lref)
        x = torch.cat([x[:, :3], torch.zeros_like(x[:, 3:6]), x[:, 6:]], -1)   # load channels removed
        src, dst, e, M = L.GNNForceL._edges(self, b, kref, Lref)       # uses only self.use_stiffness
        ee = self.edge_enc(e); h = self.node_enc(x); gv = self.g0.expand(G, -1)
        for i, layer in enumerate(self.layers):
            h = self.drop(layer(h, src, dst, ee))
            h, gv = self.vnodes[i](h, b.batch, gv)
        t_n = self.node_trunk(h)
        t_e = self.edge_trunk(torch.cat([h[src], h[dst], e], -1))
        Mt = b.member_index.shape[1]
        tm = torch.cat([t_e[:M], t_e[M:]], -1)                         # member (stored orientation i->j, then j->i)
        S = dict(G=G, Lref=Lref, src=src, dst=dst, M=M, Mt=Mt, batch=b.batch, n=b.pos.shape[0],
                 lift=self.lift(t_n).view(-1, self.c, 3),
                 ae=[m.coeff(t_e) for m in self.edge_mix], bs=[m.coeff(t_n) for m in self.self_mix],
                 cg=[m.coeff(t_n) for m in self.gather], ds=[m.coeff(t_n) for m in self.scatter],
                 Rt=self.truss_ro(tm[:Mt]).view(-1, 1, 2 * self.c), Rb=self.beam_ro(tm[Mt:]).view(-1, 6, 2 * self.c))
        S["gm"] = L.graph_of_members(b)
        return S

    use_stiffness = True

    # ------------------------------------------------------------------ load stream (linear in F), batched over cases
    def loads(self, S, F):
        """F (C, n, 3) physical nodal loads. Returns truss (C, Mt), beam (C, Mb, 6) in physical units."""
        C = F.shape[0]; batch, G = S["batch"], S["G"]
        fmag = F.norm(dim=-1)                                          # (C, n)
        sF = fmag.new_zeros(C, G).scatter_reduce(1, batch.expand(C, -1), fmag, reduce="amax", include_self=True).clamp(min=1e-9)
        h = torch.einsum("nab,Cnb->Cna", S["lift"], F / sF[:, batch].unsqueeze(-1))
        if self.nonlin: h = self._act(h, 0)
        src, dst, n = S["src"], S["dst"], S["n"]
        for k in range(self.K):
            Wh = self.edge_mix[k].apply_nodes(h)                       # (C, n, R, c)
            msg = torch.einsum("er,Cerc->Cec", S["ae"][k], Wh[:, src])
            m = _scatter_mean(msg, dst, n, 1)
            s = torch.einsum("nr,Cnrc->Cnc", S["bs"][k], self.self_mix[k].apply_nodes(h))
            gin = torch.einsum("nr,Cnrc->Cnc", S["cg"][k], self.gather[k].apply_nodes(h))
            gG = _scatter_mean(gin, batch, G, 1)                       # (C, G, c)
            gout = torch.einsum("nr,Cnrc->Cnc", S["ds"][k], self.scatter[k].apply_nodes(gG)[:, batch])
            h = h + m + s + gout
            if self.nonlin: h = self._act(h, k + 1)
        M, Mt = S["M"], S["Mt"]
        hm = torch.cat([h[:, src[:M]], h[:, dst[:M]]], -1)             # (C, M, 2c) = [h_i ; h_j]
        qt = torch.einsum("moc,Cmc->Cmo", S["Rt"], hm[:, :Mt]).squeeze(-1)
        qb = torch.einsum("moc,Cmc->Cmo", S["Rb"], hm[:, Mt:])
        if self.nonlin: qt = qt + self.nl_ro_bias_t; qb = qb + self.nl_ro_bias_b
        gm = S["gm"]; Lr = S["Lref"]
        truss = qt * sF[:, gm[:Mt]]
        s = sF[:, gm[Mt:]].unsqueeze(-1)                               # (C, Mb, 1)
        scale = torch.cat([s, s * Lr[gm[Mt:]].view(1, -1, 1).expand(C, -1, 5)], -1)
        return {"truss": truss, "beam": qb * scale}

    # ------------------------------------------------------------------ interface identical to GNNForceL
    def forward_all(self, b, refine_steps=None):
        o = self.loads(self.structure(b), b.load_vec.float()[:, :3].unsqueeze(0))
        return {"truss": o["truss"][0], "beam": o["beam"][0]}

    def forward_force(self, b):
        return self.forward_all(b)

    def forward(self, b):
        return self.forward_all(b)

    def forward_multi(self, b, F):
        """F (C, n_nodes, 3): C load cases on the same (possibly batched) structure; structure stream run once."""
        return self.loads(self.structure(b), F.to(b.pos.dtype if b.pos.is_floating_point() else torch.float32))

    @torch.no_grad()
    def influence(self, b, chunk=512):
        """H explicitly: truss (Mt, n, 3), beam (Mb, 6, n, 3); column (node a, dof k) = response to a unit load there."""
        S = self.structure(b); n = S["n"]; eye = torch.eye(3 * n, device=b.pos.device).view(3 * n, n, 3)
        outs = [self.loads(S, eye[i:i + chunk]) for i in range(0, 3 * n, chunk)]
        T = torch.cat([o["truss"] for o in outs]); Bm = torch.cat([o["beam"] for o in outs])
        return {"truss": T.T.reshape(-1, n, 3), "beam": Bm.permute(1, 2, 0).reshape(-1, 6, n, 3)}
