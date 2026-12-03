"""Neural Green's Operator baseline for member forces (arm NGO). New file; models_L.py / models_loadlin_L.py untouched.

Graph transfer of
  [NGO] Melchers, Prins, Abdelmalik, CMAME 455 (2026) 118893 (arXiv 2406.01857):  u ~ phi_m(x) A_mn(F[theta]) d_n[f],
        d_n = int psi_n f  (Eqs. 2.8-2.10, 3.1); A from a "system net" of the coefficient field; bases fixed or learned
        (Remark 3); output exactly linear in f.
  [NGF] Yoo, Yeo, Hwang, Sung, NeurIPS 2025 (arXiv 2511.01924; code github.com/KAIST-Visual-AI-Group/NGF):
        G_theta = (K Phi)(K Phi)^T with per-point features Phi from a geometry encoder (Eq. 8), u = K^T G K M f (Eq. 10);
        in the official SimpleModel: u_in = A (A^T (M f)) * D^-1/2 with A = gelu(Linear(feat)), or A (C^T f) (Petrov form).

Here (all coefficient maps from the structure G only; the load enters only through one linear contraction):
  structure encoder = GNNLoadLin's (= GNNForceL's encoder with the three load channels zeroed): z_i (d), vnode state g_G
  node / edge trunks t_i, t_ij (LayerNorm'd MLPs, as GNNLoadLin)
  test functions   psi_i in R^{r x 3} per node   (psi="learned": Linear(t_i);  psi="spline": FIXED tensor-product basis
                   of the node's normalised coordinates, cubic B-splines along the span x hats across y x linear in z,
                   times the 3 load components -> r_in = 3 nx ny 2; the discrete analogue of NGO's fixed B-spline basis)
  load moments     d_G = sum_{i in G} psi_i (f_i / s_F)                                   (r_in)   [quadrature = nodal sum]
  system net       A(G) = A0 + N(mean_i z_i, g_G)    in R^{r x r_in}  (N: MLP, last layer zero-initialised;
                   A0 = I for square, fixed random/sqrt(r_in) otherwise);  A_mode="none": A = I (pure NGF factorisation)
  out="direct"   (default; Petrov-Galerkin, rectangular load -> member-force operator with member-wise trial functions)
                   q_e = Phi_e A(G) d_G / sqrt(r_in),  Phi_e in R^{n_out x r} = MLP(t_ij, t_ji)
                   physical: truss N = q s_F; beam (N, T, My_i, My_j, Mz_i, Mz_j) = q [s_F, s_F L_ref x 5]   (as GNNLoadLin)
  out="disp"     (Bubnov-Galerkin, symmetric PSD displacement Green's operator as NGF, then EXACT element recovery)
                   u = (1/k_b) S Phi_u B B^T Phi_u^T S f / r,  Phi_u in R^{6n x r} per node (fixed DOFs masked = NGF's K),
                   B = I + N(G) (r x r), S = diag(1,1,1,1/L_ref x 3); member forces = models_L.element_forces(u) (float64)
=> q = H_NGO(G) f exactly; rank(H_NGO) <= r (direct: r; disp: r before recovery).
Interface identical to GNNLoadLin: forward_all / forward_force / forward / forward_multi / influence / structure / loads.
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import models_L as L


def _scatter_sum(x, idx, n, dim):
    shape = list(x.shape); shape[dim] = n
    return x.new_zeros(shape).index_add_(dim, idx, x)


def _bspline3(t):
    """Cardinal cubic B-spline, support |t| < 2."""
    a = t.abs()
    return torch.where(a < 1, 2 / 3 - a ** 2 + a ** 3 / 2, torch.where(a < 2, (2 - a) ** 3 / 6, torch.zeros_like(a)))


def spline_basis(pos, batch, G, nx=16, ny=4):
    """Fixed geometric test basis per node (n, nx*ny*2): normalised per-graph bounding box coordinates (xi, eta, zeta);
    cubic B-splines in xi (nx uniform centres on [0,1], spacing h), hat functions in eta (ny centres), linear in zeta."""
    p = pos.float()
    lo = torch.full((G, 3), float("inf"), device=p.device).scatter_reduce(0, batch.unsqueeze(-1).expand(-1, 3), p, "amin")
    hi = torch.full((G, 3), -float("inf"), device=p.device).scatter_reduce(0, batch.unsqueeze(-1).expand(-1, 3), p, "amax")
    rng = (hi - lo)
    flat = (rng <= 1e-6 * rng.amax(-1, keepdim=True))[batch]                   # degenerate direction (e.g. planar) -> 0.5
    s = torch.where(flat, torch.full_like(p, 0.5), (p - lo[batch]) / rng[batch].clamp(min=1e-12))
    cx = torch.linspace(0, 1, nx, device=p.device); hx = 1.0 / (nx - 1)
    bx = _bspline3((s[:, :1] - cx) / hx)                                        # (n, nx)
    cy = torch.linspace(0, 1, ny, device=p.device); hy = 1.0 / (ny - 1)
    by = (1 - ((s[:, 1:2] - cy) / hy).abs()).clamp(min=0)                       # (n, ny)
    bz = torch.stack([1 - s[:, 2], s[:, 2]], -1)                                # (n, 2)
    return (bx[:, :, None, None] * by[:, None, :, None] * bz[:, None, None, :]).reshape(p.shape[0], -1)


class GNNGreenNGO(nn.Module):
    def __init__(self, d=256, n_layers=5, r=64, d_t=128, a_hid=32, psi="learned", A_mode="mlp", out="direct",
                 nx=16, ny=4, dropout=0.05, agg="mean"):
        super().__init__()
        assert psi in ("learned", "spline") and A_mode in ("mlp", "none") and out in ("direct", "disp")
        assert not (out == "disp" and psi == "spline"), "disp (Bubnov) mode uses the trial features as test functions"
        self.global_mode = "vnode"; self.invariant = True; self.decode = out; self.refine_steps = 0
        self.r, self.psi_mode, self.A_mode, self.out, self.nx, self.ny = r, psi, A_mode, out, nx, ny
        # ---- structure stream (names as GNNForceL / GNNLoadLin)
        self.node_enc = L._mlp(L.D_NODE, d, d, 2)
        self.edge_enc = L._mlp(L.D_EDGE, d // 4, d // 4, 2)
        self.layers = nn.ModuleList([L.MPLayer(d, d // 4, agg) for _ in range(n_layers)])
        self.vnodes = nn.ModuleList([L.VirtualNode(d) for _ in range(n_layers)])
        self.g0 = nn.Parameter(torch.zeros(d))
        self.drop = nn.Dropout(dropout)
        self.node_trunk = nn.Sequential(L._mlp(d, d_t, d_t, 2), nn.LayerNorm(d_t))
        # ---- operator heads
        if out == "direct":
            self.edge_trunk = nn.Sequential(L._mlp(2 * d + L.D_EDGE, d_t, d_t, 2), nn.LayerNorm(d_t))
            self.r_in = 3 * r if psi == "learned" else 3 * nx * ny * 2
            if psi == "learned":
                self.psi_head = nn.Linear(d_t, 3 * r)                     # test functions (node, load component)
            self.phi_t = L._mlp(2 * d_t, d_t, 1 * r, 2)                    # trial functions per member (stored orientation)
            self.phi_b = L._mlp(2 * d_t, d_t, 6 * r, 2)
            self.n_A = (r, self.r_in // 3 if psi == "learned" else self.r_in)
        else:
            self.phi_u = nn.Linear(d_t, 6 * r)                             # nodal Green's features, 6 DOF
            self.n_A = (r, r)
        if A_mode == "mlp":                                                 # system net: graph summary -> coefficient matrix
            self.sys = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, a_hid), nn.SiLU(), nn.Linear(a_hid, self.n_A[0] * self.n_A[1]))
            nn.init.zeros_(self.sys[-1].weight); nn.init.zeros_(self.sys[-1].bias)
        ra, ca = self.n_A
        A0 = torch.eye(ra) if ra == ca else torch.randn(ra, ca, generator=torch.Generator().manual_seed(0)) / math.sqrt(ca)
        self.register_buffer("A0", A0)

    use_stiffness = True

    # ------------------------------------------------------------------ structure stream (once per structure)
    def structure(self, b):
        _, Lref, kref = L.graph_scales(b)
        G = Lref.shape[0]; n = b.pos.shape[0]
        x = L.node_inputs(b, torch.ones_like(Lref), Lref)
        x = torch.cat([x[:, :3], torch.zeros_like(x[:, 3:6]), x[:, 6:]], -1)   # load channels removed
        src, dst, e, M = L.GNNForceL._edges(self, b, kref, Lref)
        ee = self.edge_enc(e); h = self.node_enc(x); gv = self.g0.expand(G, -1)
        for i, layer in enumerate(self.layers):
            h = self.drop(layer(h, src, dst, ee))
            h, gv = self.vnodes[i](h, b.batch, gv)
        t_n = self.node_trunk(h)
        cnt = h.new_zeros(G).index_add_(0, b.batch, torch.ones_like(b.batch, dtype=h.dtype)).clamp(min=1)
        pooled = torch.cat([_scatter_sum(h, b.batch, G, 0) / cnt.unsqueeze(-1), gv], -1)
        ra, ca = self.n_A
        Ag = self.A0.expand(G, ra, ca)
        if self.A_mode == "mlp":
            Ag = Ag + self.sys(pooled).view(G, ra, ca)
        S = dict(G=G, n=n, Lref=Lref, batch=b.batch, M=M, Mt=b.member_index.shape[1], gm=L.graph_of_members(b))
        if self.out == "direct":
            t_e = self.edge_trunk(torch.cat([h[src], h[dst], e], -1))
            tm = torch.cat([t_e[:M], t_e[M:]], -1)
            S["Phi_t"] = self.phi_t(tm[:S["Mt"]]).view(-1, 1, self.r)
            S["Phi_b"] = self.phi_b(tm[S["Mt"]:]).view(-1, 6, self.r)
            if self.psi_mode == "learned":
                S["Psi"] = self.psi_head(t_n).view(n, self.r, 3)            # d_r = sum_i Psi_i[r, k] f_ik
                S["A"] = Ag                                                  # (G, r, r): acts on the r test moments per component-mixed psi
            else:
                S["Psi_s"] = spline_basis(b.pos, b.batch, G, self.nx, self.ny)   # (n, nb)
                S["A"] = Ag                                                  # (G, r, 3 nb)
        else:
            m = L.free_mask(b, t_n.dtype)                                    # (n, 6): NGF's interior selection K
            S["Phi_u"] = self.phi_u(t_n).view(n, 6, self.r) * m.unsqueeze(-1)
            S["B"] = Ag
            S["kb"] = L.graph_bend_ref(b, kref); S["b"] = b
        return S

    # ------------------------------------------------------------------ load action (linear in F), batched over cases
    def loads(self, S, F):
        """F (C, n, 3) physical nodal loads -> truss (C, Mt), beam (C, Mb, 6) physical units."""
        C = F.shape[0]; batch, G, n = S["batch"], S["G"], S["n"]
        fmag = F.norm(dim=-1)
        sF = fmag.new_zeros(C, G).scatter_reduce(1, batch.expand(C, -1), fmag, reduce="amax", include_self=True).clamp(min=1e-9)
        ft = F / sF[:, batch].unsqueeze(-1)                                  # (C, n, 3)
        if self.out == "direct":
            if self.psi_mode == "learned":
                dn = torch.einsum("nrk,Cnk->Cnr", S["Psi"], ft)
            else:
                dn = torch.einsum("nb,Cnk->Cnbk", S["Psi_s"], ft).reshape(C, n, -1)
            dG = _scatter_sum(dn, batch, G, 1)                               # (C, G, r_in')  test moments
            a = torch.einsum("grs,Cgs->Cgr", S["A"], dG) / math.sqrt(self.r_in)
            gm, Mt = S["gm"], S["Mt"]
            qt = torch.einsum("mor,Cmr->Cmo", S["Phi_t"], a[:, gm[:Mt]]).squeeze(-1)
            qb = torch.einsum("mor,Cmr->Cmo", S["Phi_b"], a[:, gm[Mt:]])
            Lr = S["Lref"]
            truss = qt * sF[:, gm[:Mt]]
            s = sF[:, gm[Mt:]].unsqueeze(-1)
            scale = torch.cat([s, s * Lr[gm[Mt:]].view(1, -1, 1).expand(C, -1, 5)], -1)
            return {"truss": truss, "beam": qb * scale}
        # ---- disp: symmetric PSD Green's operator on the 6n DOFs, then exact recovery
        Phi = S["Phi_u"]; B = S["B"]; Lr = S["Lref"]
        dn = torch.einsum("nkr,Cnk->Cnr", Phi[:, :3], ft)                    # S f = f (no applied moments)
        dG = _scatter_sum(dn, batch, G, 1)                                   # (C, G, r)
        a = torch.einsum("grs,Cgs->Cgr", B, torch.einsum("gsr,Cgs->Cgr", B, dG)) / self.r   # B B^T d
        uh = torch.einsum("nkr,Cnr->Cnk", Phi, a[:, batch])                  # (C, n, 6)
        t = (sF / S["kb"].unsqueeze(0))[:, batch].unsqueeze(-1)              # s_F / k_b
        rot = (1.0 / Lr)[batch].view(1, -1, 1)
        u = torch.cat([uh[..., :3], uh[..., 3:] * rot], -1) * t              # S Phi B B^T Phi^T S f / k_b
        tr, bm = [], []
        for c in range(C):
            ef = L.element_forces(u[c].double(), S["b"])
            tr.append(ef["truss_N"].float()); bm.append(L.basic_from_local_torch(ef["beam_local"]).float())
        return {"truss": torch.stack(tr), "beam": torch.stack(bm), "u": u}

    # ------------------------------------------------------------------ interface identical to GNNLoadLin
    def forward_all(self, b, refine_steps=None):
        o = self.loads(self.structure(b), b.load_vec.float()[:, :3].unsqueeze(0))
        return {"truss": o["truss"][0], "beam": o["beam"][0]}

    def forward_force(self, b):
        return self.forward_all(b)

    def forward(self, b):
        return self.forward_all(b)

    def forward_multi(self, b, F):
        return self.loads(self.structure(b), F.to(torch.float32))

    @torch.no_grad()
    def influence(self, b, chunk=512):
        S = self.structure(b); n = S["n"]; eye = torch.eye(3 * n, device=b.pos.device).view(3 * n, n, 3)
        outs = [self.loads(S, eye[i:i + chunk]) for i in range(0, 3 * n, chunk)]
        T = torch.cat([o["truss"] for o in outs]); Bm = torch.cat([o["beam"] for o in outs])
        return {"truss": T.T.reshape(-1, n, 3), "beam": Bm.permute(1, 2, 0).reshape(-1, 6, n, 3)}
