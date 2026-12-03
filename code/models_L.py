"""Addendum L model pieces (refine-logs/EXPERIMENT_PLAN.md section 3). New file; models_y2r.py is not modified.

Components (names follow the plan):
  P1 global receptive field   global_mode in {"none", "deep", "vnode", "attn"}
  P2 member stiffness in the interaction   relative stiffness features on every message
  P3 invariance by construction   inputs are ratios to per-graph scales; outputs are multiplied back:
       forces by s_F (largest nodal load magnitude of the graph), moments by s_F * L_ref (median member length)
       -> exactly invariant to a uniform E scaling, exactly linear in a uniform load scaling.
  D  displacement decoding: a node head predicts 6 DOFs; member forces follow from exact element stiffness
  R  residual correction: u <- u + M(r), r = f - K u (matrix-free), shared weights over steps
Baseline for R: block-Jacobi preconditioned conjugate gradient with the same matrix-free operator (pcg_refine).

Element convention (OpenSees elasticBeamColumn, Linear transformation): local x = (x_j - x_i)/L,
local y = normalise(vecxz x local x), local z = local x x local y. Local DOF order per node [u, v, w, rx, ry, rz].
`beam_vecxz` (n_beams, 3) must be the vecxz the FE model used (generators' _frame); helper default_vecxz is only
for the unit tests and must be checked against _frame before use on real data (open item V1 in NOTES_L.md).
Mapping of local end forces to the stored basic-force order is `basic_from_local_torch`, to be checked against the
generators' basic_from_local (open item V2).
"""
from __future__ import annotations
import torch
import torch.nn as nn

# ------------------------------------------------------------------ per-graph scales and invariant features

def graph_of_members(b):
    """Graph index of every truss and beam (rows [trusses; beams])."""
    mem = torch.cat([b.member_index.long(), b.beam_index.long()], 1)
    return b.batch[mem[0]]


def _per_graph_median(x, g, n_graphs):
    out = x.new_empty(n_graphs)
    for k in range(n_graphs):
        out[k] = x[g == k].median()
    return out


def member_lengths(b):
    mem = torch.cat([b.member_index.long(), b.beam_index.long()], 1)
    return (b.pos[mem[1]] - b.pos[mem[0]]).norm(dim=-1).clamp(min=1e-9)


def graph_scales(b):
    """s_F: largest nodal load magnitude; L_ref: median member length; k_ref: median axial stiffness EA/L. Per graph."""
    G = int(b.batch.max()) + 1
    fmag = b.load_vec.float()[:, :3].norm(dim=-1)
    sF = fmag.new_zeros(G).scatter_reduce(0, b.batch, fmag, reduce="amax", include_self=True).clamp(min=1e-9)
    L = member_lengths(b)
    gm = graph_of_members(b)
    Lref = _per_graph_median(L.float(), gm, G)
    EA = torch.cat([b.member_E * b.member_A, b.beam_E * b.beam_A]).float()
    kref = _per_graph_median(EA / L.float(), gm, G)
    return sF, Lref, kref


def graph_bend_ref(b, kref):
    """Per-graph median of 12 E min(Iy, Iz) / L^3 over beams; graphs without beams fall back to kref."""
    G = kref.shape[0]
    bi = b.beam_index.long()
    if bi.shape[1] == 0:
        return kref
    Lb = (b.pos[bi[1]] - b.pos[bi[0]]).norm(dim=-1).clamp(min=1e-9).double()
    kb = (12 * b.beam_E.double() * torch.minimum(b.beam_Iy.double(), b.beam_Iz.double()) / Lb ** 3).float()
    gb = b.batch[bi[0]]
    out = kref.clone()
    for k in range(G):
        sel = gb == k
        if bool(sel.any()):
            out[k] = kb[sel].median()
    return out


def member_stiffness_rel(b, kref, Lref):
    """P2 + P3: log10 of [EA/L, 12EIy/L^3, 12EIz/L^3, GJ/L, EIy/L, EIz/L] relative to the graph's axial reference
    (bending terms brought to force/length units with L_ref), plus a truss flag. Rows [trusses; beams]. (M, 7)."""
    gm = graph_of_members(b)
    L = member_lengths(b).double()
    Mt = b.member_index.shape[1]
    kr = kref.double()[gm]; Lr = Lref.double()[gm]
    out = torch.zeros(L.shape[0], 7, dtype=torch.float64, device=L.device)
    qt = b.member_E.double() * b.member_A.double() / L[:Mt]
    out[:Mt, 0] = torch.log10(qt.clamp(min=1e-30) / kr[:Mt])
    out[:Mt, 6] = 1.0
    E, G = b.beam_E.double(), b.beam_G.double()
    A, Iy, Iz, J = (getattr(b, k).double() for k in ("beam_A", "beam_Iy", "beam_Iz", "beam_J"))
    Lb, krb, Lrb = L[Mt:], kr[Mt:], Lr[Mt:]
    q = torch.stack([E * A / Lb, 12 * E * Iy / Lb ** 3, 12 * E * Iz / Lb ** 3,
                     G * J / Lb / Lrb ** 2, E * Iy / Lb / Lrb ** 2, E * Iz / Lb / Lrb ** 2], -1)
    out[Mt:, :6] = torch.log10(q.clamp(min=1e-30) / krb.unsqueeze(-1))
    return out.float()


def node_inputs(b, sF, Lref):
    """P3 node inputs (12): graph-centred position / L_ref, load / s_F, bc_mask_dof (6)."""
    G = sF.shape[0]
    cnt = torch.zeros(G, device=b.pos.device).index_add_(0, b.batch, torch.ones_like(b.batch, dtype=torch.float))
    cen = torch.zeros(G, 3, device=b.pos.device).index_add_(0, b.batch, b.pos.float()) / cnt.unsqueeze(-1)
    p = (b.pos.float() - cen[b.batch]) / Lref[b.batch].unsqueeze(-1)
    f = b.load_vec.float()[:, :3] / sF[b.batch].unsqueeze(-1)
    return torch.cat([p, f, b.bc_mask_dof.float()], -1)


# ------------------------------------------------------------------ exact element mechanics (matrix-free)

def default_vecxz(d):
    """vecxz rule of the generators (gen_vierendeel._frame): global Z, or global Y when |local x . Z| > 0.99."""
    x = d / d.norm(dim=-1, keepdim=True)
    vz = torch.tensor([0.0, 0.0, 1.0], dtype=d.dtype, device=d.device).expand_as(x)
    vy = torch.tensor([0.0, 1.0, 0.0], dtype=d.dtype, device=d.device).expand_as(x)
    vert = (x[:, 2].abs() > 0.99).unsqueeze(-1)
    return torch.where(vert, vy, vz)


def local_frames(pos, idx, vecxz):
    """Rotation matrices R (M, 3, 3) with rows = local x, y, z in global coordinates; and lengths L."""
    d = pos[idx[1]] - pos[idx[0]]
    L = d.norm(dim=-1)
    ex = d / L.unsqueeze(-1)
    ey = torch.cross(vecxz, ex, dim=-1)
    ey = ey / ey.norm(dim=-1, keepdim=True)
    ez = torch.cross(ex, ey, dim=-1)
    return torch.stack([ex, ey, ez], 1), L


def beam_local_forces(dl, L, E, G, A, Iy, Iz, J):
    """Local end forces (M, 12) = K_local d_local for 3D Euler-Bernoulli beams. dl (M, 12): [u v w rx ry rz]_i, _j."""
    u1, v1, w1, rx1, ry1, rz1, u2, v2, w2, rx2, ry2, rz2 = dl.unbind(-1)
    N = E * A / L * (u2 - u1)
    T = G * J / L * (rx2 - rx1)
    a, c = 12 * E * Iz / L ** 3, 6 * E * Iz / L ** 2
    Fy1 = a * (v1 - v2) + c * (rz1 + rz2)
    Mz1 = c * (v1 - v2) + E * Iz / L * (4 * rz1 + 2 * rz2)
    Mz2 = c * (v1 - v2) + E * Iz / L * (2 * rz1 + 4 * rz2)
    a, c = 12 * E * Iy / L ** 3, 6 * E * Iy / L ** 2
    Fz1 = a * (w1 - w2) - c * (ry1 + ry2)
    My1 = -c * (w1 - w2) + E * Iy / L * (4 * ry1 + 2 * ry2)
    My2 = -c * (w1 - w2) + E * Iy / L * (2 * ry1 + 4 * ry2)
    return torch.stack([-N, Fy1, Fz1, -T, My1, Mz1, N, -Fy1, -Fz1, T, My2, Mz2], -1)


def element_forces(u, b, vecxz=None):
    """Matrix-free internal forces. u (n_nodes, 6) global displacements.
    Returns dict: truss_N (Mt,), beam_local (Mb, 12), nodal internal force vector (n_nodes, 6)."""
    pos = b.pos.to(u.dtype)
    fint = torch.zeros_like(u)
    out = {}
    mi = b.member_index.long()
    if mi.shape[1] > 0:
        d = pos[mi[1]] - pos[mi[0]]
        L = d.norm(dim=-1); ex = d / L.unsqueeze(-1)
        N = (b.member_E * b.member_A).to(u.dtype) / L * ((u[mi[1], :3] - u[mi[0], :3]) * ex).sum(-1)
        out["truss_N"] = N
        fint.index_add_(0, mi[0], torch.cat([-N.unsqueeze(-1) * ex, torch.zeros_like(ex)], -1))
        fint.index_add_(0, mi[1], torch.cat([N.unsqueeze(-1) * ex, torch.zeros_like(ex)], -1))
    else:
        out["truss_N"] = u.new_zeros(0)
    bi = b.beam_index.long()
    if bi.shape[1] > 0:
        if vecxz is None:
            vecxz = getattr(b, "beam_vecxz", None)
            vecxz = default_vecxz(pos[bi[1]] - pos[bi[0]]) if vecxz is None else vecxz.to(u.dtype)
        R, L = local_frames(pos, bi, vecxz)
        rot = lambda x: torch.einsum("mij,mj->mi", R, x)              # global -> local
        dl = torch.cat([rot(u[bi[0], :3]), rot(u[bi[0], 3:]), rot(u[bi[1], :3]), rot(u[bi[1], 3:])], -1)
        cast = lambda k: getattr(b, k).to(u.dtype)
        fl = beam_local_forces(dl, L, cast("beam_E"), cast("beam_G"), cast("beam_A"), cast("beam_Iy"),
                               cast("beam_Iz"), cast("beam_J"))
        out["beam_local"] = fl
        back = lambda x: torch.einsum("mji,mj->mi", R, x)              # local -> global
        fint.index_add_(0, bi[0], torch.cat([back(fl[:, 0:3]), back(fl[:, 3:6])], -1))
        fint.index_add_(0, bi[1], torch.cat([back(fl[:, 6:9]), back(fl[:, 9:12])], -1))
    else:
        out["beam_local"] = u.new_zeros(0, 12)
    out["fint"] = fint
    return out


def free_mask(b, dtype):
    return 1.0 - b.bc_mask_dof.to(dtype)


def residual(u, b, vecxz=None):
    """r = f_ext - f_int on free DOFs (fixed DOFs set to 0)."""
    f = torch.cat([b.load_vec.to(u.dtype)[:, :3], u.new_zeros(u.shape[0], 3)], -1)
    return (f - element_forces(u, b, vecxz)["fint"]) * free_mask(b, u.dtype)


def basic_from_local_torch(fl):
    """Stored basic-force order (N, T, My_i, My_j, Mz_i, Mz_j) from local end forces.
    Sign convention to be verified against the generators' basic_from_local (open item V2)."""
    return torch.stack([fl[:, 6], fl[:, 9], fl[:, 4], fl[:, 10], fl[:, 5], fl[:, 11]], -1)


# ------------------------------------------------------------------ classical baseline for R: block-Jacobi PCG

def _block_diag(b, dtype, vecxz=None):
    """6x6 diagonal block of K per node (exact): unit DOF k on every node, keeping only each element end's
    response at the end that moved (_own_response), so neighbouring nodes do not contaminate the block."""
    n = b.pos.shape[0]
    D = torch.zeros(n, 6, 6, dtype=dtype, device=b.pos.device)
    for k in range(6):
        e = torch.zeros(n, 6, dtype=dtype, device=b.pos.device); e[:, k] = 1.0
        D[:, :, k] = _own_response(e, b, vecxz)
    return D


def _own_response(e, b, vecxz):
    """K e restricted to each node's own contribution: element by element, only the end that moved."""
    pos = b.pos.to(e.dtype)
    f = torch.zeros_like(e)
    mi = b.member_index.long()
    if mi.shape[1] > 0:
        d = pos[mi[1]] - pos[mi[0]]; L = d.norm(dim=-1); ex = d / L.unsqueeze(-1)
        k = (b.member_E * b.member_A).to(e.dtype) / L
        for s in (0, 1):
            n_ = mi[s]
            fx = (k * (e[n_, :3] * ex).sum(-1)).unsqueeze(-1) * ex
            f.index_add_(0, n_, torch.cat([fx, torch.zeros_like(fx)], -1))
    bi = b.beam_index.long()
    if bi.shape[1] > 0:
        if vecxz is None:
            vecxz = getattr(b, "beam_vecxz", None)
            vecxz = default_vecxz(pos[bi[1]] - pos[bi[0]]) if vecxz is None else vecxz.to(e.dtype)
        R, L = local_frames(pos, bi, vecxz)
        rot = lambda x: torch.einsum("mij,mj->mi", R, x)
        back = lambda x: torch.einsum("mji,mj->mi", R, x)
        cast = lambda k: getattr(b, k).to(e.dtype)
        z = torch.zeros(bi.shape[1], 3, dtype=e.dtype, device=e.device)
        for s in (0, 1):
            n_ = bi[s]
            parts = [z, z, z, z]
            parts[2 * s] = rot(e[n_, :3]); parts[2 * s + 1] = rot(e[n_, 3:])
            fl = beam_local_forces(torch.cat(parts, -1), L, cast("beam_E"), cast("beam_G"), cast("beam_A"),
                                   cast("beam_Iy"), cast("beam_Iz"), cast("beam_J"))
            o = 6 * s
            f.index_add_(0, n_, torch.cat([back(fl[:, o:o + 3]), back(fl[:, o + 3:o + 6])], -1))
    return f


def pcg_refine(u0, b, steps, vecxz=None):
    """Block-Jacobi preconditioned CG on K u = f from u0, matrix-free; fixed DOFs held at 0. Returns u after `steps`."""
    dt = torch.float64
    u = (u0.to(dt) * free_mask(b, dt))
    m = free_mask(b, dt)
    D = _block_diag(b, dt, vecxz)
    eye = torch.eye(6, dtype=dt, device=u.device)
    D = D * m.unsqueeze(-1) * m.unsqueeze(-2) + eye * (1 - m).unsqueeze(-1)     # identity rows/cols on fixed DOFs
    Dinv = torch.linalg.inv(D)
    Kx = lambda x: element_forces(x * m, b, vecxz)["fint"] * m
    r = residual(u, b, vecxz)
    z = torch.einsum("nij,nj->ni", Dinv, r) * m
    p = z.clone(); rz = (r * z).sum()
    for _ in range(steps):
        Ap = Kx(p)
        alpha = rz / (p * Ap).sum().clamp(min=1e-300)
        u = u + alpha * p; r = r - alpha * Ap
        z = torch.einsum("nij,nj->ni", Dinv, r) * m
        rz_new = (r * z).sum()
        p = z + (rz_new / rz.clamp(min=1e-300)) * p; rz = rz_new
    return u


# ------------------------------------------------------------------ network blocks

def _mlp(d_in, d_hid, d_out, n_lin=2, dropout=0.0):
    layers, d = [], d_in
    for _ in range(n_lin - 1):
        layers += [nn.Linear(d, d_hid), nn.SiLU()] + ([nn.Dropout(dropout)] if dropout > 0 else [])
        d = d_hid
    layers.append(nn.Linear(d, d_out))
    return nn.Sequential(*layers)


class MPLayer(nn.Module):
    """m_ij = MLP(h_i, h_j, e_ij); mean aggregation; h_i <- LN(h_i + MLP(h_i, m_i))."""
    def __init__(self, d, d_e, agg="mean"):
        super().__init__()
        self.agg = agg
        self.msg = _mlp(2 * d + d_e, d, d, 2)
        self.upd = _mlp(2 * d, d, d, 2)
        self.ln = nn.LayerNorm(d)

    def forward(self, h, src, dst, e):
        m = self.msg(torch.cat([h[src], h[dst], e], -1))
        agg = h.new_zeros(h.shape).index_add_(0, dst, m)
        if self.agg == "mean":
            cnt = h.new_zeros(h.shape[0]).index_add_(0, dst, torch.ones_like(dst, dtype=h.dtype)).clamp(min=1)
            agg = agg / cnt.unsqueeze(-1)
        return self.ln(h + self.upd(torch.cat([h, agg], -1)))


class VirtualNode(nn.Module):
    """Global path: graph mean -> MLP -> added to every node (one per message-passing layer)."""
    def __init__(self, d):
        super().__init__()
        self.f = _mlp(2 * d, d, d, 2); self.ln = nn.LayerNorm(d)

    def forward(self, h, batch, g):
        G = g.shape[0]
        cnt = h.new_zeros(G).index_add_(0, batch, torch.ones_like(batch, dtype=h.dtype)).clamp(min=1)
        mean = h.new_zeros(G, h.shape[1]).index_add_(0, batch, h) / cnt.unsqueeze(-1)
        g = g + self.f(torch.cat([g, mean], -1))
        return self.ln(h + g[batch]), g


class GlobalAttention(nn.Module):
    """Global path: full self-attention over the nodes of each graph."""
    def __init__(self, d, heads=4):
        super().__init__()
        self.att = nn.MultiheadAttention(d, heads, batch_first=True); self.ln = nn.LayerNorm(d)

    def forward(self, h, batch):
        from torch_geometric.utils import to_dense_batch
        x, mask = to_dense_batch(h, batch)
        y, _ = self.att(x, x, x, key_padding_mask=~mask, need_weights=False)
        return self.ln(h + y[mask])


# ------------------------------------------------------------------ the model

D_NODE = 12
D_EDGE = 4 + 7          # direction (3), L / L_ref, relative stiffness (6) + truss flag


class GNNForceL(nn.Module):
    """Arms GS / GS-D / GS-R and their ablations.
    global_mode: "none" (5 layers), "deep" (n_layers as given), "vnode", "attn" (attention after layers 2 and 4).
    use_stiffness: P2 on (relative stiffness on every message) / off (zeros).
    invariant: P3 on / off (off: absolute log10 section and load features, no output scaling; ablation only).
    decode: "direct" (GS) or "disp" (GS-D); refine_steps > 0 adds the learned residual correction (GS-R)."""
    def __init__(self, d=256, n_layers=5, global_mode="vnode", use_stiffness=True, invariant=True,
                 decode="direct", refine_steps=0, dropout=0.05, d_glob=0, agg="mean"):
        """d_glob = 2 adds per-graph inputs flag * [1, log10 load-to-stiffness ratio] for the nonlinear branch
        (b.nl_flag, one value per graph). With flag = 0 the inputs are those of the linear model, so the exact load
        linearity and E invariance of P3 are kept for linear analysis."""
        super().__init__()
        self.d_glob = d_glob
        self.global_mode, self.use_stiffness, self.invariant = global_mode, use_stiffness, invariant
        self.decode, self.refine_steps = decode, refine_steps
        self.node_enc = _mlp(D_NODE + d_glob, d, d, 2)
        self.edge_enc = _mlp(D_EDGE, d // 4, d // 4, 2)
        self.layers = nn.ModuleList([MPLayer(d, d // 4, agg) for _ in range(n_layers)])
        self.vnodes = nn.ModuleList([VirtualNode(d) for _ in range(n_layers)]) if global_mode == "vnode" else None
        self.attn = nn.ModuleList([GlobalAttention(d) for _ in range(2)]) if global_mode == "attn" else None
        self.g0 = nn.Parameter(torch.zeros(d)) if global_mode == "vnode" else None
        self.drop = nn.Dropout(dropout)
        dm = 2 * d + D_EDGE
        self.truss_head = _mlp(dm, d, 1, 3, dropout)
        self.beam_head = _mlp(dm, d, 6, 3, dropout)
        self.node_head = _mlp(d, d, 6, 3, dropout)
        if refine_steps > 0:
            self.corr_enc = _mlp(6 + D_NODE + d_glob, d // 2, d // 2, 2)
            self.corr_layers = nn.ModuleList([MPLayer(d // 2, d // 4) for _ in range(3)])
            self.corr_head = _mlp(d // 2, d // 2, 6, 2)
            nn.init.zeros_(self.corr_head[-1].weight); nn.init.zeros_(self.corr_head[-1].bias)   # start as identity

    # -- features
    def _scales(self, b):
        sF, Lref, kref = graph_scales(b)
        if not self.invariant:
            sF, Lref, kref = torch.ones_like(sF), torch.ones_like(Lref), torch.ones_like(kref)
        return sF, Lref, kref

    def _edges(self, b, kref, Lref):
        mem = torch.cat([b.member_index.long(), b.beam_index.long()], 1)
        M = mem.shape[1]
        src = torch.cat([mem[0], mem[1]]); dst = torch.cat([mem[1], mem[0]])
        d = b.pos[dst].float() - b.pos[src].float()
        L = d.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        gm = torch.cat([graph_of_members(b)] * 2)
        k = member_stiffness_rel(b, kref, Lref)
        if not self.use_stiffness:
            k = torch.cat([torch.zeros_like(k[:, :6]), k[:, 6:]], -1)
        k2 = torch.cat([k, k], 0)
        e = torch.cat([d / L, L / Lref[gm].unsqueeze(-1), k2], -1)
        return src, dst, e, M

    def _encode(self, b, sF, Lref, kref):
        x = node_inputs(b, sF, Lref)
        if self.d_glob:
            lam = torch.log10((sF / (graph_bend_ref(b, kref) * Lref)).clamp(min=1e-30)) + 3.0
            flag = b.nl_flag.float()
            x = torch.cat([x, (flag.unsqueeze(-1) * torch.stack([torch.ones_like(lam), lam], -1))[b.batch]], -1)
        src, dst, e, M = self._edges(b, kref, Lref)
        ee = self.edge_enc(e)
        h = self.node_enc(x)
        G = sF.shape[0]
        g = self.g0.expand(G, -1) if self.g0 is not None else None
        for i, layer in enumerate(self.layers):
            h = self.drop(layer(h, src, dst, ee))
            if self.vnodes is not None:
                h, g = self.vnodes[i](h, b.batch, g)
            if self.attn is not None and i in (1, 3):
                h = self.attn[0 if i == 1 else 1](h, b.batch)
        return h, src, dst, e, M, x

    # -- outputs
    def _direct(self, b, h, src, dst, e, M, sF, Lref):
        Mt = b.member_index.shape[1]
        z = torch.cat([h[src[:M]], h[dst[:M]], e[:M]], -1)
        gm = graph_of_members(b)
        out = {"truss": self.truss_head(z[:Mt]).squeeze(-1) * sF[gm[:Mt]]}
        qb = self.beam_head(z[Mt:])
        s = sF[gm[Mt:]].unsqueeze(-1)
        scale = torch.cat([s, s * Lref[gm[Mt:]].unsqueeze(-1).expand(-1, 5)], -1)   # N; T, My_i, My_j, Mz_i, Mz_j
        out["beam"] = qb * scale
        return out

    def _disp_scale(self, b, sF, Lref, kref):
        """Translations ~ s_F / k_bend, rotations ~ that / L_ref; k_bend = per-graph median of 12 E I / L^3 over beams
        (bending governs displacements in these frames; the axial reference made targets O(1e2-1e3)). E-invariant."""
        kb = graph_bend_ref(b, kref) if self.invariant else torch.ones_like(kref)
        t = (sF / kb)[b.batch].unsqueeze(-1)
        return torch.cat([t.expand(-1, 3), (t / Lref[b.batch].unsqueeze(-1)).expand(-1, 3)], -1)

    def _forces_from_u(self, u, b):
        ef = element_forces(u.double(), b)
        return {"truss": ef["truss_N"].float(), "beam": basic_from_local_torch(ef["beam_local"]).float()}

    def _correct(self, u, b, x, src, dst, sF, Lref, kref, scale):
        r = residual(u.double(), b).float()
        rs = torch.cat([r[:, :3] / sF[b.batch].unsqueeze(-1), r[:, 3:] / (sF * Lref)[b.batch].unsqueeze(-1)], -1)
        _, _, e, _ = self._edges(b, kref, Lref)
        c = self.corr_enc(torch.cat([rs, x], -1))
        ee = self.edge_enc(e)
        for layer in self.corr_layers:
            c = layer(c, src, dst, ee)
        du = self.corr_head(c) * scale
        return (u + du) * free_mask(b, u.dtype)

    def forward_all(self, b, refine_steps=None):
        sF, Lref, kref = self._scales(b)
        h, src, dst, e, M, x = self._encode(b, sF, Lref, kref)
        if self.decode == "direct":
            return self._direct(b, h, src, dst, e, M, sF, Lref)
        scale = self._disp_scale(b, sF, Lref, kref)
        u = self.node_head(h) * scale * free_mask(b, h.dtype)
        steps = self.refine_steps if refine_steps is None else refine_steps
        for _ in range(steps):
            u = self._correct(u, b, x, src, dst, sF, Lref, kref, scale)
        out = self._forces_from_u(u, b)
        out["node"] = u
        out["u_hat"] = u / scale
        return out

    def forward_force(self, b):
        o = self.forward_all(b)
        return {"truss": o["truss"], "beam": o["beam"]}
