"""Re-implementations of two PUBLISHED GNN structural surrogates, adapted minimally to the addendum-L task
(3D steel frames with beams and trusses, nodal loads, member-force labels N / N, T, My_i, My_j, Mz_i, Mz_j).
New file; models_L.py and real_force_L.py are not modified. Deviations are listed in pilot_L/BASELINES_PUB_NOTES.md.

1. StructGNNPub  -- Chou et al., "StructGNN: an efficient graph neural network framework for static structural
   analysis", Computers & Structures 299 (2024) 107385; code github.com/CMMAi/StructGNN (read in full: GNN/layers.py,
   GNN/models.py Structure_GraphNetwork_pseudo, GNN/losses.py, Utils/normalization.py, train_structure_pseudo.py).
   Kept from the code: one SHARED GraphNetwork_layer (message = Linear(cat(x_i, x_j, e_ij)), update =
   Linear(cat(x_i, mean_j m_ij)), no hidden layers) applied layer_num times with ReLU after each application; layer_num
   tied to the structure size (= number of pseudo nodes); pseudo nodes, one per "story", with directed pseudo -> member-
   node edges (edge attr 0) and a pseudo-node chain (edge attr -1); linear encoder; separate decoders MLP(h, [64], k)
   with ReLU per output quantity; max-abs ("min = 0") normalisation of every input and output group over the training
   set; L1 loss summed over normalised outputs with |y| > 1e-4; Adam lr 5e-5.
   Adapted: "story" -> slice of nodes with the same coordinate along the principal horizontal (span) axis; the chain is
   bidirectional; node-slot outputs (6 direction slots per node) -> member-END readout conditioned on the unit direction
   of the member at that end; section properties added to the edge attributes (the published graphs have none).

2. MMPNApprox    -- He, Li, Kong, Deng, "Mechanics-inspired message passing network for generalization computation
   of bending structures", J. Building Engineering (2026) 115443, doi:10.1016/j.jobe.2026.115443; preprint
   SSRN 5459530. FULL TEXT NOT ACCESSIBLE (publisher and SSRN return 403; no abstract in Crossref / OpenAlex /
   Semantic Scholar; no code found). Only the title and a one-line description ("mechanics-inspired network +
   physics-constrained module; equilibrium relations carried into the graph model through message passing") were
   available. THIS CLASS IS AN APPROXIMATION built from that reading, not the published architecture:
   latent nodal displacement channels U (n, 6, C); in every layer each member computes its end forces from U with its
   EXACT element stiffness matrix (stiffness relation as the message), the end forces are assembled at the nodes
   (equilibrium relation as the aggregation) giving a nodal residual r = p - K U, and the node state is updated from
   learned messages + residual + a learned-step block-Jacobi correction. Physics-constrained module: member forces are
   computed from the predicted displacement with the exact element stiffness (forces = K_e u), and the native loss adds
   the equilibrium residual.
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import models_L as L


def n_params(m):
    return sum(p.numel() for p in m.parameters())


# ============================================================================ StructGNN

class _SGMLP(nn.Module):
    """StructGNN's MLP(input_dim, hidden_dims, output_dim, act): Linear layers, ReLU between them (not after the last)."""
    def __init__(self, d_in, hidden, d_out, act=False):
        super().__init__()
        dims = [d_in] + list(hidden) + [d_out]
        self.lins = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)])
        self.act = act

    def forward(self, x):
        for i, lin in enumerate(self.lins):
            x = lin(x)
            if self.act and i != len(self.lins) - 1:
                x = F.relu(x)
        return x


class _SGLayer(nn.Module):
    """GraphNetwork_layer: m_ij = Linear(x_i, x_j, e_ij) (x_i target, x_j source); mean over incoming edges;
    x_i' = Linear(x_i, agg_i). Nodes without incoming edges aggregate zeros (PyG mean)."""
    def __init__(self, d, d_e):
        super().__init__()
        self.msg = _SGMLP(2 * d + d_e, [], d)
        self.out = _SGMLP(2 * d, [], d)

    def forward(self, x, src, dst, e):
        m = self.msg(torch.cat([x[dst], x[src], e], -1))
        agg = x.new_zeros(x.shape).index_add_(0, dst, m)
        cnt = x.new_zeros(x.shape[0]).index_add_(0, dst, torch.ones_like(dst, dtype=x.dtype)).clamp(min=1)
        return self.out(torch.cat([x, agg / cnt.unsqueeze(-1)], -1))


def _groups_1d(v, tol):
    """Cluster 1D coordinates (numpy): new group when the sorted gap exceeds tol. Returns group id per entry, count."""
    order = np.argsort(v, kind="stable")
    gid_sorted = np.concatenate([[0], np.cumsum(np.diff(v[order]) > tol)])
    gid = np.empty_like(gid_sorted); gid[order] = gid_sorted
    return gid, int(gid_sorted[-1]) + 1


# node input groups (structural nodes): counts(3) | coords(3) | bc dof mask(6) | load(3)
SG_NODE = 15
# edge attr: is_beam, is_truss | L | A, Iy, Iz, J | E
SG_EDGE = 8
# per-end output groups and node displacement (native targets)
SG_END = ("N", "T", "My", "Mz", "Vy", "Vz")


class StructGNNPub(nn.Module):
    def __init__(self, hidden=256, dec_hidden=64, dropout_p=0.0, max_layers=64):
        super().__init__()
        self.hidden, self.dropout_p, self.max_layers = hidden, dropout_p, max_layers
        self.encoder = _SGMLP(SG_NODE, [], hidden)
        self.conv = _SGLayer(hidden, SG_EDGE)                      # ONE layer, re-applied layer_num times
        self.dec = nn.ModuleDict({k: _SGMLP(hidden + 4, [dec_hidden], 1, act=True) for k in SG_END})
        self.dec_disp = _SGMLP(hidden, [dec_hidden], 3, act=True)  # auxiliary native target (published: dispX, dispZ)
        # max-abs normalisers (published getMinMax_*: min = 0, max = max |.| over the training set), fitted by fit_norm
        for k in ("n_count", "n_coord", "n_load", "e_len", "e_A", "e_Iy", "e_Iz", "e_J", "e_E", "y_disp") + SG_END:
            self.register_buffer("s_" + k, torch.ones(1))

    # ---------------------------------------------------------------- graph with pseudo nodes
    @torch.no_grad()
    def _pseudo(self, b):
        """Slices along each graph's principal horizontal axis (global Z vertical). Returns per-node slice id (global
        pseudo index), per-graph slice count, per-node raw count features, pseudo-node raw features."""
        dev = b.pos.device
        pos = b.pos.detach().double().cpu().numpy(); bat = b.batch.cpu().numpy(); ld_all = b.load_vec[:, :3].detach().double().cpu().numpy()
        n = pos.shape[0]; G = int(bat.max()) + 1
        sid = np.empty(n, dtype=np.int64); counts = np.zeros((n, 3))
        ns, off, p_feat, p_graph = [], 0, [], []
        for g in range(G):
            idx = np.flatnonzero(bat == g); p = pos[idx]
            xy = p[:, :2] - p[:, :2].mean(0)
            w, V = np.linalg.eigh(xy.T @ xy); ax, tr = V[:, 1], V[:, 0]              # span axis, transverse axis
            s, t, z = xy @ ax, xy @ tr, p[:, 2]
            ext = max(np.ptp(s), np.ptp(t), np.ptp(z), 1e-9)
            gs, k_s = _groups_1d(s, 1e-3 * ext); _, k_t = _groups_1d(t, 1e-3 * ext); _, k_z = _groups_1d(z, 1e-3 * ext)
            sid[idx] = gs + off; counts[idx] = (k_s, k_z, k_t)
            # pseudo features: slice coordinate (normalised later with coords), resultant slice load
            sc = np.bincount(gs, weights=s, minlength=k_s) / np.bincount(gs, minlength=k_s)
            ld = np.stack([np.bincount(gs, weights=ld_all[idx, c], minlength=k_s) for c in range(3)], -1)
            p_feat.append(np.concatenate([np.tile([k_s, k_z, k_t], (k_s, 1)), (sc - s.min())[:, None], ld], -1))
            p_graph.append(np.full(k_s, g)); ns.append(k_s); off += k_s
        T = lambda v, dt=torch.float: torch.as_tensor(np.asarray(v), dtype=dt, device=dev)
        return T(sid, torch.long), T(ns, torch.long), T(counts), T(np.concatenate(p_feat)), T(np.concatenate(p_graph), torch.long)

    def _raw(self, b):
        """Unnormalised inputs: x_struct parts, pseudo parts, member edge parts, plus graph connectivity."""
        sid, ns, counts, pf, pg = self._pseudo(b)
        G = ns.shape[0]
        pmin = torch.full((G, 3), float("inf"), device=b.pos.device).scatter_reduce(
            0, b.batch.unsqueeze(-1).expand(-1, 3), b.pos.float(), reduce="amin", include_self=True)
        coord = b.pos.float() - pmin[b.batch]                       # published: grid indices from 0 at a corner
        mem = torch.cat([b.member_index.long(), b.beam_index.long()], 1); Mt = b.member_index.shape[1]
        Lm = (b.pos[mem[1]] - b.pos[mem[0]]).norm(dim=-1).float()
        nb = b.beam_index.shape[1]
        z = torch.zeros(Mt, device=b.pos.device)
        sec = dict(A=torch.cat([b.member_A.float(), b.beam_A.float()]), Iy=torch.cat([z, b.beam_Iy.float()]),
                   Iz=torch.cat([z, b.beam_Iz.float()]), J=torch.cat([z, b.beam_J.float()]),
                   E=torch.cat([b.member_E.float(), b.beam_E.float()]))
        is_beam = torch.cat([z, torch.ones(nb, device=b.pos.device)])
        return dict(sid=sid, ns=ns, counts=counts, coord=coord, bc=b.bc_mask_dof.float(), load=b.load_vec[:, :3].float(),
                    pf=pf, pg=pg, mem=mem, Lm=Lm, sec=sec, is_beam=is_beam)

    @torch.no_grad()
    def fit_norm(self, batches):
        """batches: iterable of collated batches (training set). Max |.| per group; targets from it.tN, it.qb, it.uF."""
        mx = {k: 0.0 for k in ("n_count", "n_coord", "n_load", "e_len", "e_A", "e_Iy", "e_Iz", "e_J", "e_E")}
        for b in batches:
            r = self._raw(b)
            upd = dict(n_count=torch.cat([r["counts"], r["pf"][:, :3]]), n_coord=torch.cat([r["coord"].reshape(-1), r["pf"][:, 3]]),
                       n_load=torch.cat([r["load"], r["pf"][:, 4:]]), e_len=r["Lm"], e_A=r["sec"]["A"], e_Iy=r["sec"]["Iy"],
                       e_Iz=r["sec"]["Iz"], e_J=r["sec"]["J"], e_E=r["sec"]["E"])
            for k, v in upd.items():
                mx[k] = max(mx[k], float(v.abs().max()))
        for k, v in mx.items():
            getattr(self, "s_" + k).fill_(v if v > 0 else 1.0)

    @torch.no_grad()
    def fit_norm_targets(self, items):
        mx = {k: 0.0 for k in ("y_disp",) + SG_END}
        for it in items:
            t = sg_end_targets(it)
            for k in SG_END:
                if t[k].numel(): mx[k] = max(mx[k], float(t[k].abs().max()))
            if hasattr(it, "uF"): mx["y_disp"] = max(mx["y_disp"], float(it.uF[:, :3].abs().max()))
        for k, v in mx.items():
            getattr(self, "s_" + k).fill_(v if v > 0 else 1.0)

    def _features(self, b):
        r = self._raw(b)
        n = b.pos.shape[0]; P = r["pf"].shape[0]; dev = b.pos.device
        xs = torch.cat([r["counts"] / self.s_n_count, r["coord"] / self.s_n_coord, r["bc"], r["load"] / self.s_n_load], -1)
        xp = torch.cat([r["pf"][:, :3] / self.s_n_count, r["pf"][:, 3:4] / self.s_n_coord, -torch.ones(P, 2, device=dev),
                        -torch.ones(P, 6, device=dev), r["pf"][:, 4:] / self.s_n_load], -1)
        x = torch.cat([xs, xp])                                            # pseudo nodes appended after member nodes
        mem, sec = r["mem"], r["sec"]
        ea = torch.cat([torch.stack([r["is_beam"], 1 - r["is_beam"]], -1), (r["Lm"] / self.s_e_len).unsqueeze(-1),
                        torch.stack([sec["A"] / self.s_e_A, sec["Iy"] / self.s_e_Iy, sec["Iz"] / self.s_e_Iz,
                                     sec["J"] / self.s_e_J, sec["E"] / self.s_e_E], -1)], -1)
        src = [mem[0], mem[1]]; dst = [mem[1], mem[0]]; ee = [ea, ea]
        # pseudo -> member nodes (directed, attr 0)
        src.append(n + r["sid"]); dst.append(torch.arange(n, device=dev)); ee.append(torch.zeros(n, SG_EDGE, device=dev))
        # pseudo chain (published: directed from the loaded roof down; here bidirectional along the span)
        same = r["pg"][1:] == r["pg"][:-1]; a_ = torch.arange(P - 1, device=dev)[same] + n
        src += [a_, a_ + 1]; dst += [a_ + 1, a_]; ee += [-torch.ones(len(a_), SG_EDGE, device=dev)] * 2
        graph_of_node = torch.cat([b.batch, r["pg"]])
        return x, torch.cat(src), torch.cat(dst), torch.cat(ee), r, graph_of_node

    def forward_all(self, b):
        x, src, dst, e, r, gnode = self._features(b)
        n = b.pos.shape[0]
        h = self.encoder(x)
        n_layers = r["ns"].clamp(max=self.max_layers)                     # published: layer_num = number of stories
        for i in range(int(n_layers.max())):
            active = (n_layers[gnode] > i).unsqueeze(-1)
            hn = F.relu(self.conv(h, src, dst, e))
            hn = F.dropout(hn, p=self.dropout_p, training=self.training)
            h = torch.where(active, hn, h)
        hm = h[:n]
        mem = r["mem"]; Mt = b.member_index.shape[1]
        d = (b.pos[mem[1]] - b.pos[mem[0]]).float(); u_dir = d / d.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        ib = r["is_beam"].unsqueeze(-1)
        zi = torch.cat([hm[mem[0]], u_dir, ib], -1); zj = torch.cat([hm[mem[1]], -u_dir, ib], -1)
        oi = {k: self.dec[k](zi).squeeze(-1) for k in SG_END}; oj = {k: self.dec[k](zj).squeeze(-1) for k in SG_END}
        s = {k: getattr(self, "s_" + k) for k in SG_END}
        Nm = 0.5 * (oi["N"] + oj["N"]) * s["N"]
        beam = torch.stack([Nm[Mt:], 0.5 * (oi["T"] + oj["T"])[Mt:] * s["T"], oi["My"][Mt:] * s["My"], oj["My"][Mt:] * s["My"],
                            oi["Mz"][Mt:] * s["Mz"], oj["Mz"][Mt:] * s["Mz"]], -1)
        return {"truss": Nm[:Mt], "beam": beam, "end_i": oi, "end_j": oj, "disp_n": self.dec_disp(hm)}


def sg_end_targets(it):
    """Per-end targets of one graph, rows [trusses; beams], unnormalised. Shear (auxiliary, as in the published target
    set) from member equilibrium without span loads: Vy = (Mz_i + Mz_j) / L, Vz = (My_i + My_j) / L."""
    if hasattr(it, "_sgt"):
        return it._sgt
    mi, bi = it.member_index, it.beam_index; Mt = mi.shape[1]
    q = it.qb.float(); Lb = (it.pos[bi[1]] - it.pos[bi[0]]).norm(dim=-1).float()
    z = torch.zeros(Mt)
    t = dict(N=torch.cat([it.tN.float(), q[:, 0]]), T=torch.cat([z, q[:, 1]]), My_i=torch.cat([z, q[:, 2]]), My_j=torch.cat([z, q[:, 3]]),
             Mz_i=torch.cat([z, q[:, 4]]), Mz_j=torch.cat([z, q[:, 5]]), Vy=torch.cat([z, (q[:, 4] + q[:, 5]) / Lb]),
             Vz=torch.cat([z, (q[:, 2] + q[:, 3]) / Lb]))
    t["My"] = torch.cat([t["My_i"], t["My_j"]]); t["Mz"] = torch.cat([t["Mz_i"], t["Mz_j"]])
    it._sgt = t
    return t


def sg_native_loss(m, items, o, dev, thr=1e-4):
    """Published L1_Loss: sum |y_n - y_hat_n| over normalised entries with |y_n| > thr (here averaged over the graphs
    of the batch; the published batch size is 1). Targets: per-end N, T, My, Mz, Vy, Vz (beam-only quantities on beam
    ends) and nodal translations."""
    tg = [sg_end_targets(it) for it in items]; mts = [it.member_index.shape[1] for it in items]
    cat = lambda xs: torch.cat(xs).to(dev)
    Mt_all = sum(mts)
    Y = {"N": (cat([t["N"][:mt] for t, mt in zip(tg, mts)] + [t["N"][mt:] for t, mt in zip(tg, mts)]),) * 2}
    for k in ("T", "Vy", "Vz"):
        Y[k] = (cat([t[k][mt:] for t, mt in zip(tg, mts)]),) * 2
    for k in ("My", "Mz"):
        Y[k] = tuple(cat([t[f"{k}_{e}"][mt:] for t, mt in zip(tg, mts)]) for e in ("i", "j"))
    tot = 0.0
    for k in SG_END:
        sk = getattr(m, "s_" + k)
        for p_, y_ in ((o["end_i"][k], Y[k][0]), (o["end_j"][k], Y[k][1])):
            if k != "N": p_ = p_[Mt_all:]
            y_ = y_.float() / sk; c = y_.abs() > thr
            tot = tot + (p_[c] - y_[c]).abs().sum()
    if all(hasattr(it, "uF") for it in items):
        y = cat([it.uF[:, :3] for it in items]).float() / m.s_y_disp; c = y.abs() > thr
        tot = tot + (o["disp_n"][c] - y[c]).abs().sum()
    return tot / len(items)


# ============================================================================ MMPN (approximation)

class MMPNApprox(nn.Module):
    """See module docstring. Inputs: the scale-free node / edge features of models_L (load / s_F, positions / L_ref,
    relative member stiffness) -- a choice of this re-implementation (the paper's inputs are unknown)."""
    def __init__(self, d=256, n_layers=6, C=4, dropout=0.0, omega0=0.2):
        super().__init__()
        self.use_stiffness, self.invariant = True, True                  # used by the borrowed models_L helpers
        self.C, self.n_layers = C, n_layers
        self.node_enc = L._mlp(L.D_NODE, d, d, 2)
        self.edge_enc = L._mlp(L.D_EDGE, d // 4, d // 4, 2)
        self.msg = nn.ModuleList([L._mlp(2 * d + d // 4 + 12 * C, d, d, 2) for _ in range(n_layers)])
        self.upd = nn.ModuleList([L._mlp(2 * d + 6 * C, d, d, 2) for _ in range(n_layers)])
        self.ln = nn.ModuleList([nn.LayerNorm(d) for _ in range(n_layers)])
        self.uhead = nn.ModuleList([nn.Linear(d, 6 * C) for _ in range(n_layers)])
        self.omega_raw = nn.Parameter(torch.full((n_layers, C), float(torch.logit(torch.tensor(omega0 / 0.5)))))
        self.drop = nn.Dropout(dropout)
        for lin in self.uhead:
            nn.init.normal_(lin.weight, std=1e-3); nn.init.zeros_(lin.bias)

    _edges = L.GNNForceL._edges
    _disp_scale = L.GNNForceL._disp_scale

    @staticmethod
    def _replicate(b, C):
        """The batch repeated C times (one copy per latent channel), so that one element_forces call serves all channels."""
        import types
        n = b.pos.shape[0]; off = lambda idx: torch.cat([idx + c * n for c in range(C)], 1)
        r = types.SimpleNamespace(pos=b.pos.repeat(C, 1), member_index=off(b.member_index.long()), beam_index=off(b.beam_index.long()))
        for k in ("member_E", "member_A", "beam_E", "beam_G", "beam_A", "beam_Iy", "beam_Iz", "beam_J"):
            setattr(r, k, getattr(b, k).repeat(C))
        return r

    def _stiff_msg(self, Ud, bC, sc_t, sc_b, Mt, Mb):
        """Exact element stiffness applied to the latent displacements of every channel: member end forces (message)
        and assembled nodal internal forces (aggregation = nodal equilibrium)."""
        n, C = Ud.shape[0], self.C
        ef = L.element_forces(Ud.permute(2, 0, 1).reshape(C * n, 6), bC)
        tN = ef["truss_N"].view(C, Mt, 1) / sc_t                         # (C, Mt, 1)
        fl = ef["beam_local"].view(C, Mb, 12) / sc_b                     # (C, Mb, 12)
        mt = torch.cat([tN, tN.new_zeros(C, Mt, 11)], -1)
        me = torch.cat([mt, fl], 1).permute(1, 0, 2).reshape(Mt + Mb, 12 * C)
        return me, ef["fint"].view(C, n, 6).permute(1, 2, 0)

    def forward_all(self, b):
        sF, Lref, kref = L.graph_scales(b)
        x = L.node_inputs(b, sF, Lref)
        src, dst, e, M = self._edges(b, kref, Lref)
        ee = self.edge_enc(e); h = self.node_enc(x)
        n = b.pos.shape[0]; Mt = b.member_index.shape[1]; gm = L.graph_of_members(b)
        scale = self._disp_scale(b, sF, Lref, kref)                      # (n, 6) displacement units
        free = L.free_mask(b, h.dtype)
        fsc = torch.cat([sF[b.batch].unsqueeze(-1).expand(-1, 3), (sF * Lref)[b.batch].unsqueeze(-1).expand(-1, 3)], -1)
        p = torch.cat([b.load_vec[:, :3].float(), h.new_zeros(n, 3)], -1)
        with torch.no_grad():                                             # block-Jacobi preconditioner (exact)
            D = L._block_diag(b, torch.float64)
            m64 = free.double(); eye = torch.eye(6, dtype=torch.float64, device=h.device)
            D = D * m64.unsqueeze(-1) * m64.unsqueeze(-2) + eye * (1 - m64).unsqueeze(-1)
            dd = D.diagonal(dim1=-2, dim2=-1).abs().amax(-1).clamp(min=1e-30)
            D = D + 1e-9 * dd[:, None, None] * eye                       # guard against singular rotational blocks
            Dinv = torch.linalg.inv(D).float()
        U = h.new_zeros(n, 6, self.C)
        omega = 0.5 * torch.sigmoid(self.omega_raw)
        bC = self._replicate(b, self.C); Mb = b.beam_index.shape[1]
        sc_t = sF[gm[:Mt]].unsqueeze(-1)
        sFb, Lb = sF[gm[Mt:]].unsqueeze(-1), (sF * Lref)[gm[Mt:]].unsqueeze(-1)
        sc_b = torch.cat([sFb.expand(-1, 3), Lb.expand(-1, 3)] * 2, -1)
        for l in range(self.n_layers):
            Ud = U * scale.unsqueeze(-1)
            me, fint = self._stiff_msg(Ud, bC, sc_t, sc_b, Mt, Mb)
            res = (p.unsqueeze(-1) - fint) * free.unsqueeze(-1)          # (n, 6, C), force units
            res_n = res / fsc.unsqueeze(-1)
            m2 = torch.cat([me, me])
            msg = self.msg[l](torch.cat([h[src], h[dst], ee, m2], -1))
            agg = h.new_zeros(h.shape).index_add_(0, dst, msg)
            cnt = h.new_zeros(n).index_add_(0, dst, torch.ones_like(dst, dtype=h.dtype)).clamp(min=1)
            h = self.ln[l](h + self.upd[l](torch.cat([h, agg / cnt.unsqueeze(-1), res_n.reshape(n, -1)], -1)))
            h = self.drop(h)
            dU = torch.einsum("nij,njc->nic", Dinv, res) / scale.unsqueeze(-1)
            U = (U + omega[l] * dU + self.uhead[l](h).view(n, 6, self.C)) * free.unsqueeze(-1)
        u = U[:, :, 0] * scale * free
        ef = L.element_forces(u, b)                                       # physics-constrained module: forces = K_e u
        res = (p - ef["fint"]) * free / fsc
        return {"truss": ef["truss_N"], "beam": L.basic_from_local_torch(ef["beam_local"]), "u_hat": U[:, :, 0],
                "res_n": res, "scale": scale, "node": u}


def mmpn_native_loss(m, items, o, dev, w_eq=1.0):
    """APPROXIMATE native loss (paper not accessible): MSE on displacements (translations / rotations each divided by
    the graph's largest FE value) + MSE on load-normalised member forces + w_eq * mean squared non-dimensional nodal
    equilibrium residual (physics-constrained module)."""
    tot = 0.0; n0 = t0 = b0 = 0
    for it in items:
        nn_, mt, mb = it.pos.shape[0], it.member_index.shape[1], it.beam_index.shape[1]
        uF = it.uF.float().to(dev)
        su = torch.cat([uF[:, :3].abs().max().expand(3), uF[:, 3:].abs().max().expand(3)]).clamp(min=1e-30)
        y_u = uF / su; p_u = o["node"][n0:n0 + nn_] / su
        q = torch.cat([o["truss"][t0:t0 + mt], o["beam"][b0:b0 + mb].reshape(-1)])
        y = torch.cat([it.tN, it.qb.reshape(-1)]).float().to(dev); s = it.sc.float().to(dev)
        tot = tot + F.mse_loss(p_u, y_u) + F.mse_loss(q / s, y / s) + w_eq * o["res_n"][n0:n0 + nn_].pow(2).mean()
        n0 += nn_; t0 += mt; b0 += mb
    return tot / len(items)
