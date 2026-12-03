"""Y2R model pieces (IMPLEMENTATION_NOTES B1-B3, C2). Copies/adaptations; the originals are not modified.

- member_cond(b): per-member section features (B1).
- GNNForceY2R: structfm/models/gnn_force.py::GNNForce with the readout input widened by d_cond.
- build_transformer(variant, ...): constitutive backbone + BasicForceHead(d_cond) per variant TL/TE/TF/TS.
- attach_forward_force(model): gives the transformer a forward_force(b) that passes the member features.
- targets / invert: output forms N (original stiffness-normalised) and P (physical / RMS).
"""
from __future__ import annotations
import sys, types
import torch
import torch.nn as nn

REPO = "/home/kewei/GeoPhysicsMAE"
for p in [REPO, f"{REPO}/paper2_foundation/data", f"{REPO}/structfm/models", f"{REPO}/structfm/train"]:
    if p not in sys.path:
        sys.path.insert(0, p)
from gnn_force import _node_features, EdgeCondConv                      # noqa: E402
from constitutive_backbone import build_constitutive_backbone           # noqa: E402
from lora_wrapper import inject_lora, freeze_all, unfreeze_lora         # noqa: E402
from basic_force_head import BasicForceHead                             # noqa: E402
from finetune_basic_force import beam_scales                            # noqa: E402

B2_CKPT = f"{REPO}/structfm/exp_outputs/constitutive_pretrain_B2_no_fid_seed42/best.pth"
B2_SHA256 = "d1f251c3240b83ef8430d7e3e8673414d67e6dc1287bd09671283f35f38d36b5"
D_COND = 5
TE_KEYS = ("backbone.encoder.phys_projector.mlp.0.", "backbone.encoder.feat_pool.0.")
NOT_FORCE_PATH = ("backbone.momentum_teacher.", "disp_head.", "backbone.disp_head.")


def _l10(x, ref, lo):
    return torch.log10(x.float().clamp(min=lo) / ref)


def member_cond(b):
    """B1: [log10(A/1e-2), log10(Iy/1e-4), log10(Iz/1e-4), log10(J/1e-4), log10(E/2.05e11)]; truss I slots = 0."""
    Mt = b.member_index.shape[1]
    zt = b.member_A.new_zeros(Mt)
    ct = torch.stack([_l10(b.member_A, 1e-2, 1e-8), zt, zt, zt, _l10(b.member_E, 2.05e11, 1.0)], dim=-1)
    cb = torch.stack([_l10(b.beam_A, 1e-2, 1e-8), _l10(b.beam_Iy, 1e-4, 1e-12), _l10(b.beam_Iz, 1e-4, 1e-12),
                      _l10(b.beam_J, 1e-4, 1e-12), _l10(b.beam_E, 2.05e11, 1.0)], dim=-1)
    return ct, cb


class GNNForceY2R(nn.Module):
    """gnn_force.GNNForce + optional member conditioning (d_cond dims appended to the readout input)."""
    def __init__(self, d_hidden=256, n_layers=5, etype_emb=8, dropout=0.05, d_cond=0):
        super().__init__()
        self.d_cond = d_cond
        self.enc = nn.Sequential(nn.Linear(19, d_hidden), nn.SiLU(), nn.Linear(d_hidden, d_hidden))
        self.etype = nn.Embedding(8, etype_emb)
        self.convs = nn.ModuleList([EdgeCondConv(d_hidden, etype_emb) for _ in range(n_layers)])
        self.drop = nn.Dropout(dropout)
        mfeat = 2 * d_hidden + 4
        self.truss_mlp = nn.Sequential(nn.Linear(mfeat + 1 + d_cond, d_hidden), nn.SiLU(),
                                       nn.Dropout(dropout), nn.Linear(d_hidden, 1))
        self.beam_mlp = nn.Sequential(nn.Linear(mfeat + 1 + d_cond, d_hidden), nn.SiLU(),
                                      nn.Dropout(dropout), nn.Linear(d_hidden, 6))

    def _member_feat(self, h, pos, idx, area):
        u, v = idx[0].long(), idx[1].long()
        d = pos[v] - pos[u]
        L = d.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        return torch.cat([h[u], h[v], d / L, torch.log10(L),
                          torch.log10(area.float().clamp(min=1e-8)).unsqueeze(-1)], dim=-1)

    def forward_force(self, b):
        h = self.enc(_node_features(b))
        ei = b.edge_index.long()
        ei = torch.cat([ei, ei.flip(0)], dim=1)
        d = b.pos[ei[1]] - b.pos[ei[0]]
        egeom = torch.cat([d / 10.0, d.norm(dim=-1, keepdim=True) / 10.0], dim=-1)
        et = b.edge_type.long().clamp(0, 7)
        eemb = self.etype(torch.cat([et, et], dim=0))
        for conv in self.convs:
            h = self.drop(conv(h, ei, egeom, eemb))
        ct, cb = member_cond(b) if self.d_cond else (None, None)
        out = {}
        if b.member_index.shape[1] > 0:
            z = self._member_feat(h, b.pos, b.member_index, b.member_A)
            out["truss"] = self.truss_mlp(torch.cat([z, ct], -1) if self.d_cond else z).squeeze(-1)
        else:
            out["truss"] = b.pos.new_zeros(0)
        if b.beam_index.shape[1] > 0:
            z = self._member_feat(h, b.pos, b.beam_index, b.beam_A)
            out["beam"] = self.beam_mlp(torch.cat([z, cb], -1) if self.d_cond else z)
        else:
            out["beam"] = b.pos.new_zeros(0, 6)
        return out


def _forward_force_tf(self, b):
    """finetune_basic_force.forward_pred, plus member conditioning into the head."""
    phys = self.preprocess_physics_constitutive(b)
    gs = self.backbone.compute_graph_stats(b) if self.backbone.use_graph_cond else None
    pos_c = self.backbone.center_positions(b.pos, b.batch)
    nf = self.backbone.encoder(pos_c, phys, b.batch, graph_stats=gs)
    ct, cb = member_cond(b) if self.stress_head.d_cond else (None, None)
    return self.stress_head(nf, b.edge_index, b.edge_type, b.bc_mask, b.load_vec, pos_c,
                            b.member_index, b.member_A, b.beam_index, b.beam_A, cond_t=ct, cond_b=cb)


def attach_forward_force(model):
    model.forward_force = types.MethodType(_forward_force_tf, model)
    return model


def build_transformer(variant, device, rank=16, alpha=32.0, dropout=0.05, d_cond=D_COND, load_base=True):
    """Mirrors finetune_basic_force.main model construction (same call order), per variant."""
    model = build_constitutive_backbone(device, d_model=512, num_heads=8, num_blocks=8)
    if variant == "TS":
        for p in model.parameters():
            p.requires_grad = True
    elif variant == "TF":
        if load_base:
            ck = torch.load(B2_CKPT, map_location=device, weights_only=False)
            msg = model.load_state_dict(ck["model_state_dict"], strict=False)
            assert not msg.missing_keys and not msg.unexpected_keys
        for p in model.parameters():
            p.requires_grad = True
    elif variant in ("TL", "TE"):
        if load_base:
            ck = torch.load(B2_CKPT, map_location=device, weights_only=False)
            msg = model.load_state_dict(ck["model_state_dict"], strict=False)
            assert not msg.missing_keys and not msg.unexpected_keys
        freeze_all(model)
        inject_lora(model.backbone.encoder, ["qkv_proj", "out_proj"], r=rank, alpha=alpha, dropout=dropout)
        unfreeze_lora(model)
        if variant == "TE":
            n = 0
            for name, p in model.named_parameters():
                if name.startswith(TE_KEYS):
                    p.requires_grad = True; n += p.numel()
            assert n == 2 * (22 * 512 + 512), n
    else:
        raise ValueError(variant)
    model.stress_head = BasicForceHead(d_in=512, d_hidden=256, dropout=dropout, d_cond=d_cond)
    for p in model.stress_head.parameters():
        p.requires_grad = True
    for p in model.backbone.disp_head.parameters():
        p.requires_grad = False
    return attach_forward_force(model.to(device))


# ------------------------------------------------------------------ output forms (B2)
def targets(b, stat):
    if stat["output_form"] == "P":
        return b.member_N / stat["t_std"], b.beam_basic / stat["b_std"]
    EA_t = (b.member_E * b.member_A).clamp(min=1e3)
    t_truss = (b.member_N / EA_t - stat["t_mean"]) / stat["t_std"]
    t_beam = (b.beam_basic / beam_scales(b) - stat["b_mean"]) / stat["b_std"]
    return t_truss, t_beam


def invert(pred, b, stat):
    """Standardised network output -> physical (truss N, beam basic) tensors."""
    tN = pred["truss"] * stat["t_std"] + stat["t_mean"]
    bq = pred["beam"] * stat["b_std"] + stat["b_mean"]
    if stat["output_form"] == "P":
        return tN, bq
    return tN * (b.member_E * b.member_A).clamp(min=1e3), bq * beam_scales(b)


# ================================================================== addendum K (PREREG_Y2R_K; IMPLEMENTATION_NOTES_K)
# New classes only; nothing above this line was changed (G/TL/TE/TF/TS bitwise as before).
D_K = 7                     # GK edge stiffness features: 6 log10 stiffness ratios + truss flag


def _mlp(d_in, d_hid, d_out, n_lin=2, dropout=0.0):
    """n_lin Linear layers with SiLU (and optional dropout) between them."""
    layers, d = [], d_in
    for _ in range(n_lin - 1):
        layers += [nn.Linear(d, d_hid), nn.SiLU()] + ([nn.Dropout(dropout)] if dropout > 0 else [])
        d = d_hid
    layers.append(nn.Linear(d, d_out))
    return nn.Sequential(*layers)


def member_stiffness(b, log_ref):
    """GK (E1-E3): per member [log10(EA/L), log10(12EIy/L^3), log10(12EIz/L^3), log10(GJ/L), log10(EIy/L),
    log10(EIz/L)] minus log10 of the family reference, plus a truss flag; trusses: EA/L only, bending slots 0, flag 1.
    Rows ordered [trusses (member_index); beams (beam_index)]. L = node distance. Returns (Mt+Mb, 7) float32."""
    pos = b.pos.double()
    mi, bi = b.member_index.long(), b.beam_index.long()
    Lt = (pos[mi[1]] - pos[mi[0]]).norm(dim=-1).clamp(min=1e-6)
    Lb = (pos[bi[1]] - pos[bi[0]]).norm(dim=-1).clamp(min=1e-6)
    lr = log_ref.double()
    qt = b.member_E.double() * b.member_A.double() / Lt
    ft = torch.zeros(Lt.shape[0], D_K, dtype=torch.float64, device=pos.device)
    ft[:, 0] = torch.log10(qt.clamp(min=1e-30)) - lr[0]
    ft[:, 6] = 1.0
    E, G = b.beam_E.double(), b.beam_G.double()
    A, Iy, Iz, J = (getattr(b, k).double() for k in ("beam_A", "beam_Iy", "beam_Iz", "beam_J"))
    qb = torch.stack([E * A / Lb, 12 * E * Iy / Lb ** 3, 12 * E * Iz / Lb ** 3, G * J / Lb, E * Iy / Lb, E * Iz / Lb], -1)
    fb = torch.cat([torch.log10(qb.clamp(min=1e-30)) - lr, qb.new_zeros(qb.shape[0], 1)], -1)
    return torch.cat([ft, fb], 0).float()


def edge_to_member(ei, b):
    """Index into [trusses; beams] for every directed edge of ei (asserts every edge is a member, E4)."""
    n = b.pos.shape[0]
    mem = torch.cat([b.member_index.long(), b.beam_index.long()], 1)
    M = mem.shape[1]
    keys = torch.cat([mem[0] * n + mem[1], mem[1] * n + mem[0]])
    ids = torch.cat([torch.arange(M, device=mem.device)] * 2)
    sk, order = torch.sort(keys)
    q = ei[0].long() * n + ei[1].long()
    p = torch.searchsorted(sk, q).clamp(max=sk.shape[0] - 1)
    if not bool((sk[p] == q).all()):
        raise RuntimeError("GK: an edge of edge_index is not a member (E4)")
    return ids[order[p]]


class GNNForceK(GNNForceY2R):
    """Arm GK: GNNForceY2R (G) + per-member stiffness features (D_K) appended to the edge features of every
    message-passing layer, both edge directions. The family reference is a buffer (k_log_ref), saved in the checkpoint."""
    def __init__(self, d_hidden=256, n_layers=5, etype_emb=8, dropout=0.05, d_cond=0, k_ref=None):
        super().__init__(d_hidden=d_hidden, n_layers=n_layers, etype_emb=etype_emb, dropout=dropout, d_cond=d_cond)
        self.convs = nn.ModuleList([EdgeCondConv(d_hidden, etype_emb + D_K) for _ in range(n_layers)])
        ref = torch.zeros(6) if k_ref is None else torch.log10(torch.tensor(k_ref, dtype=torch.float64)).float()
        self.register_buffer("k_log_ref", ref)

    def forward_force(self, b):
        h = self.enc(_node_features(b))
        ei = b.edge_index.long()
        ei = torch.cat([ei, ei.flip(0)], dim=1)
        d = b.pos[ei[1]] - b.pos[ei[0]]
        egeom = torch.cat([d / 10.0, d.norm(dim=-1, keepdim=True) / 10.0], dim=-1)
        et = b.edge_type.long().clamp(0, 7)
        kfeat = member_stiffness(b, self.k_log_ref)[edge_to_member(ei, b)]
        eemb = torch.cat([self.etype(torch.cat([et, et], dim=0)), kfeat], dim=-1)
        for conv in self.convs:
            h = self.drop(conv(h, ei, egeom, eemb))
        ct, cb = member_cond(b) if self.d_cond else (None, None)
        out = {}
        if b.member_index.shape[1] > 0:
            z = self._member_feat(h, b.pos, b.member_index, b.member_A)
            out["truss"] = self.truss_mlp(torch.cat([z, ct], -1) if self.d_cond else z).squeeze(-1)
        else:
            out["truss"] = b.pos.new_zeros(0)
        if b.beam_index.shape[1] > 0:
            z = self._member_feat(h, b.pos, b.beam_index, b.beam_A)
            out["beam"] = self.beam_mlp(torch.cat([z, cb], -1) if self.d_cond else z)
        else:
            out["beam"] = b.pos.new_zeros(0, 6)
        return out


GD_NODE_IN = 12             # [pos (3, graph-centred), load (3), bc_mask_dof (6)]
GD_EDGE_IN = 9              # [L, ln(1+A), ln(1+Iy), ln(1+Iz), ln(1+J), direction (3), log10(E/2.05e11)]


def gd_raw_inputs(b):
    """GD raw inputs before the global z-score. Directed edges: [members fwd (trusses; beams); members rev]."""
    mi, bi = b.member_index.long(), b.beam_index.long()
    mem = torch.cat([mi, bi], 1)
    src = torch.cat([mem[0], mem[1]]); dst = torch.cat([mem[1], mem[0]])
    node = torch.cat([b.pos.float(), b.load_vec.float(), b.bc_mask_dof.float()], -1)
    d = b.pos[dst] - b.pos[src]
    L = d.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    zt = b.member_A.new_zeros(mi.shape[1])
    A = torch.cat([b.member_A.float(), b.beam_A.float()])
    Iy = torch.cat([zt, b.beam_Iy.float()]); Iz = torch.cat([zt, b.beam_Iz.float()]); J = torch.cat([zt, b.beam_J.float()])
    E = torch.cat([b.member_E.float(), b.beam_E.float()])
    sec = torch.stack([torch.log1p(A), torch.log1p(Iy), torch.log1p(Iz), torch.log1p(J),
                       torch.log10(E.clamp(min=1.0) / 2.05e11)], -1)
    sec = torch.cat([sec, sec], 0)
    edge = torch.cat([L, sec[:, :4], d / L, sec[:, 4:]], -1)
    return node, edge, src, dst


class GNNForceGD(nn.Module):
    """Arm GD: EEM-GNN of Peng et al. 2026 as specified in PREREG_Y2R_K (IMPLEMENTATION_NOTES_K F1-F9).
    Node/edge encoders -> n_blocks edge-centric blocks (h_ij <- M_edge(h_ij|h_i|h_j); m_i = sum_j h_ji;
    h_i <- M_node(h_i|m_i)) -> edge heads on [h_ij|h_ji|B1 cond] (truss 1, beam 6 outputs) and node head (6: y, theta,
    standardised) with the hard support mask on fixed translational DOFs. z-score statistics and the displacement RMS
    are buffers (set from the training split before training, saved in the checkpoint)."""
    def __init__(self, d_hidden=128, n_blocks=5, dropout=0.05, d_cond=0):
        super().__init__()
        self.d_cond = d_cond
        self.node_enc = _mlp(GD_NODE_IN, d_hidden, d_hidden, 2)
        self.edge_enc = _mlp(GD_EDGE_IN, d_hidden, d_hidden, 2)
        self.edge_mlps = nn.ModuleList([_mlp(3 * d_hidden, d_hidden, d_hidden, 2) for _ in range(n_blocks)])
        self.node_mlps = nn.ModuleList([_mlp(2 * d_hidden, d_hidden, d_hidden, 2) for _ in range(n_blocks)])
        self.truss_head = _mlp(2 * d_hidden + d_cond, d_hidden, 1, 3, dropout)
        self.beam_head = _mlp(2 * d_hidden + d_cond, d_hidden, 6, 3, dropout)
        self.node_head = _mlp(d_hidden, d_hidden, 6, 3, dropout)
        self.register_buffer("node_mu", torch.zeros(GD_NODE_IN)); self.register_buffer("node_sd", torch.ones(GD_NODE_IN))
        self.register_buffer("edge_mu", torch.zeros(GD_EDGE_IN)); self.register_buffer("edge_sd", torch.ones(GD_EDGE_IN))
        self.register_buffer("disp_rms", torch.ones(6))

    def set_stats(self, node_mu, node_sd, edge_mu, edge_sd, disp_rms):
        for k, v in (("node_mu", node_mu), ("node_sd", node_sd), ("edge_mu", edge_mu), ("edge_sd", edge_sd),
                     ("disp_rms", disp_rms)):
            getattr(self, k).copy_(torch.as_tensor(v, dtype=torch.float32))

    def disp_targets(self, b):
        return torch.cat([b.y.float(), b.theta.float()], -1) / self.disp_rms

    def forward_all(self, b):
        node, edge, src, dst = gd_raw_inputs(b)
        h = self.node_enc((node - self.node_mu) / self.node_sd)
        e = self.edge_enc((edge - self.edge_mu) / self.edge_sd)
        for me, mn in zip(self.edge_mlps, self.node_mlps):
            e = me(torch.cat([e, h[src], h[dst]], -1))
            m = h.new_zeros(h.shape).index_add_(0, dst, e)
            h = mn(torch.cat([h, m], -1))
        Mt, Mb = b.member_index.shape[1], b.beam_index.shape[1]
        M = Mt + Mb
        he = torch.cat([e[:M], e[M:]], -1)
        ct, cb = member_cond(b) if self.d_cond else (None, None)
        out = {}
        if Mt > 0:
            z = he[:Mt]
            out["truss"] = self.truss_head(torch.cat([z, ct], -1) if self.d_cond else z).squeeze(-1)
        else:
            out["truss"] = b.pos.new_zeros(0)
        if Mb > 0:
            z = he[Mt:M]
            out["beam"] = self.beam_head(torch.cat([z, cb], -1) if self.d_cond else z)
        else:
            out["beam"] = b.pos.new_zeros(0, 6)
        u = self.node_head(h)
        free = 1.0 - b.bc_mask_dof.float()[:, :3]
        out["node"] = torch.cat([u[:, :3] * free, u[:, 3:]], -1)
        return out

    def forward_force(self, b):
        o = self.forward_all(b)
        return {"truss": o["truss"], "beam": o["beam"]}


def gd_input_stats(records, make_ds, collate):
    """Global z-score statistics of GD inputs over the training records (all nodes / all directed edges), plus the
    per-component RMS of [y, theta] over all nodes (IMPLEMENTATION_NOTES_K F5, F7). float64 accumulation, CPU."""
    from torch_geometric.loader import DataLoader
    acc = {k: [0, 0.0, 0.0] for k in ("node", "edge")}; d2 = torch.zeros(6, dtype=torch.float64); nn_ = 0
    for b in DataLoader(make_ds(records), batch_size=64, shuffle=False, collate_fn=collate):
        node, edge, _, _ = gd_raw_inputs(b)
        for k, x in (("node", node), ("edge", edge)):
            x = x.double(); acc[k][0] += x.shape[0]; acc[k][1] = acc[k][1] + x.sum(0); acc[k][2] = acc[k][2] + (x ** 2).sum(0)
        dsp = torch.cat([b.y.double(), b.theta.double()], -1); d2 += (dsp ** 2).sum(0); nn_ += dsp.shape[0]
    st = {}
    for k in ("node", "edge"):
        n, s, s2 = acc[k]; mu = s / n; sd = (s2 / n - mu ** 2).clamp(min=0).sqrt()
        sd = torch.where(sd < 1e-12, torch.ones_like(sd), sd)
        st[k + "_mu"], st[k + "_sd"] = mu.float(), sd.float()
    rms = (d2 / nn_).sqrt(); rms = torch.where(rms < 1e-30, torch.ones_like(rms), rms)
    st["disp_rms"] = rms.float()
    return st
