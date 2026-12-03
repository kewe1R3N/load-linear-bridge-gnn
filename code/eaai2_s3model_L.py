"""Batch-3 StructGNN tuning variants "S3" (new file; baselines_pub_L.py is NOT edited; the class below subclasses
baselines_pub_L.StructGNNPub and keeps its encoder, shared layer, pseudo nodes, decoders and parameter names).

Diagnosis (pilot_L/code3/CODE3_BATCH3_NOTES.md section E): the aligned S normalises the nodal load inputs and the member-end
outputs by ONE max-abs constant each over the whole training set (published StructGNN normalisation). On ds2 the typical case's
largest bending moment is ~0.5 % of that constant and its largest nodal load ~1.5 %, the model is not homogeneous in the load,
and the trained S predicts almost no bending moment (gain 0.05, correlation 0.34 on development sweeps). Options here:

  scale_io (default True)  per-graph load scaling exactly as models F / L / T (models_L.graph_scales): node and pseudo-node
                           (slice resultant) loads divided by the graph's s_F (largest nodal load), member outputs multiplied by
                           s_F (N, Vy, Vz) and s_F L_ref (T, My, Mz); the max-abs constants are then fitted on these
                           load-normalised quantities (same fit_norm / fit_norm_targets calls). The network becomes degree-1
                           homogeneous in the load (like F). No new parameters (3,669,169 at hidden 900).
  resid_ln (default False) the shared layer is applied as h <- LayerNorm(h + relu(conv(h))) instead of h <- relu(conv(h))
                           (one LayerNorm shared by all applications, +2 x hidden parameters). Targets the depth of the
                           recurrent layer (layer_num = number of slices: median 12, max 31 on ds2).
"""
import types
import torch
import torch.nn as nn
import torch.nn.functional as F
import baselines_pub_L as PUB
import models_L as L

S3_DEFAULT = dict(hidden=900, scale_io=True, resid_ln=False)
_ForceOuts = ("N", "Vy", "Vz")


def _scales(b):
    sF, Lref, _ = L.graph_scales(b)
    return sF.float(), Lref.float()


class StructGNNS3(PUB.StructGNNPub):
    def __init__(self, hidden=900, scale_io=True, resid_ln=False, dec_hidden=64, dropout_p=0.0, max_layers=64):
        super().__init__(hidden=hidden, dec_hidden=dec_hidden, dropout_p=dropout_p, max_layers=max_layers)
        self.scale_io, self.resid_ln = bool(scale_io), bool(resid_ln)
        if self.resid_ln: self.ln = nn.LayerNorm(hidden)

    def _raw(self, b):
        r = super()._raw(b)
        if self.scale_io:
            sF, _ = _scales(b)
            r["load"] = r["load"] / sF[b.batch].unsqueeze(-1)
            pf = r["pf"].clone(); pf[:, 4:] = pf[:, 4:] / sF[r["pg"]].unsqueeze(-1); r["pf"] = pf
        return r

    @torch.no_grad()
    def fit_norm_targets(self, items):
        if not self.scale_io: return super().fit_norm_targets(items)
        mx = {k: 0.0 for k in ("y_disp",) + PUB.SG_END}
        for it in items:
            t = PUB.sg_end_targets(it); n = it.pos.shape[0]
            g = types.SimpleNamespace(batch=torch.zeros(n, dtype=torch.long), load_vec=it.load_vec, pos=it.pos, member_index=it.member_index,
                                      beam_index=it.beam_index, member_E=it.member_E, member_A=it.member_A, beam_E=it.beam_E, beam_A=it.beam_A)
            sF, Lref = (float(x[0]) for x in _scales(g))
            for k in PUB.SG_END:
                if t[k].numel(): mx[k] = max(mx[k], float(t[k].abs().max()) / (sF if k in _ForceOuts else sF * Lref))
        for k, v in mx.items():
            getattr(self, "s_" + k).fill_(v if v > 0 else 1.0)

    def forward_all(self, b):
        """baselines_pub_L.StructGNNPub.forward_all with the two options (identical when both are off)."""
        x, src, dst, e, r, gnode = self._features(b)
        n = b.pos.shape[0]
        h = self.encoder(x)
        n_layers = r["ns"].clamp(max=self.max_layers)
        for i in range(int(n_layers.max())):
            active = (n_layers[gnode] > i).unsqueeze(-1)
            hn = F.relu(self.conv(h, src, dst, e))
            hn = F.dropout(hn, p=self.dropout_p, training=self.training)
            if self.resid_ln: hn = self.ln(h + hn)
            h = torch.where(active, hn, h)
        hm = h[:n]
        mem = r["mem"]; Mt = b.member_index.shape[1]
        d = (b.pos[mem[1]] - b.pos[mem[0]]).float(); u_dir = d / d.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        ib = r["is_beam"].unsqueeze(-1)
        zi = torch.cat([hm[mem[0]], u_dir, ib], -1); zj = torch.cat([hm[mem[1]], -u_dir, ib], -1)
        oi = {k: self.dec[k](zi).squeeze(-1) for k in PUB.SG_END}; oj = {k: self.dec[k](zj).squeeze(-1) for k in PUB.SG_END}
        s = {k: getattr(self, "s_" + k) for k in PUB.SG_END}
        if self.scale_io:
            sF, Lref = _scales(b); gm = L.graph_of_members(b); fF = sF[gm]; fM = (sF * Lref)[gm]
        else:
            fF = fM = torch.ones(mem.shape[1], device=b.pos.device)
        Nm = 0.5 * (oi["N"] + oj["N"]) * s["N"] * fF
        fMb = fM[Mt:]
        beam = torch.stack([Nm[Mt:], 0.5 * (oi["T"] + oj["T"])[Mt:] * s["T"] * fMb, oi["My"][Mt:] * s["My"] * fMb, oj["My"][Mt:] * s["My"] * fMb,
                            oi["Mz"][Mt:] * s["Mz"] * fMb, oj["Mz"][Mt:] * s["Mz"] * fMb], -1)
        return {"truss": Nm[:Mt], "beam": beam, "end_i": oi, "end_j": oj, "disp_n": self.dec_disp(hm)}


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def register_S3(hp=None):
    """Make 'S3' known to eaai_common_L / eaai2_common_L (MODELS, build_model) in this process (direct route)."""
    import eaai_common_L as EC1
    import eaai2_common_L as EC
    EC.MODELS.setdefault("S3", dict(script="eaai2_s3_train_L.py", args=[], arm="SG-aligned", superpose=False))
    hp = dict(S3_DEFAULT, **(hp or {}))
    prev = EC.build_model

    def build_model(model, g_moment="sqrt_rin", d=256):
        if model == "S3":
            return StructGNNS3(**hp)
        return prev(model, g_moment, d)
    EC.build_model = build_model; EC1.build_model = build_model
    return hp
