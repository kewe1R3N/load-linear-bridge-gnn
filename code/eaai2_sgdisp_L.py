"""Displacement-supervised StructGNN control "SD" for EAAI v2 batch 2 (new file; baselines_pub_L.py / real_pub_L.py /
eaai_sg_L.py are NOT edited). Contrast to S-native (code/eaai2_train_L.py --model S --s_variant native), which predicts member
END FORCES directly with displacement only as an auxiliary target, SD is supervised on nodal displacements ONLY and obtains every
member force from the predicted displacement field with the exact element stiffness (models_L.element_forces ->
basic_from_local_torch), i.e. the displacement route of FE itself:

  network   = StructGNNPub encoder + shared GraphNetwork layer + pseudo nodes (unchanged, baselines_pub_L), but the force
              decoders are removed and the displacement decoder outputs 6 DOF per node (3 translations + 3 rotations;
              published: 2 lateral translations), max-abs normalised separately (s_y_disp translations, s_y_rot rotations)
  output    = u = [t * s_y_disp, r * s_y_rot] * free mask  ->  forces = element_forces(u) (float64)  -> same dict as every
              direct model {"truss", "beam"}, so validation / prediction / metrics need no change
  loss      = published L1 (sum over normalised entries with |y| > 1e-4, averaged over graphs) on the 6 DOF
  labels    = real_pub_L's native path (displacement of the training-sampled load by a sparse solve, b.uF (n, 6)); the rigid
              z-rotation removal of eaai_sg_L.remove_zrot is skipped when the mode is not admissible (ds2: every support set
              restrains it, K is non-singular, u is unique) -- the frozen native S path ASSERTS there (see CODE2_BATCH2_ADDITIONS)
  optimiser = real_pub_L's native optimiser (Adam, no schedule, no clipping), lr --pub_lr (default 5e-5 as published)

hidden 948 -> 3,680,590 parameters (S aligned / native at h 900: 3,669,169; L: 3,682,784).
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import baselines_pub_L as PUB
import models_L as L

SD_HIDDEN = 948


class StructGNNDisp(PUB.StructGNNPub):
    def __init__(self, hidden=SD_HIDDEN, dec_hidden=64, dropout_p=0.0, max_layers=64):
        super().__init__(hidden=hidden, dec_hidden=dec_hidden, dropout_p=dropout_p, max_layers=max_layers)
        del self.dec                                                     # no force decoders
        self.dec_disp = PUB._SGMLP(hidden, [dec_hidden], 6, act=True)    # 3 translations + 3 rotations
        self.register_buffer("s_y_rot", torch.ones(1))

    @torch.no_grad()
    def fit_norm_targets(self, items):
        mt = mr = 0.0
        for it in items:
            if hasattr(it, "uF"):
                mt = max(mt, float(it.uF[:, :3].abs().max())); mr = max(mr, float(it.uF[:, 3:].abs().max()))
        self.s_y_disp.fill_(mt if mt > 0 else 1.0); self.s_y_rot.fill_(mr if mr > 0 else 1.0)

    def forward_all(self, b):
        x, src, dst, e, r, gnode = self._features(b)
        n = b.pos.shape[0]
        h = self.encoder(x)
        n_layers = r["ns"].clamp(max=self.max_layers)
        for i in range(int(n_layers.max())):
            active = (n_layers[gnode] > i).unsqueeze(-1)
            hn = F.relu(self.conv(h, src, dst, e))
            hn = F.dropout(hn, p=self.dropout_p, training=self.training)
            h = torch.where(active, hn, h)
        un = self.dec_disp(h[:n])
        u = torch.cat([un[:, :3] * self.s_y_disp, un[:, 3:] * self.s_y_rot], -1).double() * L.free_mask(b, torch.float64)
        ef = L.element_forces(u, b)
        return {"truss": ef["truss_N"].float(), "beam": L.basic_from_local_torch(ef["beam_local"]).float(), "disp_n": un, "u": u}


def sd_loss(m, items, o, dev, thr=1e-4):
    """Published-style L1 on max-abs normalised nodal displacements (translations / rotations), |y| > thr, / n graphs."""
    U = torch.cat([it.uF for it in items]).to(dev).float()
    y = torch.cat([U[:, :3] / m.s_y_disp, U[:, 3:] / m.s_y_rot], -1); c = y.abs() > thr
    return (o["disp_n"][c] - y[c]).abs().sum() / len(items)


def remove_zrot_safe(orig):
    """eaai_sg_L.remove_zrot when the rigid z-rotation is admissible (v1 data), else u unchanged (K non-singular)."""
    def f(b, u):
        try:
            return orig(b, u)
        except AssertionError:
            return np.asarray(u, dtype=np.float64).reshape(-1)
    return f


def register_SD(hidden=SD_HIDDEN):
    """Make 'SD' known to eaai_common_L / eaai2_common_L (MODELS, build_model) in this process (direct route)."""
    import eaai_common_L as EC1
    import eaai2_common_L as EC
    EC.MODELS.setdefault("SD", dict(script="eaai2_sgdisp_train_L.py", args=[], arm="SG-native", superpose=False))
    prev = EC.build_model

    def build_model(model, g_moment="sqrt_rin", d=256):
        if model == "SD":
            return StructGNNDisp(hidden=hidden)
        return prev(model, g_moment, d)
    EC.build_model = build_model; EC1.build_model = build_model


if __name__ == "__main__":
    for h in (900, 940, 960, 980):
        print(h, PUB.n_params(StructGNNDisp(hidden=h)))
