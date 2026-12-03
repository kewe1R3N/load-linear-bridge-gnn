"""Training entry of "Ns": the non-linear twin N with a SOFT superposition penalty (new file, written after the v2 freeze,
2026-11-26; exploratory control approved by the author the same day). No frozen file is edited: eaai2_train_L.Ctx.tf_force is
wrapped in-process so that one line of the patched training source gets an extra term; model class (GNNLoadLin nonlin=True),
data, sampler, v2 switches, loss B, optimiser, schedule, checkpoints, records and resume are those of eaai2_train_L --model N.

Penalty (label-free, every training step, same batch): the nodal load f of every structure in the batch is split into two
parts by a random node mask (each node to part a with probability 1/2): f = f_a + f_b. With q(.) the network output,
    r = q(f_a) + q(f_b) - q(f)
    pen = mean over the structures of the batch of SmoothL1(r / s, 0)       (s = the load-normalised component scale of loss B)
    loss = loss_B + lambda * pen
q(f) is the prediction already computed for loss B (gradients flow through all three terms); q(f_a), q(f_b) come from one
forward_multi call (structure stream once more, two load cases). N is positively homogeneous by construction, so additivity
is the only missing part of linearity. The exact constraint (L) corresponds to pen = 0 for every split.
Mask stream: numpy default_rng([seed, 991, epoch]) (re-created at every epoch start, so a resumed run continues the stream of
that epoch from its beginning; documented, not bit-reproducible across a mid-epoch resume).
Per-epoch mean of pen is appended to <out>/sp_epochs.jsonl.

  python code/eaai2_sp_train_L.py --sp_lambda 1.0 --model N --sampler R2 --profile ds2 --seed 0 --epochs 150 --lr 0.0003
         --root /home/kewei/FEA_ds2 --out eaai_v2/checkpoints_x/Ns<lambda>_R2_e150_lr0.0003_s0 --tag _eaai --resume
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
argv = sys.argv[1:]
assert argv[argv.index("--model") + 1] == "N", "wraps --model N only"
i = argv.index("--sp_lambda"); LAM = float(argv[i + 1]); del argv[i:i + 2]
out = argv[argv.index("--out") + 1]; SEED = int(argv[argv.index("--seed") + 1]) if "--seed" in argv else 0
assert "checkpoints_x" in os.path.abspath(out), "post-freeze runs go to eaai_v2/checkpoints_x/"

import numpy as np  # noqa: E402
import eaai2_common_L as EC  # noqa: E402
import eaai2_train_L as ET  # noqa: E402

ANCHOR = "            l = label_loss(items, preds)\n"
_tf = ET.Ctx.tf_force
_es = ET.Ctx.epoch_start
_ee = ET.Ctx.epoch_end


def tf_force(self, src):
    assert src.count(ANCHOR) == 1, "anchor changed in real_force2_L.py"
    return _tf(self, src.replace(ANCHOR, "            l = label_loss(items, preds) + _EA.sp_penalty(globals(), items, preds)\n"))


def epoch_start(self, ep):
    self._sp_rng = np.random.default_rng([SEED, 991, ep]); self._sp_sum = 0.0; self._sp_n = 0
    return _es(self, ep)


def epoch_end(self, g, ep, tot):
    if self._sp_n:
        with open(os.path.join(out, "sp_epochs.jsonl"), "a") as f: f.write(json.dumps(dict(epoch=ep + 1, pen_mean=self._sp_sum / self._sp_n, sp_lambda=LAM)) + "\n")
    return _ee(self, g, ep, tot)


def sp_penalty(self, g, items, preds):
    torch, dev, m = g["torch"], g["dev"], g["m"]
    if not m.training: return 0.0
    B = g["collate"](items); f = B.load_vec.float()[:, :3]
    mask = torch.tensor(self._sp_rng.random(f.shape[0]) < 0.5, device=f.device).unsqueeze(-1)
    o = m.forward_multi(B, torch.stack([f * mask, f * (~mask)])); st, sb = o["truss"].sum(0).double(), o["beam"].sum(0).double()
    pen, t0, b0 = 0.0, 0, 0
    for it, (tN, qb) in zip(items, preds):
        mt, mb = it.member_index.shape[1], it.beam_index.shape[1]; s = it.sc.to(dev)
        r = torch.cat([st[t0:t0 + mt], sb[b0:b0 + mb].reshape(-1)]) - torch.cat([tN, qb.reshape(-1)]); t0 += mt; b0 += mb
        pen = pen + torch.nn.functional.smooth_l1_loss(r / s, torch.zeros_like(r))
    pen = pen / len(items); self._sp_sum += float(pen); self._sp_n += 1
    return LAM * pen


ET.Ctx.tf_force, ET.Ctx.epoch_start, ET.Ctx.epoch_end, ET.Ctx.sp_penalty = tf_force, epoch_start, epoch_end, sp_penalty
CODE = ("eaai2_sp_train_L.py", "models_loadlin_L.py")
HASH = {f_: EC.sha256_file(os.path.join(HERE, f_)) for f_ in CODE}
_upd = EC.update_record


def _update_record(path, attempt):
    attempt.update(sp_lambda=LAM, sp_code_sha256=HASH, post_freeze=True)
    return _upd(path, attempt)


EC.update_record = _update_record
os.makedirs(out, exist_ok=True)
json.dump(dict(model="N + soft superposition penalty", sp_lambda=LAM, entry="code/eaai2_train_L.py --model N", argv=argv, code_sha256=HASH, post_freeze=True),
          open(os.path.join(out, "sp_meta.json"), "w"), indent=1)
sys.argv = [os.path.join(HERE, "eaai2_train_L.py")] + argv
ET.main()
