"""Training / evaluation of the published-method baselines (StructGNN, MMPN approximation) next to F0, on identical data
and with the identical metric. The data loading, --aug, test-set construction, `predict`, `util`, loss B and the
evaluation / output format are NOT re-implemented: they are executed verbatim from real_force_L.py (the source is split
at fixed anchors; the only textual change is parse_args -> parse_known_args so that the extra options below pass).

  --model F0   --variant aligned     F0 itself (L.GNNForceL(d, vnode), loss B); with --init and --epochs 0: evaluation only
  --model SG   --variant native      StructGNN: published L1 loss on max-abs-normalised per-end outputs (+ shear, nodal
                                     displacement as auxiliary targets), Adam lr 5e-5, no schedule, no clipping
  --model SG   --variant aligned     StructGNN architecture, loss B, AdamW 1e-3 / wd 1e-4 / cosine / clip 1.0 as F0
  --model MMPN --variant native      MMPN approximation: displacement MSE + force MSE + equilibrium residual (approximate)
  --model MMPN --variant aligned     MMPN approximation, loss B, F0's optimiser
Arm label in the output lines / file names: PUB-F0, SG-native, SG-aligned, MMPN-native, MMPN-aligned.
"""
import argparse, os, sys, time
import numpy as np, scipy.sparse.linalg as spla, torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import baselines_pub_L as PUB

pp = argparse.ArgumentParser(add_help=False)
pp.add_argument("--model", required=True, choices=["F0", "SG", "MMPN"])
pp.add_argument("--variant", default="aligned", choices=["native", "aligned"])
pp.add_argument("--batch", type=int, default=16)
pp.add_argument("--pub_lr", type=float, default=None, help="native-variant learning rate (default: SG 5e-5, MMPN = --lr)")
pp.add_argument("--sg_hidden", type=int, default=256, help="StructGNN hidden width (published 256)")
pp.add_argument("--mmpn_d", type=int, default=256); pp.add_argument("--mmpn_layers", type=int, default=6)
pp.add_argument("--mmpn_C", type=int, default=4); pp.add_argument("--w_eq", type=float, default=1.0)
pp.add_argument("--max_steps", type=int, default=0, help="> 0: stop each epoch after this many batches (smoke tests)")
P, _ = pp.parse_known_args()
if "--arm" in sys.argv:
    sys.exit("--arm is fixed to F0 for the shared part; use --model / --variant")
sys.argv += ["--arm", "F0"]                    # shared part: EN = False (no projection), LAB = True (FE labels)

SRC_PATH = os.path.join(HERE, "real_force_L.py")
src = open(SRC_PATH).read()
A0 = "t0 = time.time(); train, tests = [], {}"
A1 = 'm = L.GNNForceL(d=a.d, global_mode="vnode").to(dev)'
A2 = "res = {}"
assert src.count(A0) == 1 and src.count(A1) == 1 and src.count(A2) == 1 and src.count("a = ap.parse_args()") == 1
i0, i1, i2 = src.index(A0), src.index(A1), src.index(A2)
head = src[:i0].replace("a = ap.parse_args()", "a, _unknown = ap.parse_known_args()")
load_part, eval_part = src[i0:i1], src[i2:]

exec(compile(head, SRC_PATH, "exec"))           # argparse, load, fe, collate, util, predict, resample_fe, label_loss, ...
NAME = "PUB-F0" if P.model == "F0" else f"{P.model}-{P.variant}"
NEED_U = P.variant == "native" and P.model in ("SG", "MMPN")

if NEED_U:                                      # same solve as fe(); additionally keeps the displacement (native targets)
    _fe_shared = fe

    def fe(b):
        fr = BL.free_dofs(b); K = BL.assemble(b)[fr][:, fr]
        u = np.zeros(6 * b.pos.shape[0]); u[fr] = spla.spsolve(K.tocsc(), BL.load_vector(b)[fr])
        b.uF = torch.tensor(u.reshape(-1, 6))
        ef = L.element_forces(torch.tensor(u.reshape(-1, 6)), b)
        return ef["truss_N"].double().reshape(-1), L.basic_from_local_torch(ef["beam_local"]).double()

exec(compile(load_part, SRC_PATH, "exec"))      # train (with --aug copies), tests -- verbatim

if NEED_U:
    t_u = time.time(); dmax = 0.0
    for j, it in enumerate(train):
        if not hasattr(it, "uF"):
            tN_, qb_ = fe(it)
            if j < 50:
                ref = max(float(it.qb.abs().max()), 1.0)
                dmax = max(dmax, float((qb_ - it.qb).abs().max()) / ref, float((tN_ - it.tN).abs().max()) / ref if it.tN.numel() else 0.0)
    print(f"displacement labels for {len(train)} training graphs ({time.time() - t_u:.0f}s); max |FE(file) - FE(solve)| / max|q| "
          f"on first 50 originals {dmax:.2e}", flush=True)

# ------------------------------------------------------------------ model
if P.model == "F0":
    m = L.GNNForceL(d=a.d, global_mode="vnode").to(dev)
elif P.model == "SG":
    m = PUB.StructGNNPub(hidden=P.sg_hidden).to(dev)
else:
    m = PUB.MMPNApprox(d=P.mmpn_d, n_layers=P.mmpn_layers, C=P.mmpn_C).to(dev)
if a.init:
    m.load_state_dict(torch.load(a.init, map_location=dev)); print("init from", a.init, flush=True)
elif P.model == "SG":
    t_n = time.time()
    m.fit_norm(collate(train[k:k + 64]) for k in range(0, len(train), 64)); m.fit_norm_targets(train)
    print(f"StructGNN max-abs normalisers fitted on the training set ({time.time() - t_n:.0f}s):",
          {k[2:]: round(float(v), 6) for k, v in m.state_dict().items() if k.startswith("s_")}, flush=True)
f0_ref = PUB.n_params(L.GNNForceL(d=256, global_mode="vnode"))
print(f"{NAME}: {PUB.n_params(m)} parameters (F0 at d=256: {f0_ref}; ratio {PUB.n_params(m) / f0_ref:.3f})", flush=True)

# ------------------------------------------------------------------ training
native = P.variant == "native" and P.model != "F0"
if a.epochs > 0:
    if native and P.model == "SG":
        opt = torch.optim.Adam(m.parameters(), lr=P.pub_lr or 5e-5); sched = None; clip = None
    else:
        opt = torch.optim.AdamW(m.parameters(), lr=(P.pub_lr or a.lr) if native else a.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs); clip = 1.0
    t1 = time.time(); Bsz = P.batch
    for ep in range(a.epochs):
        m.train(); rs = np.random.default_rng(ep + 1000 * a.seed + 7); perm = rs.permutation(len(train)); tot = 0.0; nb_ = 0
        for k in range(0, len(train), Bsz):
            items = [train[j] for j in perm[k:k + Bsz]]
            if not native:
                l = label_loss(items, predict(m, items))
            elif P.model == "SG":
                l = PUB.sg_native_loss(m, items, m.forward_all(collate(items)), dev)
            else:
                l = PUB.mmpn_native_loss(m, items, m.forward_all(collate(items)), dev, P.w_eq)
            opt.zero_grad(); l.backward()
            if clip: torch.nn.utils.clip_grad_norm_(m.parameters(), clip)
            opt.step(); tot += float(l); nb_ += 1
            if P.max_steps and nb_ >= P.max_steps: break
        if sched: sched.step()
        if ep % 5 == 4 or ep == 0 or a.epochs <= 5:
            print(f"ep {ep + 1} loss {tot / nb_:.6f} ({time.time() - t1:.0f}s, {(time.time() - t1) / (ep + 1):.1f}s/epoch, {nb_} batches)", flush=True)
    m.eval(); torch.save(m.state_dict(), os.path.join(a.out, f"model_{NAME}{a.train}{a.tag}_seed{a.seed}.pt")); print("model saved; evaluating", flush=True)
m.eval()

# ------------------------------------------------------------------ evaluation (verbatim)
a.arm = NAME
exec(compile(eval_part, SRC_PATH, "exec"))
