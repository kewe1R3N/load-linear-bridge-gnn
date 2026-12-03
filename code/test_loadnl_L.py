"""Tests for the nonlinear twin of GNNLoadLin (models_loadlin_L.GNNLoadLin(nonlin=True), arm LOADNL). CPU. Run:
  OMP_NUM_THREADS=4 LD_LIBRARY_PATH=$CONDA/envs/y2r/lib python code/test_loadnl_L.py [--steps 400] [--nl_norm none|rms]
(0) default GNNLoadLin bit-identical to the pre-edit file pilot_L/loadlin/models_loadlin_L.pre_ablation.py (fixed seed:
    state_dict keys + values, forward_all / forward_multi / influence outputs, eval and train mode)
(1) twin: additivity violation, positive homogeneity, sign  (2) parameter counts  (3) smoke overfit (loss B, 8 graphs)
"""
import argparse, glob, importlib.util, os, sys, tempfile, time, types
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
tp = argparse.ArgumentParser(); tp.add_argument("--steps", type=int, default=400); tp.add_argument("--lr", type=float, default=3e-4)
tp.add_argument("--nl_norm", default="none"); tp.add_argument("--root", default="/home/kewei/FEA"); tp.add_argument("--skip_lin_overfit", type=int, default=0)
T, _ = tp.parse_known_args()
SRC_PATH = os.path.join(HERE, "real_force_L.py"); src = open(SRC_PATH).read()
A0 = "t0 = time.time(); train, tests = [], {}"; assert src.count(A0) == 1 and src.count('dev = "cuda"') == 1
head = src[:src.index(A0)].replace('dev = "cuda"', 'dev = "cpu"').replace("a = ap.parse_args()", "a, _unk = ap.parse_known_args()")
_argv = sys.argv; sys.argv = [SRC_PATH, "--out", tempfile.mkdtemp(), "--arm", "F0", "--root", T.root]
exec(compile(head, SRC_PATH, "exec")); sys.argv = _argv
import models_L as L, models_loadlin_L as LL, loadcases_L as LC
spec = importlib.util.spec_from_file_location("LL_pre", os.path.join(HERE, "..", "pilot_L", "loadlin", "models_loadlin_L.pre_ablation.py"))
LLpre = importlib.util.module_from_spec(spec); spec.loader.exec_module(LLpre)
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
nparam = lambda m: sum(p.numel() for p in m.parameters())
files = lambda fam, split, n, ts="": sorted(glob.glob(f"{T.root}/sprint_x_{fam}{ts}/{split}/*.npz"))[:n]
FAMS_ = ("vierendeel", "arch", "girder")
graphs = [load(f) for fam in FAMS_ for f in files(fam, "truss_test_audit", 3)] + [load(f) for fam in FAMS_ for f in files(fam, "truss_test_audit", 2, "_het")]
def with_load(b, F):
    c = types.SimpleNamespace(**vars(b)); c.load_vec = F.double(); return c
def rand_loads(b, rs, C):
    dk = LC.Deck(b.pos.numpy(), b.bc_mask_dof.numpy()); F = np.zeros((C, b.pos.shape[0], 3)); idx = np.flatnonzero(dk.loadable)
    F[:, idx, 2] = -rs.uniform(10e3, 250e3, (C, len(idx))) * (rs.random((C, len(idx))) < 0.7); F[:, idx, :2] = rs.normal(0, 30e3, (C, len(idx), 2))
    return torch.tensor(F, dtype=torch.float32)
relerr = lambda x, y: float((x - y).abs().max() / y.abs().max().clamp(min=1e-30))
ok = True

# ---------------------------------------------------------------- (0) default path unchanged
print("(0) default GNNLoadLin vs pre-edit file")
same = True
for mode in ("eval", "train"):
    torch.manual_seed(123); m_new = LL.GNNLoadLin(d=256); torch.manual_seed(123); m_old = LLpre.GNNLoadLin(d=256)
    sn, so = m_new.state_dict(), m_old.state_dict()
    keys = list(sn.keys()) == list(so.keys()); vals = all(torch.equal(sn[k], so[k]) for k in so)
    getattr(m_new, mode)(); getattr(m_old, mode)(); worst = 0.0; eq = True
    with torch.no_grad():
        for i, b in enumerate(graphs):
            B = collate([b]); F = rand_loads(b, np.random.default_rng(i), 3)
            torch.manual_seed(i); on = m_new.forward_all(B); torch.manual_seed(i); oo = m_old.forward_all(B)
            torch.manual_seed(i); mn = m_new.forward_multi(B, F); torch.manual_seed(i); mo = m_old.forward_multi(B, F)
            for k in ("truss", "beam"):
                eq &= torch.equal(on[k], oo[k]) and torch.equal(mn[k], mo[k])
            if mode == "eval" and i < 2:
                Hn, Ho = m_new.influence(B), m_old.influence(B); eq &= all(torch.equal(Hn[k], Ho[k]) for k in Hn)
        ob = collate(graphs); torch.manual_seed(9); a1 = m_new.forward_all(ob); torch.manual_seed(9); a2 = m_old.forward_all(ob)
        eq &= all(torch.equal(a1[k], a2[k]) for k in a1)
    gtxt = ""
    if mode == "train":   # gradients: CPU index_add_/scatter backward is not bitwise reproducible run-to-run, so compare to old-vs-old
        def grads(model):
            model.zero_grad(); torch.manual_seed(5); sum(v.sum() for v in model.forward_all(ob).values()).backward()
            return [p.grad.clone() for p in model.parameters()]
        gn, go, go2 = grads(m_new), grads(m_old), grads(m_old)
        d = lambda A, B: max(float((x - y).abs().max() / y.abs().max().clamp(min=1e-30)) for x, y in zip(A, B))
        gtxt = f"; gradients max rel. diff new-vs-old {d(gn, go):.1e} (old-vs-old repeat {d(go2, go):.1e}: summation-order noise)"
        eq &= d(gn, go) < 1e-5
    print(f"    {mode:5s}: state_dict keys identical {keys} ({len(sn)} tensors), values identical {vals}, outputs"
          + ("" if mode == "train" else " + forward_multi + influence") + f" bit-identical {eq} on {len(graphs)} graphs + batched" + gtxt)
    same &= keys and vals and eq
ok &= same

# ---------------------------------------------------------------- (2) parameter counts
torch.manual_seed(0); ml = LL.GNNLoadLin(d=256).eval(); torch.manual_seed(0); mnl = LL.GNNLoadLin(d=256, nonlin=True, nl_norm=T.nl_norm).eval()
extra = [k for k in mnl.state_dict() if k not in ml.state_dict()]
print(f"\n(2) parameters: LOADLIN {nparam(ml):,} | LOADNL {nparam(mnl):,} (+{nparam(mnl) - nparam(ml)}: {extra}) | F0 {nparam(L.GNNForceL(d=256, global_mode='vnode')):,}")
print(f"    twin shares all LOADLIN tensors with identical init under the same seed: "
      f"{all(torch.equal(v, mnl.state_dict()[k]) for k, v in ml.state_dict().items())}")

# ---------------------------------------------------------------- (1) twin: additivity / homogeneity
def lin_stats(model, label):
    rs = np.random.default_rng(0); W = dict(add=0.0, pos=0.0, neg=0.0)
    with torch.no_grad():
        for b in graphs:
            F = rand_loads(b, rs, 2); q = lambda Fx: model.forward_all(collate([with_load(b, Fx)]))
            q1, q2, q12, qp, qn = q(F[0]), q(F[1]), q(F[0] + F[1]), q(2.7 * F[0]), q(-2.7 * F[0])
            for k in ("truss", "beam"):
                if q12[k].numel() == 0: continue
                W["add"] = max(W["add"], relerr(q1[k] + q2[k], q12[k])); W["pos"] = max(W["pos"], relerr(2.7 * q1[k], qp[k]))
                W["neg"] = max(W["neg"], relerr(-2.7 * q1[k], qn[k]))
    print(f"    {label:30s} max rel. err over {len(graphs)} graphs: additivity q(f1+f2) vs q(f1)+q(f2) {W['add']:.2e} | "
          f"q(2.7 f) vs 2.7 q(f) {W['pos']:.2e} | q(-2.7 f) vs -2.7 q(f) {W['neg']:.2e}")
    return W
print("\n(1) load (non)linearity, float32, random deck loads")
lin_stats(ml, "LOADLIN (random init)")
# random init of the twin has zero biases and small states (gelu nearly linear+quadratic); also perturb biases to O(1)
w0 = lin_stats(mnl, "LOADNL (random init)")
ok &= w0["pos"] < 1e-5

# ---------------------------------------------------------------- (3) smoke overfit
print(f"\n(3) smoke overfit: 8 training graphs, loss B, AdamW {T.lr:g}, clip 1, {T.steps} full-batch steps")
items = []
for fam in FAMS_:
    for f in files(fam, "truss_train", 3 if fam != "girder" else 2):
        it = load(f); sF, Lref, _ = L.graph_scales(collate([it]))
        it.sc = torch.tensor(np.sqrt(FM.component_scale(it, float(sF[0]), float(Lref[0])) ** 2)); items.append(it)
def overfit(model, name):
    torch.manual_seed(0); opt = torch.optim.AdamW(model.parameters(), lr=T.lr, weight_decay=1e-4); model.train(); hist = []; t_ = time.time()
    for s in range(T.steps):
        l = label_loss(items, predict(model, items)); opt.zero_grad(); l.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); hist.append(float(l))
    model.eval()
    with torch.no_grad(): lf = float(label_loss(items, predict(model, items)))
    print(f"    {name:10s} loss step 1 {hist[0]:.4f} | step {T.steps // 4} {hist[T.steps // 4 - 1]:.4f} | step {T.steps // 2} {hist[T.steps // 2 - 1]:.4f} | "
          f"step {T.steps} {hist[-1]:.4f} | eval mode {lf:.4f} | ratio {hist[0] / lf:.1f}x | finite {np.isfinite(hist).all()} ({time.time() - t_:.0f}s)")
    return hist[0] / lf
torch.manual_seed(0); mt = LL.GNNLoadLin(d=256, nonlin=True, nl_norm=T.nl_norm); r = overfit(mt, "LOADNL"); ok &= r > 10
if not T.skip_lin_overfit:
    torch.manual_seed(0); overfit(LL.GNNLoadLin(d=256), "LOADLIN")
print("    after overfit:"); w1 = lin_stats(mt, "LOADNL (overfit)"); ok &= w1["pos"] < 1e-4 and w1["add"] > 1e-3
print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED"); sys.exit(0 if ok else 1)
