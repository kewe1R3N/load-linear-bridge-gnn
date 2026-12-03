"""Tests for models_ngo_L.GNNGreenNGO (CPU). Run from the y2r root:
  OMP_NUM_THREADS=4 LD_LIBRARY_PATH=$CONDA/envs/y2r/lib python code/test_ngo_L.py [--steps 400] [--lr 3e-4]
        [--only overfit --cfg '{"r": 128, "a_hid": 8}' --name r128]      (one overfit run of one configuration)
Data loading, collate, predict and loss B are taken verbatim from real_force_L.py (head executed with dev = "cpu", --arm F0),
exactly as test_loadlin_L.py does, and the 8 overfit graphs are the same (3 vierendeel, 3 arch, 2 girder truss_train, homog).
(1) exact load linearity (additivity, sign/scale, forward_multi, influence, batching) for direct / spline / disp variants
(2) parameter counts  (3) CPU timings 1 case / 40 cases on one structure  (4) smoke overfit, loss B, 8 graphs
"""
import argparse, glob, json, os, sys, tempfile, time, types
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
tp = argparse.ArgumentParser(); tp.add_argument("--steps", type=int, default=400); tp.add_argument("--lr", type=float, default=3e-4)
tp.add_argument("--n_lin", type=int, default=3); tp.add_argument("--root", default="/home/kewei/FEA")
tp.add_argument("--only", default="", choices=["", "overfit"]); tp.add_argument("--cfg", default="{}"); tp.add_argument("--name", default="NGO")
tp.add_argument("--ref", default="", choices=["", "loadlin", "f0"], help="--only overfit: run a reference model instead of NGO")
T, _ = tp.parse_known_args()

SRC_PATH = os.path.join(HERE, "real_force_L.py"); src = open(SRC_PATH).read()
A0 = "t0 = time.time(); train, tests = [], {}"; assert src.count(A0) == 1 and src.count('dev = "cuda"') == 1
head = src[:src.index(A0)].replace('dev = "cuda"', 'dev = "cpu"').replace("a = ap.parse_args()", "a, _unk = ap.parse_known_args()")
_argv = sys.argv; sys.argv = [SRC_PATH, "--out", tempfile.mkdtemp(), "--arm", "F0", "--root", T.root]
exec(compile(head, SRC_PATH, "exec")); sys.argv = _argv
import models_L as L, models_ngo_L as NG, models_loadlin_L as LL, loadcases_L as LC
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
nparam = lambda m: sum(p.numel() for p in m.parameters())
FAMS_ = ("vierendeel", "arch", "girder")


def files(fam, split, n, ts=""):
    return sorted(glob.glob(f"{T.root}/sprint_x_{fam}{ts}/{split}/*.npz"))[:n]


def rand_deck_loads(b, rs, C):
    dk = LC.Deck(b.pos.numpy(), b.bc_mask_dof.numpy()); F = np.zeros((C, b.pos.shape[0], 3)); idx = np.flatnonzero(dk.loadable)
    F[:, idx, 2] = -rs.uniform(10e3, 250e3, (C, len(idx))) * (rs.random((C, len(idx))) < 0.7)
    F[:, idx, :2] = rs.normal(0, 30e3, (C, len(idx), 2))
    return torch.tensor(F, dtype=torch.float32)


def relerr(x, y):
    return float((x - y).abs().max() / y.abs().max().clamp(min=1e-30))


def with_load(b, F):
    c = types.SimpleNamespace(**vars(b)); c.load_vec = F.double(); return c


# ------------------------------------------------------------------ (4) overfit (shared by both modes)
def overfit_items():
    items = []
    for fam in FAMS_:
        for f in files(fam, "truss_train", 3 if fam != "girder" else 2):
            it = load(f); sF, Lref, _ = L.graph_scales(collate([it]))
            it.sc = torch.tensor(np.sqrt(FM.component_scale(it, float(sF[0]), float(Lref[0])) ** 2)); items.append(it)
    return items


def overfit(model, name, items):
    torch.manual_seed(0); opt = torch.optim.AdamW(model.parameters(), lr=T.lr, weight_decay=1e-4); model.train(); hist = []; t_ = time.time()
    for s in range(T.steps):
        l = label_loss(items, predict(model, items)); opt.zero_grad(); l.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); hist.append(float(l))
    model.eval()
    with torch.no_grad(): lf = float(label_loss(items, predict(model, items)))
    r = dict(name=name, params=nparam(model), lr=T.lr, steps=T.steps, l1=hist[0], l_q=hist[T.steps // 4 - 1], l_h=hist[T.steps // 2 - 1], l_end=hist[-1], l_eval=lf,
             ratio=hist[0] / lf, sec=time.time() - t_)
    print(f"    {name:16s} {r['params']:,} params | loss step 1 {r['l1']:.4f} | step {T.steps // 4} {r['l_q']:.4f} | step {T.steps // 2} {r['l_h']:.4f} | "
          f"step {T.steps} {r['l_end']:.4f} | eval mode {lf:.4f} | ratio {r['ratio']:.1f}x ({r['sec']:.0f}s)", flush=True)
    return r


if T.only == "overfit":
    cfg = json.loads(T.cfg); torch.manual_seed(0)
    m = LL.GNNLoadLin(d=256) if T.ref == "loadlin" else (L.GNNForceL(d=256, global_mode="vnode") if T.ref == "f0" else NG.GNNGreenNGO(d=256, **cfg))
    r = overfit(m, T.name, overfit_items()); r["cfg"] = cfg; print("JSON " + json.dumps(r)); sys.exit(0)

test_graphs = [(fam, load(f)) for fam in FAMS_ for f in files(fam, "truss_test_audit", T.n_lin)]
test_graphs += [(fam + "_het", load(f)) for fam in FAMS_ for f in files(fam, "truss_test_audit", 2, "_het")]
ok = True
VARIANTS = {"direct (default)": dict(), "direct spline-psi": dict(psi="spline", a_hid=8), "disp symmetric": dict(out="disp"), "direct A=I (NGF)": dict(A_mode="none")}

# ------------------------------------------------------------------ (2) parameters
print("\n(2) parameters")
n_f0 = nparam(L.GNNForceL(d=256, global_mode="vnode")); n_ll = nparam(LL.GNNLoadLin(d=256))
print(f"    GNNForceL F0 {n_f0:,} | GNNLoadLin {n_ll:,}")
for k, cfg in VARIANTS.items():
    mm = NG.GNNGreenNGO(d=256, **cfg)
    print(f"    NGO {k:18s} {nparam(mm):,}  (ratio to F0 {nparam(mm) / n_f0:.4f}; operator heads {nparam(mm) - 3118144:,})")
m = NG.GNNGreenNGO(d=256); ok &= abs(nparam(m) / n_f0 - 1) < 0.05


# ------------------------------------------------------------------ (1) linearity
def lin_check(model, label, tol):
    rs = np.random.default_rng(0); w = dict(add=0.0, neg=0.0, multi=0.0, infl=0.0, batch=0.0)
    for fam, b in test_graphs:
        B = collate([b]); F = rand_deck_loads(b, rs, 2); a_ = -2.7
        with torch.no_grad():
            q = lambda Fx: model.forward_all(collate([with_load(b, Fx)]))
            q1, q2, q12, qa = q(F[0]), q(F[1]), q(F[0] + F[1]), q(a_ * F[0])
            qm = model.forward_multi(B, torch.stack([F[0], F[1], F[0] + F[1]])); H = model.influence(B)
            for k in ("truss", "beam"):
                if q12[k].numel() == 0: continue
                w["add"] = max(w["add"], relerr(q1[k] + q2[k], q12[k])); w["neg"] = max(w["neg"], relerr(a_ * q1[k], qa[k]))
                w["multi"] = max(w["multi"], relerr(qm[k][0], q1[k]), relerr(qm[k][2], q12[k]))
                w["infl"] = max(w["infl"], relerr(torch.einsum("...na,na->...", H[k].double(), F[0].double()).float(), q1[k]))
    with torch.no_grad():
        items = [b for _, b in test_graphs[:6]]; ob = model.forward_all(collate(items)); t0_ = b0_ = 0
        for it in items:
            oi = model.forward_all(collate([it])); mt, mb = it.member_index.shape[1], it.beam_index.shape[1]
            if mt: w["batch"] = max(w["batch"], relerr(ob["truss"][t0_:t0_ + mt], oi["truss"]))
            w["batch"] = max(w["batch"], relerr(ob["beam"][b0_:b0_ + mb], oi["beam"])); t0_ += mt; b0_ += mb
    print(f"    {label:28s} max rel. error over {len(test_graphs)} graphs: additivity {w['add']:.2e} | q(-2.7 f) vs -2.7 q(f) {w['neg']:.2e}"
          f" | forward_multi {w['multi']:.2e} | H f {w['infl']:.2e} | batched vs single {w['batch']:.2e}", flush=True)
    return w["add"] <= tol and w["neg"] <= tol and w["multi"] <= tol and w["batch"] <= tol


print("\n(1) load linearity (float32, random loads on deck nodes: vertical + horizontal, 70% of deck nodes loaded); random init,"
      " system-net last layer randomised so A(G) is not just A0")
for k, cfg in VARIANTS.items():
    torch.manual_seed(1); mm = NG.GNNGreenNGO(d=256, **cfg).eval()
    if hasattr(mm, "sys"): torch.nn.init.normal_(mm.sys[-1].weight, std=0.05)
    ok &= lin_check(mm, "NGO " + k, 1e-5)

# ------------------------------------------------------------------ (3) timing
print(f"\n(3) CPU timings, torch threads {torch.get_num_threads()} (median of 5)")
def tmed(fn, n=5):
    fn(); ts = []
    for _ in range(n):
        t_ = time.perf_counter(); fn(); ts.append(time.perf_counter() - t_)
    return float(np.median(ts))
b = test_graphs[0][1]; B = collate([b]); F40 = rand_deck_loads(b, np.random.default_rng(1), 40)
ll = LL.GNNLoadLin(d=256).eval(); m = NG.GNNGreenNGO(d=256).eval(); md = NG.GNNGreenNGO(d=256, out="disp").eval()
with torch.no_grad():
    S = m.structure(B)
    t = dict(ngo1=tmed(lambda: m.forward_all(B)), ngo40=tmed(lambda: m.forward_multi(B, F40)), ngo_struct=tmed(lambda: m.structure(B)),
             ngo_loads40=tmed(lambda: m.loads(S, F40)), ngo_infl=tmed(lambda: m.influence(B), 3),
             disp1=tmed(lambda: md.forward_all(B)), disp40=tmed(lambda: md.forward_multi(B, F40), 3),
             ll1=tmed(lambda: ll.forward_all(B)), ll40=tmed(lambda: ll.forward_multi(B, F40)))
print(f"    graph: {test_graphs[0][0]}, {b.pos.shape[0]} nodes, {b.member_index.shape[1]} trusses, {b.beam_index.shape[1]} beams")
print(f"    NGO direct : 1 case {1e3 * t['ngo1']:.1f} ms | 40 cases forward_multi {1e3 * t['ngo40']:.1f} ms (structure {1e3 * t['ngo_struct']:.1f} ms + "
      f"load action x40 {1e3 * t['ngo_loads40']:.2f} ms) | influence {1e3 * t['ngo_infl']:.1f} ms")
print(f"    NGO disp   : 1 case {1e3 * t['disp1']:.1f} ms | 40 cases {1e3 * t['disp40']:.1f} ms (exact recovery per case, float64)")
print(f"    GNNLoadLin : 1 case {1e3 * t['ll1']:.1f} ms | 40 cases forward_multi {1e3 * t['ll40']:.1f} ms")

# ------------------------------------------------------------------ (4) overfit (default config + references)
print(f"\n(4) smoke overfit: 8 training graphs, loss B (label_loss of real_force_L), AdamW {T.lr:g}, clip 1, {T.steps} full-batch steps")
items = overfit_items(); torch.manual_seed(0); mt = NG.GNNGreenNGO(d=256)
r4 = overfit(mt, "NGO default", items); ok &= r4["ratio"] > 5
print("    linearity after training:"); ok &= lin_check(mt, "NGO default (overfit)", 1e-5)
print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
sys.exit(0 if ok else 1)
