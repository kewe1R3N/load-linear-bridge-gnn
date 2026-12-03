"""Tests for models_loadlin_L.GNNLoadLin (CPU). Run:
  OMP_NUM_THREADS=4 LD_LIBRARY_PATH=$CONDA/envs/y2r/lib python code/test_loadlin_L.py [--steps 300] [--f0 CKPT]
Data loading, collate, predict and loss B are taken verbatim from real_force_L.py (head executed with dev = "cpu", --arm F0).
(1) exact load linearity  (2) parameter count  (3) timings  (4) smoke overfit  (5) receptive field / diameter
(6) rotation (37 deg about the vertical z axis) check of the EXISTING F0 model (trained checkpoint), reported only.
"""
import argparse, glob, os, sys, tempfile, time, types
import numpy as np, torch
import scipy.sparse as sp, scipy.sparse.csgraph as csg

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
tp = argparse.ArgumentParser(); tp.add_argument("--steps", type=int, default=300); tp.add_argument("--n_lin", type=int, default=5); tp.add_argument("--lr", type=float, default=3e-4)
tp.add_argument("--f0", default=os.path.join(HERE, "..", "pilot_L", "real_big", "model_F0_het_d256_aug3_e150_seed0.pt"))
tp.add_argument("--root", default="/home/kewei/FEA")
T, _ = tp.parse_known_args()

# ---- shared pipeline pieces from real_force_L.py (verbatim head, CPU)
SRC_PATH = os.path.join(HERE, "real_force_L.py"); src = open(SRC_PATH).read()
A0 = "t0 = time.time(); train, tests = [], {}"; assert src.count(A0) == 1 and src.count('dev = "cuda"') == 1
head = src[:src.index(A0)].replace('dev = "cuda"', 'dev = "cpu"').replace("a = ap.parse_args()", "a, _unk = ap.parse_known_args()")
_argv = sys.argv; sys.argv = [SRC_PATH, "--out", tempfile.mkdtemp(), "--arm", "F0", "--root", T.root]
exec(compile(head, SRC_PATH, "exec")); sys.argv = _argv
import models_L as L, models_loadlin_L as LL, loadcases_L as LC
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
nparam = lambda m: sum(p.numel() for p in m.parameters())


def files(fam, split, n, ts=""):
    return sorted(glob.glob(f"{T.root}/sprint_x_{fam}{ts}/{split}/*.npz"))[:n]


def rand_deck_loads(b, rs, C, vertical_only=False):
    dk = LC.Deck(b.pos.numpy(), b.bc_mask_dof.numpy()); F = np.zeros((C, b.pos.shape[0], 3))
    idx = np.flatnonzero(dk.loadable)
    F[:, idx, 2] = -rs.uniform(10e3, 250e3, (C, len(idx))) * (rs.random((C, len(idx))) < 0.7)
    if not vertical_only:
        F[:, idx, :2] = rs.normal(0, 30e3, (C, len(idx), 2))
    return torch.tensor(F, dtype=torch.float32), idx


def relerr(x, y):
    return float((x - y).abs().max() / y.abs().max().clamp(min=1e-30))


def with_load(b, F):
    c = types.SimpleNamespace(**vars(b)); c.load_vec = F.double(); return c


FAMS_ = ("vierendeel", "arch", "girder")
test_graphs = [(fam, load(f)) for fam in FAMS_ for f in files(fam, "truss_test_audit", T.n_lin)]
test_graphs += [(fam + "_het", load(f)) for fam in FAMS_ for f in files(fam, "truss_test_audit", 2, "_het")]
torch.manual_seed(0); m = LL.GNNLoadLin(d=256).eval()
f0 = L.GNNForceL(d=256, global_mode="vnode").eval()
if os.path.exists(T.f0): f0.load_state_dict(torch.load(T.f0, map_location="cpu")); print("F0 checkpoint:", os.path.relpath(T.f0, HERE))
ok = True

# ------------------------------------------------------------------ (2) parameters
n_ll, n_f0 = nparam(m), nparam(f0)
print(f"\n(2) parameters: GNNLoadLin(d=256) {n_ll:,}  GNNForceL(d=256, vnode) {n_f0:,}  ratio {n_ll / n_f0:.4f}")
print("    load stream only:", f"{sum(nparam(getattr(m, k)) for k in ('node_trunk', 'edge_trunk', 'lift', 'edge_mix', 'self_mix', 'gather', 'scatter', 'truss_ro', 'beam_ro')):,}")
ok &= abs(n_ll / n_f0 - 1) < 0.05


# ------------------------------------------------------------------ (1) linearity on real graphs, random deck loads
def lin_check(model, label, tol):
    rs = np.random.default_rng(0); worst = dict(add=0.0, neg=0.0, multi=0.0, infl=0.0, batch=0.0)
    for fam, b in test_graphs:
        B = collate([b]); F, _ = rand_deck_loads(b, rs, 2); a_ = -2.7
        with torch.no_grad():
            q = lambda Fx: model.forward_all(collate([with_load(b, Fx)]))
            q1, q2, q12, qa = q(F[0]), q(F[1]), q(F[0] + F[1]), q(a_ * F[0])
            for k in ("truss", "beam"):
                if q12[k].numel() == 0: continue
                worst["add"] = max(worst["add"], relerr(q1[k] + q2[k], q12[k]))
                worst["neg"] = max(worst["neg"], relerr(a_ * q1[k], qa[k]))
            if hasattr(model, "forward_multi"):
                qm = model.forward_multi(B, torch.stack([F[0], F[1], F[0] + F[1]]))
                H = model.influence(B)
                for k in ("truss", "beam"):
                    if q1[k].numel() == 0: continue
                    worst["multi"] = max(worst["multi"], relerr(qm[k][0], q1[k]), relerr(qm[k][2], q12[k]))
                    Hf = torch.einsum("...na,na->...", H[k].double(), F[0].double()).float()
                    worst["infl"] = max(worst["infl"], relerr(Hf, q1[k]))
    # batched collate of several graphs (different loads) == individual
    with torch.no_grad():
        items = [b for _, b in test_graphs[:6]]; ob = model.forward_all(collate(items)); t0_ = b0_ = 0
        for it in items:
            oi = model.forward_all(collate([it])); mt, mb = it.member_index.shape[1], it.beam_index.shape[1]
            if mt: worst["batch"] = max(worst["batch"], relerr(ob["truss"][t0_:t0_ + mt], oi["truss"]))
            worst["batch"] = max(worst["batch"], relerr(ob["beam"][b0_:b0_ + mb], oi["beam"])); t0_ += mt; b0_ += mb
    print(f"    {label:28s} max rel. error over {len(test_graphs)} graphs: additivity {worst['add']:.2e} | q(-2.7 f) vs -2.7 q(f) {worst['neg']:.2e}"
          + (f" | forward_multi vs forward_all {worst['multi']:.2e} | H f vs forward_all {worst['infl']:.2e}" if hasattr(model, "forward_multi") else "")
          + f" | batched vs single graph {worst['batch']:.2e}")
    return worst["add"] <= tol and worst["neg"] <= tol


print("\n(1) load linearity (float32, random loads on deck nodes: vertical + horizontal, 70% of deck nodes loaded)")
r1 = lin_check(m, "GNNLoadLin (random init)", 1e-5); ok &= r1
lin_check(f0, "GNNForceL F0 (trained, ref.)", 1e9)

# ------------------------------------------------------------------ (3) timing (CPU)
print(f"\n(3) CPU timings, torch threads {torch.get_num_threads()} (median of 5)")
def tmed(fn, n=5):
    fn(); ts = []
    for _ in range(n):
        t_ = time.perf_counter(); fn(); ts.append(time.perf_counter() - t_)
    return float(np.median(ts))
b = test_graphs[0][1]; B = collate([b]); F40, _ = rand_deck_loads(b, np.random.default_rng(1), 40)
with torch.no_grad():
    t_one = tmed(lambda: m.forward_all(B)); t_f0 = tmed(lambda: f0.forward_all(B))
    t_seq = tmed(lambda: [m.forward_all(collate([with_load(b, F40[i])])) for i in range(40)], 3)
    t_multi = tmed(lambda: m.forward_multi(B, F40))
    B40 = collate([with_load(b, F40[i]) for i in range(40)])
    t_f0_40 = tmed(lambda: f0.forward_all(B40), 3); t_ll_40c = tmed(lambda: m.forward_all(B40), 3)
    t_inf = tmed(lambda: m.influence(B), 3)
    S = m.structure(B); t_struct = tmed(lambda: m.structure(B)); t_loads = tmed(lambda: m.loads(S, F40))
print(f"    graph: {test_graphs[0][0]}, {b.pos.shape[0]} nodes, {b.member_index.shape[1]} trusses, {b.beam_index.shape[1]} beams")
print(f"    one load case : GNNLoadLin {1e3 * t_one:.1f} ms | F0 {1e3 * t_f0:.1f} ms")
print(f"    40 load cases : GNNLoadLin forward_multi {1e3 * t_multi:.1f} ms (structure stream {1e3 * t_struct:.1f} ms + load stream x40 {1e3 * t_loads:.1f} ms)"
      f" | GNNLoadLin 40 x forward_all {1e3 * t_seq:.1f} ms | GNNLoadLin 40 collated copies {1e3 * t_ll_40c:.1f} ms | F0 40 collated copies {1e3 * t_f0_40:.1f} ms")
print(f"    influence(H) : {1e3 * t_inf:.1f} ms for {3 * b.pos.shape[0]} unit-load columns")

# ------------------------------------------------------------------ (5) receptive field
print("\n(5) receptive field")
diams = {}
for fam, b in test_graphs:
    mem = torch.cat([b.member_index, b.beam_index], 1).numpy(); n = b.pos.shape[0]
    A = sp.coo_matrix((np.ones(mem.shape[1]), (mem[0], mem[1])), shape=(n, n))
    diams.setdefault(fam.split("_")[0], []).append(int(csg.shortest_path(A, directed=False, unweighted=True).max()))
for k, v in diams.items(): print(f"    {k:11s} graph diameter (hops) {min(v)}-{max(v)}")
print(f"    rounds: structure stream {len(m.layers)} MPLayer + virtual node; load stream K = {m.K} linear rounds, each with a linear virtual node")
b = test_graphs[0][1]; dk = LC.Deck(b.pos.numpy(), b.bc_mask_dof.numpy())
with torch.no_grad():
    H = m.influence(collate([b]))
    m_novn = LL.GNNLoadLin(d=256).eval(); m_novn.load_state_dict(m.state_dict())
    for gmod in m_novn.scatter: torch.nn.init.zeros_(gmod.W)      # ablation: no global path
    H0 = m_novn.influence(collate([b]))
for lab, HH in (("with virtual node", H), ("virtual node removed", H0)):
    Hz = torch.cat([HH["truss"][..., 2].abs(), HH["beam"][..., 2].abs().amax(1)])[:, dk.loadable]   # members x loadable deck nodes
    print(f"    {lab:21s}: member <- deck-load pairs with |H| > 1e-12 * max: {float((Hz > 1e-12 * Hz.max()).float().mean()):.3f} "
          f"({Hz.shape[0]} members x {Hz.shape[1]} loadable deck nodes)")
ok &= bool((torch.cat([H["truss"][..., 2].abs(), H["beam"][..., 2].abs().amax(1)])[:, dk.loadable] > 0).all())

# ------------------------------------------------------------------ (4) smoke overfit with loss B
print(f"\n(4) smoke overfit: 8 training graphs, loss B (label_loss of real_force_L), AdamW {T.lr:g}, clip 1, {T.steps} full-batch steps")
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
          f"step {T.steps} {hist[-1]:.4f} | eval mode {lf:.4f} | ratio {hist[0] / lf:.1f}x ({time.time() - t_:.0f}s)")
    return hist[0] / lf
mt = LL.GNNLoadLin(d=256); torch.manual_seed(0)
r4 = overfit(mt, "GNNLoadLin"); ok &= r4 > 10
torch.manual_seed(0); overfit(L.GNNForceL(d=256, global_mode="vnode"), "F0 (ref.)")
print("    linearity after training:"); ok &= lin_check(mt, "GNNLoadLin (overfit)", 1e-5)

# ------------------------------------------------------------------ (6) rotation about the vertical axis, existing F0
print("\n(6) existing F0 (trained) under a 37 deg rotation of the structure (and loads) about the vertical z axis through the centroid")
th = np.deg2rad(37.0); Rz = torch.tensor([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]], dtype=torch.float64)
def rotate(b):
    c = types.SimpleNamespace(**vars(b)); cen = b.pos.mean(0); c.pos = (b.pos - cen) @ Rz.T + cen; c.load_vec = b.load_vec @ Rz.T
    c.tN, c.qb = fe(c); return c
rows = []
for fam in FAMS_:
    for f in files(fam, "truss_test_audit", 10, "_het"):
        b = load(f); b.tN, b.qb = fe(b); br = rotate(b)
        bi = b.beam_index; d = b.pos[bi[1]] - b.pos[bi[0]]; vert = (d[:, 2].abs() / d.norm(dim=-1)) > 0.99
        with torch.no_grad(): (tN0, qb0), (tN1, qb1) = predict(f0, [b]) + predict(f0, [br])
        sc = torch.cat([b.tN.abs(), b.qb.abs().reshape(-1)]).max()
        nv = ~vert
        uF0, uP0, uF1, uP1 = util(b, b.tN, b.qb), util(b, tN0, qb0), util(br, br.tN, br.qb), util(br, tN1, qb1)
        rows.append(dict(fam=fam, nvert=int(vert.sum()),
                         label_change=float(torch.cat([(br.tN - b.tN).abs(), (br.qb - b.qb)[nv].abs().reshape(-1)]).max() / sc),
                         pred_change=float(torch.cat([(tN1 - tN0).abs(), (qb1 - qb0)[nv].abs().reshape(-1)]).max() / sc),
                         err0=float(torch.cat([(tN0 - b.tN).abs(), (qb0 - b.qb)[nv].abs().reshape(-1)]).max() / sc),
                         err1=float(torch.cat([(tN1 - br.tN).abs(), (qb1 - br.qb)[nv].abs().reshape(-1)]).max() / sc),
                         uerr0=float((uP0 - uF0).abs().quantile(0.9)), uerr1=float((uP1 - uF1).abs().quantile(0.9)),
                         uchg=float((uP1 - uP0).abs().max() / uF0.max())))
for fam in FAMS_ + ("all",):
    rr = [r for r in rows if fam in ("all", r["fam"])]; g = lambda k: np.array([r[k] for r in rr])
    print(f"    {fam:10s} n {len(rr):2d} vertical beams/graph {g('nvert').mean():.1f} | FE label change (non-vertical members, /max|q|) max {g('label_change').max():.1e} | "
          f"F0 prediction change median {np.median(g('pred_change')):.3f} max {g('pred_change').max():.3f} | F0 max error /max|q| median: original {np.median(g('err0')):.3f} rotated {np.median(g('err1')):.3f} | "
          f"P90 util error median: original {np.median(g('uerr0')):.4f} rotated {np.median(g('uerr1')):.4f} | max util change / max u_FE median {np.median(g('uchg')):.3f}")

print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
sys.exit(0 if ok else 1)
