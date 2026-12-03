"""Checks for code/real_unitsuper_L.py / code/unitsuper_core_L.py (run before any long run).
  (a) training-path superposed prediction (UnitSuper.predict, mini-batches of several items, only loaded nodes) ==
      eval_multiload_super_L.py's unit_responses + superpose (one call per structure over ALL loadable nodes), on test
      graphs of pilot_L/multiload/test_het_*.pkl and test_homog_*.pkl, states edit and base, all 51 cases; CPU and GPU.
  (b) additivity q(f1 + f2) = q(f1) + q(f2) and sign reversal q(-f) = -q(f) of the wrapped model (random loads on
      random node subsets, mixed signs).
  (c) loss: label_loss of the wrapper namespace on superposed predictions == label_loss of an independent execution of
      the real_force_L.py prefix (the code LOADLIN's real_loadlin_L.py executes) on the same predictions and targets;
      training-data SHA-256 of the wrapper prefix with --loadaug 1 == the documented LOADLIN/F0-la1 data hash
      (pilot_L/multiload/verify_flag.py protocol: --train _het --aug 3 --n_train 8 --n_test 4, seed 0);
      gradient of the loss with --us_chunk (checkpointed groups) == without.
  python code/check_unitsuper_L.py CKPT.pt [--n_graphs 4] [--out json]
"""
import argparse, glob, hashlib, json, os, pickle, sys, types
import numpy as np
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES") or "0"   # eval script would hide the GPU
Y2R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{Y2R}/code")
ap = argparse.ArgumentParser(); ap.add_argument("ckpt"); ap.add_argument("--n_graphs", type=int, default=4); ap.add_argument("--out", default="")
A = ap.parse_args()
R = {}


def prefix_ns(dev, extra, replace_ap=True):
    """Execute real_force_L.py up to the model line (as verify_flag.py / the wrappers do) and return its namespace."""
    src = open(f"{Y2R}/code/real_force_L.py").read().replace('dev = "cuda"', f'dev = "{dev}"')
    if replace_ap: src = src.replace("a = ap.parse_args()", "a, _unknown = ap.parse_known_args()")
    src = src[:src.index("m = L.GNNForceL")]
    sys.argv = ["real_force_L.py", "--out", "/tmp/claude-1000/-home-kewei-code/b09292c2-0136-40e5-ac4d-674eae75f99c/scratchpad/us/vout",
                "--arm", "F0", "--train", "_het", "--d", "256", "--aug", "3", "--n_train", "8", "--n_test", "4"] + extra
    g = {"__file__": f"{Y2R}/code/real_force_L.py", "__name__": "rfl"}; exec(compile(src, f"{Y2R}/code/real_force_L.py", "exec"), g)
    return g


# ---------------- (a) + (b): eval-script functions (CPU) ----------------
src = open(f"{Y2R}/code/eval_multiload_super_L.py").read()
src = src[:src.index("MODES = (")]
sys.argv = ["eval_multiload_super_L.py", A.ckpt]
E = {"__file__": f"{Y2R}/code/eval_multiload_super_L.py", "__name__": "evs"}; exec(compile(src, f"{Y2R}/code/eval_multiload_super_L.py", "exec"), E)
torch = E["torch"]; L = E["L"]; LC = E["LC"]; m_cpu = E["m"]; assert E["MTYPE"] == "F0"
import unitsuper_core_L as USC
KEYS = ("beam_A", "beam_E", "beam_G", "beam_Iy", "beam_Iz", "beam_J", "member_A", "member_E", "load_vec", "bc_mask_dof")
devs = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
models = {"cpu": m_cpu}
if "cuda" in devs:
    mg = L.GNNForceL(d=256, global_mode="vnode").to("cuda"); mg.load_state_dict(torch.load(A.ckpt, map_location="cuda")); mg.eval(); models["cuda"] = mg

rows = []
for path in sorted(glob.glob(f"{Y2R}/pilot_L/multiload/test_*.pkl")):
    D = pickle.load(open(path, "rb"))
    for G in D["graphs"][:A.n_graphs]:
        b = E["load"](G["file"]); be = E["edited"](b, G["e"])
        ld = np.flatnonzero(LC.Deck(b.pos.numpy(), b.bc_mask_dof.numpy()).loadable)
        for st in ("edit", "base"):
            s = be if st == "edit" else b; S = G["states"][st]
            Fall = np.vstack([S["Fz"], s.load_vec.numpy()[:, 2][None]])
            H = E["unit_responses"](s, ld); Ps = E["superpose"](H, ld, Fall)        # eval path (CPU, float64 combine)
            items = []
            for fz in Fall:
                c = types.SimpleNamespace(**vars(s)); X = np.zeros((len(fz), 3)); X[:, 2] = fz; c.load_vec = torch.tensor(X); items.append(c)
            sc = max(float(Ps[0].abs().max()), float(Ps[1].abs().max()))
            r = dict(set=os.path.basename(path)[5:-4], file=os.path.basename(G["file"]), state=st, n_loadable=len(ld),
                     mean_loaded=float(np.mean([(f != 0).sum() for f in Fall])))
            for dv in devs:
                US = USC.UnitSuper(KEYS, dv)
                with torch.no_grad():
                    P = []
                    for k0 in range(0, len(items), 16):                              # training-path mini-batches of 16 items
                        for x in items[k0:k0 + 16]:
                            if hasattr(x, "_us"): del x._us
                        P += [(t.cpu(), q.cpu()) for t, q in US.predict(models[dv], items[k0:k0 + 16])]
                r[f"rel_{dv}"] = max(max(float((P[i][0] - Ps[0][i]).abs().max()), float((P[i][1] - Ps[1][i]).abs().max())) for i in range(len(items))) / sc
            rows.append(r)
R["a"] = dict(rows=rows, max_rel={dv: max(r[f"rel_{dv}"] for r in rows) for dv in devs}, n=len(rows))
print("(a) training path vs eval_multiload_super_L superposition: max|diff| / max|q| over 51 cases per (graph, state):",
      {dv: f"{R['a']['max_rel'][dv]:.3e}" for dv in devs}, f"({len(rows)} graph-states)", flush=True)
for r in rows: print("   ", r, flush=True)

# (b) additivity / sign reversal on the wrapped model, on structures of the test sets (both devices)
rng = np.random.default_rng(0); rb = []
for path in sorted(glob.glob(f"{Y2R}/pilot_L/multiload/test_*.pkl"))[:6]:
    D = pickle.load(open(path, "rb")); G = D["graphs"][0]; b = E["edited"](E["load"](G["file"]), G["e"]); N = b.pos.shape[0]
    for trial in range(3):
        f1 = np.where(rng.random(N) < 0.5, rng.normal(0, 1e5, N), 0.0); f2 = np.where(rng.random(N) < 0.5, rng.normal(0, 1e5, N), 0.0)
        f1[0] = 1e4; f2[0] = 0.0                                          # guarantee non-empty
        mk = lambda f: (lambda c: (setattr(c, "load_vec", torch.tensor(np.c_[np.zeros((N, 2)), f])), c)[1])(types.SimpleNamespace(**vars(b)))
        for dv in devs:
            US = USC.UnitSuper(KEYS, dv)
            with torch.no_grad():
                q1, q2, q12, qm = US.predict(models[dv], [mk(f1), mk(f2), mk(f1 + f2), mk(-f1)])
            sc = max(float(q12[0].abs().max()), float(q12[1].abs().max()))
            rb.append(dict(dev=dv, add=max(float((q12[0] - q1[0] - q2[0]).abs().max()), float((q12[1] - q1[1] - q2[1]).abs().max())) / sc,
                           sign=max(float((qm[0] + q1[0]).abs().max()), float((qm[1] + q1[1]).abs().max())) / max(float(q1[0].abs().max()), float(q1[1].abs().max()))))
R["b"] = {dv: dict(add_max=max(x["add"] for x in rb if x["dev"] == dv), sign_max=max(x["sign"] for x in rb if x["dev"] == dv)) for dv in devs}
print("(b) additivity max|q(f1+f2)-q(f1)-q(f2)|/max|q(f1+f2)|, sign max|q(-f)+q(f)|/max|q(f)| (18 load pairs):", R["b"], flush=True)

# ---------------- (c) loss, data hash, gradient with chunking ----------------
dv = devs[-1]
Gw = prefix_ns(dv, ["--loadaug", "1"], replace_ap=True)                      # wrapper's prefix (parse_known_args)
h = hashlib.sha256()
def add(t): h.update(np.ascontiguousarray(t.detach().cpu().numpy()).tobytes())
for it in Gw["train"]:
    for k in ("pos", "load_vec", "beam_Iy", "beam_Iz", "beam_J", "beam_A", "member_A", "tN", "qb", "sc"): add(getattr(it, k))
for key in sorted(Gw["tests"]):
    for b_, be_, e_ in Gw["tests"][key]:
        for x in (b_, be_):
            for k in ("load_vec", "beam_Iy", "tN", "qb"): add(getattr(x, k))
        h.update(str(e_).encode())
R["c_data_sha256"] = h.hexdigest()
print("(c) wrapper-prefix data sha256 (--loadaug 1, verify_flag protocol):", R["c_data_sha256"], "| documented LOADLIN/F0-la1: 2b279789bcd9...3d066", flush=True)
Gr = prefix_ns(dv, ["--loadaug", "1"], replace_ap=False)                     # independent, unmodified real_force_L prefix
m = models[dv]; m.train(); torch.manual_seed(0)
items_w = [Gw["train"][j] for j in range(0, 96, 6)]; items_r = [Gr["train"][j] for j in range(0, 96, 6)]
US = USC.UnitSuper(KEYS, dv)
torch.manual_seed(123); preds = US.predict(m, items_w)
lw = Gw["label_loss"](items_w, preds); lr_ = Gr["label_loss"](items_r, [(t.detach(), q.detach()) for t, q in preds])
same_targets = all(torch.equal(x.tN, y.tN) and torch.equal(x.qb, y.qb) and torch.equal(x.sc, y.sc) for x, y in zip(items_w, items_r))
# manual re-implementation of loss B for the same batch
man = 0.0
for it, (tN, qb) in zip(items_w, preds):
    s = it.sc.to(dv); y = torch.cat([it.tN, it.qb.reshape(-1)]).to(dv); q = torch.cat([tN, qb.reshape(-1)]); e = q - y; mt = it.member_index.shape[1]
    d_ = types.SimpleNamespace(**{k: getattr(it, k).to(dv) for k in ("beam_A", "beam_Iy", "beam_Iz", "member_A")})
    man = man + torch.nn.functional.smooth_l1_loss(q / s, y / s) + Gr["util"](d_, e[:mt], e[mt:].reshape(-1, 6)).mean()
man = man / len(items_w)
R["c_loss"] = dict(wrapper=float(lw), loadlin_code=float(lr_), manual=float(man), same_targets=same_targets, kinds=[getattr(x, "load_kind", "?") for x in items_w],
                   loaded_nodes=[len(x._us["ld"]) for x in items_w])
print("(c) loss on one 16-item batch:", R["c_loss"], f"| |wrapper - loadlin_code| = {abs(float(lw) - float(lr_)):.3e}", flush=True)
m.eval(); m.zero_grad(); torch.manual_seed(123); l0 = Gw["label_loss"](items_w, US.predict(m, items_w)); l0.backward()
g0 = torch.cat([p.grad.flatten() for p in m.parameters() if p.grad is not None]).clone(); npar = sum(1 for p in m.parameters() if p.grad is not None)
US2 = USC.UnitSuper(KEYS, dv, chunk=40); m.zero_grad(); torch.manual_seed(123); l1 = Gw["label_loss"](items_w, US2.predict(m, items_w)); l1.backward()
g1 = torch.cat([p.grad.flatten() for p in m.parameters() if p.grad is not None])
m.zero_grad()
with torch.no_grad():                                                         # chunked vs unchunked forward must agree
    pe = US.predict(m, items_w); pc = US2.predict(m, items_w)
R["c_grad"] = dict(loss_unchunked=float(l0), loss_chunk40=float(l1), grad_rel_diff=float((g1 - g0).norm() / g0.norm()), grad_norm=float(g0.norm()), params_with_grad=npar,
                   n_params=sum(1 for _ in m.parameters()), chunk_calls=US2.n_calls,
                   eval_pred_rel_diff=max(float((x[0] - y[0]).abs().max() / x[0].abs().max()) for x, y in zip(pe, pc)))
print("(c) gradient (eval mode, dropout off), unchunked vs --us_chunk 40 (checkpointed groups):", R["c_grad"], flush=True)
if A.out: json.dump(R, open(A.out, "w"), indent=1); print("saved", A.out)
