"""Pilot 4: which structural choices of the GNN matter? Synthetic linear grillage frames of pilot 1. NOT paper evidence.
All arms: GS direct heads, d = 128, 2000 structures, same epochs, same test set and metrics as pilot_pairs_L arm A."""
import argparse, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models_L as L
from pilot_synth_L import sample, edited, forces, utilisation, collate, predict_u_or_forces, loss_fn
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--epochs", type=int, default=60)
ap.add_argument("--arms", default=""); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); dev = "cuda"
ARMS = {"base (vnode, mean agg)": dict(global_mode="vnode"), "no global path": dict(global_mode="none"),
        "global attention": dict(global_mode="attn"), "deep 15 layers, no global": dict(global_mode="deep", n_layers=15),
        "no stiffness in messages": dict(global_mode="vnode", use_stiffness=False),
        "not invariant": dict(global_mode="vnode", invariant=False), "sum aggregation": dict(global_mode="vnode", agg="sum")}
train = [sample(10_000 + i) for i in range(2000)]; test = [sample(900_000 + i) for i in range(200)]
rng = np.random.default_rng(1); edits = [int(rng.integers(b.beam_index.shape[1])) for b in test]
test_e = [edited(b, e) for b, e in zip(test, edits)]; res = {}
for name, kw in ARMS.items():
    if a.arms and not any(name.startswith(x) for x in a.arms.split(",")): continue
    torch.manual_seed(0); m = L.GNNForceL(d=128, **kw).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs); t0 = time.time()
    for ep in range(a.epochs):
        m.train(); perm = np.random.default_rng(ep).permutation(len(train))
        for k in range(0, len(train), 16):
            l = loss_fn(m, collate([train[j] for j in perm[k:k + 16]], dev)); opt.zero_grad(); l.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        sched.step()
    m.eval(); do, de = [], []
    for b, be, e in zip(test, test_e, edits):
        p, pe = predict_u_or_forces(m, b, dev), predict_u_or_forces(m, be, dev)
        do.append(float((utilisation(b, *p) - utilisation(b, *forces(b.u, b))).abs().quantile(0.9)))
        de.append(float((utilisation(be, *pe) - utilisation(be, *forces(be.u, be))).abs()[e]))
    res[name] = dict(ordinary=float(np.median(do)), edit=float(np.quantile(de, .9)), train_s=time.time() - t0)
    print(f"{name:28s} ordinary du P90 (median over graphs) {res[name]['ordinary']:.4f} | edited-member du P90 {res[name]['edit']:.4f} ({time.time() - t0:.0f}s)", flush=True)
    json.dump(res, open(os.path.join(a.out, "pilot_struct_results.json"), "w"), indent=1)
