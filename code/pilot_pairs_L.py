"""Pilot 3: train for the section response. Synthetic grillage frames of pilot_synth_L (linear). NOT paper evidence.
Arms (GS direct heads, vnode, d=128), equal number of samples seen:
  A base      : 2000 structures, 2x epochs
  B twins     : 2000 structures + one section-edited twin each (one member, I x 2^U(-1,1)), twins as ordinary samples
  C twins+diff: as B plus a loss on the predicted change (twin - base) against the FE change, weight W
Test as pilot_synth_L: ordinary utilisation error and edited-member error after an I x2 edit (unseen structures).
"""
import argparse, json, os, sys, time, types
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models_L as L
from pilot_synth_L import sample, edited, solve, forces, utilisation, collate, predict_u_or_forces

def twin(b, r):
    c = types.SimpleNamespace(**vars(b)); e = int(r.integers(b.beam_index.shape[1])); f = 2.0 ** r.uniform(-1, 1)
    for k in ("beam_Iy", "beam_Iz", "beam_J"):
        v = getattr(b, k).clone(); v[e] *= f; setattr(c, k, v)
    c.u = solve(c); return c

def targets(m, B):
    o = m.forward_all(B); sF, Lref, _ = L.graph_scales(B); tN, qb = forces(B.u, B)
    gm = L.graph_of_members(B); Mt = B.member_index.shape[1]
    st = sF[gm[:Mt]]; sc = torch.cat([sF[gm[Mt:]].unsqueeze(-1), (sF * Lref)[gm[Mt:]].unsqueeze(-1).expand(-1, 5)], -1)
    return o["truss"] / st, tN.float() / st, o["beam"] / sc, qb.float() / sc

def run(name, train, twins, epochs, W, dev, d):
    sl1 = torch.nn.functional.smooth_l1_loss
    m = L.GNNForceL(d=d, global_mode="vnode").to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    t0 = time.time(); bs = 16 if twins is None else 8
    for ep in range(epochs):
        m.train(); perm = np.random.default_rng(ep).permutation(len(train))
        for k in range(0, len(train), bs):
            idx = perm[k:k + bs]
            pt, tt, pb, tb = targets(m, collate([train[j] for j in idx], dev))
            l = sl1(pt, tt) + sl1(pb, tb)
            if twins is not None:
                pt2, tt2, pb2, tb2 = targets(m, collate([twins[j] for j in idx], dev))
                l = 0.5 * (l + sl1(pt2, tt2) + sl1(pb2, tb2))
                if W > 0:
                    l = l + W * (sl1(pt2 - pt, tt2 - tt, beta=0.01) + sl1(pb2 - pb, tb2 - tb, beta=0.01))
            opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        sched.step()
    print(f"{name} trained {time.time() - t0:.0f}s", flush=True)
    return m.eval()

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--n_train", type=int, default=2000)
    ap.add_argument("--n_test", type=int, default=200); ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--W", type=float, default=5.0); ap.add_argument("--only", default="")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); torch.manual_seed(0); dev = "cuda"
    train = [sample(10_000 + i) for i in range(a.n_train)]
    r = np.random.default_rng(7); twins = [twin(b, r) for b in train]
    test = [sample(900_000 + i) for i in range(a.n_test)]
    rng = np.random.default_rng(1); edits = [int(rng.integers(b.beam_index.shape[1])) for b in test]
    test_e = [edited(b, e) for b, e in zip(test, edits)]
    arms = {"A base": (None, 2 * a.epochs, 0.0), "B twins": (twins, a.epochs, 0.0), "C twins+diff": (twins, a.epochs, a.W)}
    res = {}
    for name, (tw, ep, W) in arms.items():
        if a.only and not name.startswith(a.only): continue
        m = run(name, train, tw, ep, W, dev, 128); do, de, dc = [], [], []
        for b, be, e in zip(test, test_e, edits):
            p, pe = predict_u_or_forces(m, b, dev), predict_u_or_forces(m, be, dev)
            uf, up = utilisation(b, *forces(b.u, b)), utilisation(b, *p)
            ufe, upe = utilisation(be, *forces(be.u, be)), utilisation(be, *pe)
            do.append(float((up - uf).abs().quantile(0.9))); de.append(float((upe - ufe).abs()[e]))
            dc.append(float(((upe - up) - (ufe - uf)).abs().quantile(0.9)))
        res[name] = dict(ordinary=float(np.median(do)), edit=float(np.quantile(de, .9)), change=float(np.quantile(dc, .9)))
        print(f"  {name:14s} ordinary du P90 (median over graphs) {res[name]['ordinary']:.4f} | edited-member du P90 {res[name]['edit']:.4f} | error of predicted change (P90 members, P90 graphs) {res[name]['change']:.4f}", flush=True)
    json.dump({"args": vars(a), "results": res}, open(os.path.join(a.out, "pilot_pairs_results.json"), "w"), indent=1)
main()
