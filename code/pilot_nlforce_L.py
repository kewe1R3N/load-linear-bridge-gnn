"""Pilot 8: geometric nonlinearity from a label-free linear model by geometry updates. Synthetic arches of pilot_nl_L
(same test set and edits). NOT paper evidence.
Model: GS (vnode, d = 128) + equilibrium projection, trained ONLY on complementary energy U*(q)/U*(q_p) (no FE labels)
on arches and on randomly perturbed copies (smooth node offsets, amplitude 1e-4 ... 3e-2 span; no FE involved).
Inference for the nonlinear problem (no nonlinear labels anywhere):
  u_0 = 0; repeat: geometry x0 + u_k -> network -> projection onto B(x0+u_k) q = p -> q_k;
  u_{k+1} = argmin || S (B_k^T u - C q_k) ||  (geometry-only matrix B S^2 B^T, the one already used by the projection).
Rows: linear FE as nonlinear; exact iteration (pilot 7 A); network with K = 0, 1, 2, 4, 8 updates.
Metric as pilot_nl_L: P90 over members of |util - util_FE| / max util_FE; edit: error at the edited member (I x2).
"""
import argparse, json, os, sys, time, types
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models_L as L, forcemethod_L as FM, pilot_nl_L as NL

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
ap.add_argument("--n_train", type=int, default=2000); ap.add_argument("--n_test", type=int, default=300)
ap.add_argument("--epochs", type=int, default=80); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--loss", default="energy", choices=["energy", "hybrid", "label"])
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); dev = "cuda"; torch.manual_seed(a.seed); torch.set_num_threads(2)
KEYS = ("beam_A", "beam_E", "beam_G", "beam_Iy", "beam_Iz", "beam_J", "load_vec", "bc_mask_dof")


def collate(items):
    off = 0; bi, pos, batch = [], [], []
    for g, b in enumerate(items):
        bi.append(b.beam_index + off); pos.append(b.pos); batch.append(torch.full((b.pos.shape[0],), g, dtype=torch.long)); off += b.pos.shape[0]
    B = types.SimpleNamespace(beam_index=torch.cat(bi, 1).to(dev), member_index=torch.zeros(2, 0, dtype=torch.long, device=dev),
                              pos=torch.cat(pos).float().to(dev), batch=torch.cat(batch).to(dev),
                              member_A=torch.zeros(0, device=dev), member_E=torch.zeros(0, device=dev))
    for k in KEYS: setattr(B, k, torch.cat([getattr(b, k) for b in items]).float().to(dev))
    return B


def moved(b, pos):
    c = types.SimpleNamespace(**vars(b)); c.pos = torch.as_tensor(pos); return c


def geom(c):
    """Geometry-only matrices of structure c (float64 numpy)."""
    sF, Lref, _ = L.graph_scales(collate([c]))
    pr = FM.projector(c, float(sF[0]), float(Lref[0]))
    pr["s2"] = FM.component_scale(c, float(sF[0]), float(Lref[0])) ** 2
    return pr


def perturbed(b, r):
    x = b.pos.numpy().copy(); span = x[-1, 0] - x[0, 0]; t = (x[:, 0] - x[0, 0]) / span
    amp = span * 10 ** r.uniform(-4, -1.5)
    for ax in (0, 2):
        d = sum(r.normal() / k * np.sin(k * np.pi * t) for k in (1, 2, 3))
        x[:, ax] += amp * d / max(np.abs(d).max(), 1e-12) * r.uniform(0.2, 1.0)
    return moved(b, x)


def cache(c, C=None):
    pr = geom(c); t = lambda v: torch.tensor(v, dtype=torch.float64)
    c.fm = {k: t(pr[k]) for k in ("Bf", "P", "pf")}
    c.fm["C"] = t(FM.flexibility(c) if C is None else C)
    c.fm["s"] = t(np.sqrt(pr["s2"]))
    qp = c.fm["P"] @ c.fm["pf"]; c.fm["U_ref"] = (0.5 * qp @ (c.fm["C"] @ qp)).clamp(min=1e-300)
    return c


def net_q(m, items, fms):
    o = m.forward_all(collate(items))["beam"].double(); out, k = [], 0
    for it, fm in zip(items, fms):
        n = it.beam_index.shape[1]; q = o[k:k + n].reshape(-1); k += n
        out.append(q - fm["P"] @ (fm["Bf"] @ q - fm["pf"]))
    return out


def iterate(b, K, qfun):
    """Geometry-update loop. qfun(c, pr, C) -> equilibrium-projected q (numpy) on geometry c. Returns list of q after 0..K updates."""
    x0 = b.pos.numpy(); n = x0.shape[0]; C = FM.flexibility(b); u = np.zeros((n, 6)); qs = []
    free = np.flatnonzero((1 - b.bc_mask_dof.numpy()).ravel() > 0.5)
    for k in range(K + 1):
        c = moved(b, x0 + np.concatenate([u[:, :3], np.zeros((n, 0))], 1)[:, :3]); pr = geom(c)
        q = qfun(c, pr, C); qs.append(torch.tensor(q.reshape(-1, 6)))
        Bs = pr["Bf"] * pr["s2"]
        uf = np.linalg.lstsq(Bs @ pr["Bf"].T, Bs @ (C @ q), rcond=None)[0]
        u = np.zeros(6 * n); u[free] = uf; u = u.reshape(n, 6)
    return qs


def exact_q(c, pr, C):
    Ci = np.linalg.inv(C); uf = np.linalg.solve(pr["Bf"] @ Ci @ pr["Bf"].T, pr["pf"]); return Ci @ (pr["Bf"].T @ uf)


t0 = time.time()
def build(n, seed0):
    out, s = [], seed0
    while len(out) < n:
        b = NL.structure(s); s += 1
        if NL.solve_both(b): out.append(b)
    return out
train_s = build(a.n_train, 10_000); test_s = build(a.n_test, 900_000)
rng = np.random.default_rng(1); tests = []
for b in test_s:
    e = int(rng.integers(b.beam_index.shape[1])); be = NL.edited(b, e)
    if be is not None: tests.append((b, be, e))
amps = np.array([b.amp for b, _, _ in tests])
r = np.random.default_rng(7); train = []
for b in train_s:
    C = FM.flexibility(b); train.append(cache(b, C)); train.append(cache(perturbed(b, r)))
    if a.loss != "energy":                                   # LINEAR FE labels only (never nonlinear)
        for c in train[-2:]:
            ql = NL.fe(c, False); c.fm["q_lin"] = ql.reshape(-1); c.fm["umax"] = NL.utilisation(c, ql).max()
            A, Iy, Iz = c.beam_A.double(), c.beam_Iy.double(), c.beam_Iz.double()
            c.fm["cap"] = torch.stack([A, Iy / (0.5 * torch.sqrt(12 * Iy / A)), Iz / (0.5 * torch.sqrt(12 * Iz / A))], 1)


def label_loss(q, fm):
    """Loss B: SmoothL1 in load-normalised units + L1 utilisation bound relative to the largest true utilisation."""
    e = q - fm["q_lin"]; eb = e.reshape(-1, 6).abs(); cp = fm["cap"]
    bound = eb[:, 0] / cp[:, 0] + torch.maximum(eb[:, 2] / cp[:, 1] + eb[:, 4] / cp[:, 2], eb[:, 3] / cp[:, 1] + eb[:, 5] / cp[:, 2])
    return torch.nn.functional.smooth_l1_loss(q / fm["s"], fm["q_lin"] / fm["s"]) + bound.mean() / fm["umax"]
print(f"data + cache {time.time() - t0:.0f}s; train items {len(train)}; tests {len(tests)}; amp median {np.median(amps):.2f} P90 {np.quantile(amps, .9):.2f}", flush=True)

m = L.GNNForceL(d=128, global_mode="vnode").to(dev)
opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs); t1 = time.time()
for ep in range(a.epochs):
    m.train(); perm = np.random.default_rng(ep + 1000 * a.seed).permutation(len(train)); tot = 0.0
    for k in range(0, len(train), 16):
        items = [train[j] for j in perm[k:k + 16]]; fms = [{kk: v.to(dev) for kk, v in it.fm.items()} for it in items]
        qs = net_q(m, items, fms)
        l = 0.0
        if a.loss != "label": l = l + torch.stack([0.5 * q @ (fm["C"] @ q) / fm["U_ref"] for q, fm in zip(qs, fms)]).mean()
        if a.loss != "energy": l = l + torch.stack([label_loss(q, fm) for q, fm in zip(qs, fms)]).mean()
        opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); tot += float(l)
    sched.step()
    if ep % 10 == 9: print(f"ep {ep + 1} energy ratio {tot / (len(train) / 16):.6f} ({time.time() - t1:.0f}s)", flush=True)
m.eval(); torch.save(m.state_dict(), os.path.join(a.out, f"model_{a.loss}_seed{a.seed}.pt"))
print("model saved; evaluating", flush=True)


def net_fun(c, pr, C):
    with torch.no_grad():
        fm = {k: torch.tensor(pr[k], dtype=torch.float64, device=dev) for k in ("Bf", "P", "pf")}
        return net_q(m, [c], [fm])[0].cpu().numpy()


KS = (0, 1, 2, 4, 8); rows = {}
def add(name, o, ed):
    rows.setdefault(name, ([], [])); rows[name][0].append(o); rows[name][1].append(ed)
for b, be, e in tests:
    add("linear FE as nonlinear", NL.err(b, b.q[0], 1), NL.err(be, be.q[0], 1, e))
    qe, qee = iterate(b, 8, exact_q), iterate(be, 8, exact_q)
    add("exact solve, 8 updates", NL.err(b, qe[8], 1), NL.err(be, qee[8], 1, e))
    qn, qne = iterate(b, 8, net_fun), iterate(be, 8, net_fun)
    add("network, 0 updates -> LINEAR truth", NL.err(b, qn[0], 0), NL.err(be, qne[0], 0, e))
    for K in KS: add(f"network, {K} updates", NL.err(b, qn[K], 1), NL.err(be, qne[K], 1, e))
bins = {"amp<1.05": amps < 1.05, "1.05-1.3": (amps >= 1.05) & (amps < 1.3), "amp>=1.3": amps >= 1.3, "all": amps > 0}
res = {}
for name, (o, ed) in rows.items():
    o, ed = np.array(o), np.array(ed)
    res[name] = {k: dict(n=int(msk.sum()), ordinary_median=float(np.median(o[msk])), ordinary_P90=float(np.quantile(o[msk], .9)),
                         edit_P90=float(np.quantile(ed[msk], .9))) for k, msk in bins.items() if msk.any()}
    x = res[name]
    print(f"{name:36s} | all: ord med {x['all']['ordinary_median']:.3f} P90 {x['all']['ordinary_P90']:.3f} edit P90 {x['all']['edit_P90']:.3f}"
          + "".join(f" | {k}: ord P90 {x[k]['ordinary_P90']:.3f} edit {x[k]['edit_P90']:.3f}" for k in list(bins)[:3] if k in x), flush=True)
json.dump(dict(args=vars(a), n_tests=len(tests), results=res), open(os.path.join(a.out, f"pilot_nlforce_{a.loss}_seed{a.seed}.json"), "w"), indent=1)
