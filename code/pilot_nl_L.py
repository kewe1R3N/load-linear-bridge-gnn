"""Pilot: can one model serve linear and geometrically nonlinear analysis? Synthetic two-hinged arches. NOT paper evidence.

Structures: planar parabolic arch ribs in the x-z plane (out-of-plane DOFs restrained), span 20-60 m, rise/span 0.1-0.4,
10-20 beam elements, per-member log-normal sections, vertical nodal loads with an asymmetric component. Loads are scaled
so that the largest linear axial force is rho x an Euler-type estimate, rho = 10^U(-2.3, -0.22) (0.005 ... 0.6).
FE: OpenSees elasticBeamColumn, Linear transformation (linear) and Corotational (geometric nonlinearity, 10 load steps,
Newton). Non-converged nonlinear solves are rejected.
Arms (GS direct heads, vnode): LIN (trained on linear labels), NL (nonlinear labels, with load-level input),
BOTH (both labels of the same structures, flag input). Reference without learning: linear FE used in place of
nonlinear FE.
Metric per graph: P90 over members of |u_pred - u_FE| / max u_FE (u = utilisation formula of y2r/eval/common.py; f_y
cancels); reported as median and P90 over test graphs, and by second-order amplification bin. Edit test: one member
I x2, error at the edited member / max u_FE.
"""
import argparse, json, os, sys, time, types
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models_L as L
import openseespy.opensees as ops

E0 = 2.05e11


def fe(b, nonlinear):
    pos = b.pos.numpy(); bi = b.beam_index.numpy()
    vxz = L.default_vecxz(b.pos[b.beam_index[1]] - b.pos[b.beam_index[0]]).numpy()
    ops.wipe(); ops.model("basic", "-ndm", 3, "-ndf", 6)
    for k, p in enumerate(pos): ops.node(k + 1, *map(float, p))
    for k, f in enumerate(b.bc_mask_dof.numpy()):
        if f.any(): ops.fix(k + 1, *[int(x) for x in f])
    for e in range(bi.shape[1]):
        ops.geomTransf("Corotational" if nonlinear else "Linear", e + 1, *map(float, vxz[e]))
        ops.element("elasticBeamColumn", e + 1, int(bi[0, e]) + 1, int(bi[1, e]) + 1, float(b.beam_A[e]), float(b.beam_E[e]),
                    float(b.beam_G[e]), float(b.beam_J[e]), float(b.beam_Iy[e]), float(b.beam_Iz[e]), e + 1)
    ops.timeSeries("Linear", 1); ops.pattern("Plain", 1, 1)
    for k, f in enumerate(b.load_vec.numpy()):
        if np.abs(f).sum() > 0: ops.load(k + 1, float(f[0]), float(f[1]), float(f[2]), 0.0, 0.0, 0.0)
    ops.system("BandGeneral"); ops.numberer("RCM"); ops.constraints("Plain")
    if nonlinear:
        ops.test("NormDispIncr", 1e-9, 50); ops.algorithm("Newton"); ops.integrator("LoadControl", 0.1)
        ops.analysis("Static")
        if ops.analyze(10) != 0: return None
    else:
        ops.integrator("LoadControl", 1.0); ops.algorithm("Linear"); ops.analysis("Static")
        if ops.analyze(1) != 0: return None
    fl = torch.tensor(np.array([ops.eleResponse(e + 1, "localForce") for e in range(bi.shape[1])]))
    return L.basic_from_local_torch(fl)


def utilisation(b, qb):
    A, Iy, Iz = b.beam_A.double(), b.beam_Iy.double(), b.beam_Iz.double()
    Sy, Sz = Iy / (0.5 * torch.sqrt(12 * Iy / A)), Iz / (0.5 * torch.sqrt(12 * Iz / A))
    un = qb[:, 0].abs() / A
    ui = qb[:, 2].abs() / Sy + qb[:, 4].abs() / Sz
    uj = qb[:, 3].abs() / Sy + qb[:, 5].abs() / Sz
    return torch.maximum(ui, uj) + un


def structure(seed):
    r = np.random.default_rng(seed)
    n = int(r.integers(10, 21)); Lsp = r.uniform(20, 60); f = Lsp * r.uniform(0.1, 0.4)
    x = np.linspace(0, Lsp, n + 1); z = 4 * f * x * (Lsp - x) / Lsp ** 2
    pos = np.stack([x, np.zeros(n + 1), z], 1)
    bc = np.zeros((n + 1, 6)); bc[:, [1, 3, 5]] = 1.0; bc[[0, n], 0] = 1.0; bc[[0, n], 2] = 1.0
    A = 2e-2 * np.exp(r.normal(0, 0.3) + r.normal(0, 0.25, n)); I = A ** 2 / 12 * r.uniform(1, 3, n)
    w = 1 + r.uniform(0, 0.6) * np.sin(2 * np.pi * x / Lsp + r.uniform(0, 2 * np.pi)) + r.normal(0, 0.1, n + 1)
    load = np.zeros((n + 1, 6)); load[1:n, 2] = -np.abs(w[1:n])
    t = lambda a: torch.tensor(np.asarray(a))
    b = types.SimpleNamespace(pos=t(pos), beam_index=t(np.stack([np.arange(n), np.arange(1, n + 1)])),
                              member_index=torch.zeros(2, 0, dtype=torch.long), beam_A=t(A), beam_E=t(E0 * np.ones(n)),
                              beam_G=t(E0 / 2.6 * np.ones(n)), beam_Iy=t(I), beam_Iz=t(I.copy()), beam_J=t(I.copy()),
                              member_A=torch.zeros(0, dtype=torch.float64), member_E=torch.zeros(0, dtype=torch.float64),
                              load_vec=t(load), bc_mask_dof=t(bc))
    q = fe(b, False)
    S = float(np.sqrt(np.diff(x) ** 2 + np.diff(z) ** 2).sum())
    ncr = np.pi ** 2 * E0 * np.median(I) / (0.5 * S) ** 2
    rho = 10 ** r.uniform(-2.3, -0.22)
    b.load_vec = b.load_vec * (rho * ncr / float(q[:, 0].abs().max()))
    b.rho = rho
    return b


def solve_both(b):
    ql, qn = fe(b, False), fe(b, True)
    if qn is None or not torch.isfinite(qn).all(): return False
    b.q = {0: ql, 1: qn}
    Ml = ql[:, 2:].abs().max(); Mn = qn[:, 2:].abs().max()
    b.amp = float(Mn / Ml.clamp(min=1e-30))
    return 0.2 < b.amp < 6.0


def edited(b, e):
    c = types.SimpleNamespace(**vars(b))
    for k in ("beam_Iy", "beam_Iz", "beam_J"):
        v = getattr(b, k).clone(); v[e] *= 2.0; setattr(c, k, v)
    return c if solve_both(c) else None


def collate(items, dev):
    off = 0; bi, pos, batch, q, flag = [], [], [], [], []
    keys = ("beam_A", "beam_E", "beam_G", "beam_Iy", "beam_Iz", "beam_J", "load_vec", "bc_mask_dof")
    for g, (b, fl) in enumerate(items):
        bi.append(b.beam_index + off); pos.append(b.pos); q.append(b.q[fl]); flag.append(fl)
        batch.append(torch.full((b.pos.shape[0],), g, dtype=torch.long)); off += b.pos.shape[0]
    B = types.SimpleNamespace(beam_index=torch.cat(bi, 1).to(dev), member_index=torch.zeros(2, 0, dtype=torch.long, device=dev),
                              pos=torch.cat(pos).float().to(dev), batch=torch.cat(batch).to(dev), q=torch.cat(q).float().to(dev),
                              member_A=torch.zeros(0, device=dev), member_E=torch.zeros(0, device=dev),
                              nl_flag=torch.tensor(flag, dtype=torch.float, device=dev))
    for k in keys: setattr(B, k, torch.cat([getattr(b, k) for b, _ in items]).float().to(dev))
    return B


def loss_fn(m, B):
    o = m.forward_all(B)
    sF, Lref, _ = L.graph_scales(B)
    gm = L.graph_of_members(B)
    sc = torch.cat([sF[gm].unsqueeze(-1), (sF * Lref)[gm].unsqueeze(-1).expand(-1, 5)], -1)
    return torch.nn.functional.smooth_l1_loss(o["beam"] / sc, B.q / sc, beta=0.01)


def train(items, d_glob, epochs, d, dev, tag):
    m = L.GNNForceL(d=d, global_mode="vnode", d_glob=d_glob).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs); t0 = time.time()
    for ep in range(epochs):
        m.train(); perm = np.random.default_rng(ep).permutation(len(items)); tot = 0.0
        for k in range(0, len(items), 16):
            l = loss_fn(m, collate([items[j] for j in perm[k:k + 16]], dev)); opt.zero_grad(); l.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); tot += float(l)
        sched.step()
        if ep % 10 == 9 or ep == epochs - 1:
            print(f"{tag} ep {ep + 1} loss {tot / (len(items) / 16):.5f} ({time.time() - t0:.0f}s)", flush=True)
    return m.eval()


def err(b, qp, fl, member=None):
    uf, up = utilisation(b, b.q[fl]), utilisation(b, qp)
    d = (up - uf).abs() / uf.max()
    return float(d[member]) if member is not None else float(d.quantile(0.9))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
    ap.add_argument("--n_train", type=int, default=2000); ap.add_argument("--n_test", type=int, default=300)
    ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--d", type=int, default=128)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"; t0 = time.time()

    def build(n, seed0):
        out, s = [], seed0
        while len(out) < n:
            b = structure(s); s += 1
            if solve_both(b): out.append(b)
        return out, s - seed0
    train_s, tried = build(a.n_train, 10_000)
    test_s, _ = build(a.n_test, 900_000)
    rng = np.random.default_rng(1); tests = []
    for b in test_s:
        e = int(rng.integers(b.beam_index.shape[1])); be = edited(b, e)
        if be is not None: tests.append((b, be, e))
    amps = np.array([b.amp for b, _, _ in tests])
    print(f"data {time.time() - t0:.0f}s; train accepted {a.n_train}/{tried}; test with edit {len(tests)}; "
          f"amplification median {np.median(amps):.2f}, P90 {np.quantile(amps, .9):.2f}, max {amps.max():.2f}", flush=True)
    bins = {"amp<1.05": amps < 1.05, "1.05-1.3": (amps >= 1.05) & (amps < 1.3), "amp>=1.3": amps >= 1.3, "all": amps > 0}

    models = {"LIN": train([(b, 0) for b in train_s], 0, a.epochs, a.d, dev, "LIN"),
              "NL": train([(b, 1) for b in train_s], 2, a.epochs, a.d, dev, "NL"),
              "BOTH": train([(b, f) for b in train_s for f in (0, 1)], 2, a.epochs, a.d, dev, "BOTH")}

    def pred(m, b, fl):
        with torch.no_grad():
            return m.forward_all(collate([(b, fl)], dev))["beam"].double().cpu()
    rows = {"linear FE as nonlinear (no learning)": lambda b, fl: b.q[0],
            "LIN -> linear truth": None, "LIN -> nonlinear truth": None, "NL -> nonlinear truth": None,
            "BOTH -> linear truth": None, "BOTH -> nonlinear truth": None}
    spec = {"linear FE as nonlinear (no learning)": (None, 1, 0), "LIN -> linear truth": ("LIN", 0, 0),
            "LIN -> nonlinear truth": ("LIN", 1, 0), "NL -> nonlinear truth": ("NL", 1, 1),
            "BOTH -> linear truth": ("BOTH", 0, 0), "BOTH -> nonlinear truth": ("BOTH", 1, 1)}
    res = {}
    for name, (mk, truth, flag) in spec.items():
        o, ed = [], []
        for b, be, e in tests:
            if mk is None:
                qp, qpe = b.q[0], be.q[0]
            else:
                qp, qpe = pred(models[mk], b, flag), pred(models[mk], be, flag)
            o.append(err(b, qp, truth)); ed.append(err(be, qpe, truth, e))
        o, ed = np.array(o), np.array(ed)
        res[name] = {k: {"n": int(msk.sum()), "ordinary_median": float(np.median(o[msk])) if msk.any() else None,
                         "ordinary_P90": float(np.quantile(o[msk], .9)) if msk.any() else None,
                         "edit_P90": float(np.quantile(ed[msk], .9)) if msk.any() else None} for k, msk in bins.items()}
        r = res[name]
        print(f"{name:38s} | all: ord med {r['all']['ordinary_median']:.3f} P90 {r['all']['ordinary_P90']:.3f} edit P90 {r['all']['edit_P90']:.3f}"
              + "".join(f" | {k}: ord P90 {r[k]['ordinary_P90']:.3f}" for k in list(bins)[:3] if r[k]['n']), flush=True)
    json.dump({"args": vars(a), "n_tests": len(tests), "bin_counts": {k: int(v.sum()) for k, v in bins.items()},
               "amp": {"median": float(np.median(amps)), "P90": float(np.quantile(amps, .9))}, "results": res},
              open(os.path.join(a.out, "pilot_nl_results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
