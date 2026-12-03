"""diag12 Part C (training side): CPU time and peak memory of one optimiser step, LOADLIN vs the unit-response route with
gradient (unitsuper_core_L.UnitSuper, as code/real_unitsuper_L.py with --us_chunk 0), versus loaded nodes per item.
  python code/diag12_Ctrain_L.py                       driver: runs every config in a fresh subprocess, writes the json
  python code/diag12_Ctrain_L.py --one ROUTE NAME K    one config (prints one json line)
Step = forward on a mini-batch of 16 items (copies of one het test graph, each with K loaded nodes, downward loads at K
loadable nodes spread evenly), loss = mean squared prediction / s_F^2 (stand-in for the label loss: same graph of
operations up to the loss; the label loss's own cost is not included), backward, grad-clip 1.0, AdamW step (as
real_force_L). Model in train mode, float32, CPU, --threads torch threads. Warm-up 1 step, then the median of --steps steps.
Peak memory = ru_maxrss of the subprocess after the steps minus RSS just before the first step (MB; includes the
allocator's retained memory; indicative). Models: LOADLIN la1 seed 0 / unit-load F0 seed 0 weights (values irrelevant).
Output: pilot_L/diag12/C_train.json
"""
import argparse, json, os, subprocess, sys, time, types, resource
ap = argparse.ArgumentParser(); ap.add_argument("--one", nargs=3); ap.add_argument("--threads", type=int, default=4); ap.add_argument("--steps", type=int, default=5)
A = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__)); Y2R = os.path.dirname(HERE)


def rss_mb():
    with open("/proc/self/status") as f:
        for l in f:
            if l.startswith("VmRSS"): return int(l.split()[1]) / 1e3


if A.one:
    import numpy as np
    sys.path.insert(0, HERE)
    import diag12_common_L as D
    C = D.C; torch = C.torch; C.set_threads(A.threads); torch.set_grad_enabled(True)
    import unitsuper_core_L as USC, pickle
    route, name, K = A.one[0], A.one[1], A.one[2]
    fam, which = name.split("_")
    Dd = pickle.load(open(f"{Y2R}/pilot_L/multiload/test_het_{fam}.pkl", "rb"))["graphs"][:100]
    ns = np.array([C.load(G["file"]).pos.shape[0] for G in Dd]); o = np.argsort(ns, kind="stable")
    b = C.load(Dd[o[len(o) // 2] if which == "median" else o[-1]]["file"]); ld = C.loadable(b); n = b.pos.shape[0]
    k = len(ld) if K == "all" else int(K)
    if k > len(ld): print(json.dumps(dict(skip=True))); sys.exit()
    sel = ld[np.unique(np.round(np.linspace(0, len(ld) - 1, k)).astype(int))]
    rng = np.random.default_rng(0); items = []
    for _ in range(16):
        c = types.SimpleNamespace(**vars(b)); X = np.zeros((n, 6)); X[sel, 2] = -rng.uniform(1e4, 1e5, len(sel)); c.load_vec = torch.tensor(X); items.append(c)
    m, _ = D.load_model(D.MODELS["LOADLIN_s0" if route == "LOADLIN" else "F0unit_s0"]); m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=1e-4)
    US = USC.UnitSuper(("beam_A", "beam_E", "beam_G", "beam_Iy", "beam_Iz", "beam_J", "member_A", "member_E", "load_vec", "bc_mask_dof"), "cpu", chunk=0)
    sF = [float(it.load_vec[:, :3].norm(dim=-1).max()) for it in items]

    def step():
        if route == "LOADLIN":
            o = m.forward_all(C.collate(items)); Mt, Mb = b.member_index.shape[1], b.beam_index.shape[1]
            preds = [(o["truss"][i * Mt:(i + 1) * Mt].double(), o["beam"][i * Mb:(i + 1) * Mb].double()) for i in range(16)]
        else:
            preds = US.predict(m, items)
        l = torch.stack([(t.pow(2).sum() + q.pow(2).sum()) / s ** 2 for (t, q), s in zip(preds, sF)]).mean()
        opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()

    r0 = rss_mb(); step(); ts = []
    for _ in range(A.steps):
        t = time.perf_counter(); step(); ts.append(time.perf_counter() - t)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e3
    print(json.dumps(dict(route=route, name=name, k=k, n=n, n_ld=len(ld), unit_graphs_per_step=16 * (k if route != "LOADLIN" else 1),
                          step_ms_median=1e3 * float(np.median(ts)), step_ms_all=[1e3 * x for x in ts], rss_before_MB=r0, peak_rss_MB=peak,
                          peak_minus_before_MB=peak - r0)))
    sys.exit()

out = []; env = dict(os.environ)
for name in ("girder_median", "girder_largest", "vierendeel_median", "arch_median"):
    for K in ("1", "2", "4", "8", "16", "all"):
        for route in ("LOADLIN", "F0unit"):
            p = subprocess.run([sys.executable, __file__, "--one", route, name, K, "--threads", str(A.threads), "--steps", str(A.steps)],
                               capture_output=True, text=True, env=env)
            line = [l for l in p.stdout.splitlines() if l.startswith("{")]
            if not line: print("FAILED", route, name, K, p.stderr[-2000:], flush=True); continue
            r = json.loads(line[-1])
            if r.get("skip"): continue
            out.append(r); print(route, name, K, f"{r['step_ms_median']:.0f} ms, +{r['peak_minus_before_MB']:.0f} MB", flush=True)
json.dump(dict(args=vars(A), doc=__doc__, results=out), open(f"{Y2R}/pilot_L/diag12/C_train.json", "w"), indent=1)
