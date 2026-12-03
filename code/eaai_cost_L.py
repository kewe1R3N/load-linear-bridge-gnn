"""EAAI v1 (spec v1.1 sec. 5.7): inference and training cost. Script + smoke test only; the formal timing must be
run on an otherwise idle machine (the numbers of a smoke run are not results).

  python code/eaai_cost_L.py --data PKL [...] --ckpt_L L.pt --ckpt_U U.pt --out cost.json [--Q 1,10,50,200]
         [--threads 4] [--train 1] [--steps 5] [--smoke]
  python code/eaai_cost_L.py --one_train ROUTE PKL GIDX ... (internal: one training-step config in a fresh subprocess)

Structures: per data pickle, the structure of median node count and the largest (as code/diag12_C_L.py); state as stored
(unedited graph). Timings: median of repeats after one warm-up (time.perf_counter, ms); torch threads fixed.
Inference routes (diag12_C_L.py, Q load cases = random downward loads on all loadable deck nodes):
  1 L_direct      Q x (collate + forward_all), one case per call
  2 L_batched     collate once + forward_multi(b, F[Q]) (structure stream once)
  3 L_influence   set-up: structure + load stream on the n_ld unit loads -> H; per case float64 H @ f
  4 UJ_basis      set-up: unit responses of the plain F0 network (U or J checkpoint) on all loadable nodes; per case H @ f
  5 FE_direct     set-up: assemble + SuperLU + recovery matrix S (cost_multiload_L.build_S, extracted verbatim);
                  per case back-substitution (Q right-hand sides in one call) + S @ U
  (5b FE_influence: set-up 5 + n_ld back-substitutions; per case G @ f)
  Every route is timed IN TOTAL at every Q (set-up included), not extrapolated.
Training step (C-train of diag12, but with the REAL loss): mini-batch of 16 real load cases of one structure from the data
pickle (its stored cases with their FE labels tN, qb), loss = real_force_L.label_loss (loss B: SmoothL1 in load-normalised
units + utilisation term; sc from s_F of the case as in real_force_L training), backward, grad-clip 1.0, AdamW step.
  L : forward_all of GNNLoadLin;  J : unitsuper_core_L.UnitSuper.predict (combined unit responses, gradient through
  every unit response, chunk 0), i.e. the loss on the superposed prediction.
  Reported: step time (median of --steps after one warm-up), peak RSS increase in a fresh subprocess, loaded nodes per item.
"""
import argparse, ast, json, os, resource, subprocess, sys, time, types
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))


def med(fn, reps):
    fn(); ts = []
    for _ in range(reps):
        t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
    return 1e3 * float(np.median(ts))


def rss_mb():
    with open("/proc/self/status") as f:
        for l in f:
            if l.startswith("VmRSS"): return int(l.split()[1]) / 1e3


def pick(C, path, root, smoke):
    import pickle
    Dd = pickle.load(open(C.guard(path), "rb"))["graphs"]
    bs = [C.load_npz(C.resolve_file(G["file"], root)) for G in Dd]; ns = np.array([b.pos.shape[0] for b in bs]); o = np.argsort(ns, kind="stable")
    sel = [("median", int(o[len(o) // 2]))] + ([] if smoke else [("largest", int(o[-1]))])
    return [(f"{os.path.basename(path)[:-4]}_{w}", i, Dd[i], bs[i]) for w, i in sel]


def one_train(A):
    import eaai_evalcore_L as C
    import pickle, unitsuper_core_L as USC
    torch = C.torch; torch.set_num_threads(A.threads); torch.set_grad_enabled(True); RF = C.RF
    route, path, gi = A.one_train[0], A.one_train[1], int(A.one_train[2])
    G = pickle.load(open(C.guard(path), "rb"))["graphs"][gi]; b = C.load_npz(C.resolve_file(G["file"], A.root))
    S = G["states"]["base"] if "base" in G["states"] else None
    s = b if S is not None else C.edited(b, G["e"]); S = S if S is not None else G["states"]["edit"]
    rs = np.random.default_rng(0); idx = rs.choice(len(S["Fz"]), 16, replace=len(S["Fz"]) < 16); items = []
    for k in idx:
        c = types.SimpleNamespace(**vars(s)); X = np.zeros((s.pos.shape[0], 6)); X[:, 2] = S["Fz"][k]; c.load_vec = torch.tensor(X)
        c.tN = torch.tensor(S["tN"][k]).double(); c.qb = torch.tensor(S["qb"][k]).double()
        sF, Lref, _ = C.L.graph_scales(C.collate([c])); c.sc = torch.tensor(np.sqrt(C.FM.component_scale(c, float(sF[0]), float(Lref[0])) ** 2))
        items.append(c)
    ck = A.ckpt_L if route == "L" else A.ckpt_U
    m = C.load_model("L" if route == "L" else "J", ck); m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=1e-4)
    US = USC.UnitSuper(RF["KEYS"], "cpu", chunk=0)

    def step():
        if route == "L":
            preds = RF["predict"](m, items)
        else:
            preds = US.predict(m, items)
        l = RF["label_loss"](items, preds)
        opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); return float(l)

    r0 = rss_mb(); l0 = step(); ts = []
    for _ in range(A.steps):
        t = time.perf_counter(); step(); ts.append(time.perf_counter() - t)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e3
    print(json.dumps(dict(route=route, src=os.path.basename(path), gidx=gi, nodes=int(s.pos.shape[0]),
                          loaded_nodes_per_item=[int((it.load_vec[:, 2] != 0).sum()) for it in items], first_loss=l0,
                          step_ms_median=1e3 * float(np.median(ts)), step_ms_all=[1e3 * x for x in ts], peak_minus_before_MB=peak - r0)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", nargs="*", default=[]); ap.add_argument("--ckpt_L", required=True); ap.add_argument("--ckpt_U", required=True)
    ap.add_argument("--out", default=""); ap.add_argument("--root", default="/home/kewei/FEA"); ap.add_argument("--Q", default="1,10,50,200")
    ap.add_argument("--threads", type=int, default=4); ap.add_argument("--train", type=int, default=1); ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--one_train", nargs=3)
    A = ap.parse_args()
    if A.one_train: return one_train(A)
    import eaai_evalcore_L as C
    import scipy.sparse.linalg as spla, unitsuper_core_L as USC
    torch = C.torch; torch.set_num_threads(A.threads)
    rr = C.RunRecord(__file__, A, extra_code=("eaai_cost_L.py", "cost_multiload_L.py", "unitsuper_core_L.py"))
    _src = open(f"{HERE}/cost_multiload_L.py").read()
    _fn = next(n for n in ast.parse(_src).body if isinstance(n, ast.FunctionDef) and n.name == "build_S")
    _g = dict(np=np, torch=torch, types=types, BL=C.BL, L=C.L); exec(compile(ast.Module([_fn], []), "cost_multiload_L.build_S", "exec"), _g); build_S = _g["build_S"]

    def run():
        files = C.data_files(A.data); rr.set_data(files)
        QS = [int(x) for x in A.Q.split(",")]; reps = 3 if A.smoke else 10
        mL = C.load_model("L", A.ckpt_L); mU = C.load_model("U", A.ckpt_U)
        res = []; t00 = time.time()
        for path in files:
            for name, gi, G, b in pick(C, path, A.root, A.smoke):
                ld = C.loadable(b); n = b.pos.shape[0]; nld = len(ld); fr = C.BL.free_dofs(b)
                R = dict(name=name, gidx=gi, nodes=n, n_loadable=nld, free_dof=int(len(fr)), routes={})
                rng = np.random.default_rng(0); FZ = np.zeros((max(QS), n)); FZ[:, ld] = -rng.uniform(0, 1e5, (max(QS), nld))

                def item(fz):
                    c = types.SimpleNamespace(**vars(b)); X = np.zeros((n, 6)); X[:, 2] = fz; c.load_vec = torch.tensor(X); return c
                its = [item(FZ[i]) for i in range(max(QS))]
                Fu = torch.zeros(nld, n, 3); Fu[torch.arange(nld), torch.as_tensor(ld), 2] = -1.0

                def rhs(Fs):
                    X = np.zeros((len(Fs), n, 6)); X[:, :, 2] = Fs; return np.ascontiguousarray(X.reshape(len(Fs), -1)[:, fr].T)
                E = np.zeros((nld, n)); E[np.arange(nld), ld] = -1.0
                with torch.no_grad():
                    for Q in QS:
                        Aq = -FZ[:Q, ld].T
                        FQ = torch.zeros(Q, n, 3); FQ[:, :, 2] = torch.tensor(FZ[:Q], dtype=torch.float32)

                        def r_direct(): [mL.forward_all(C.collate([its[i]])) for i in range(Q)]
                        def r_batched(): mL.forward_multi(C.collate([b]), FQ)
                        def r_infl():
                            S_ = mL.structure(C.collate([b])); o = mL.loads(S_, Fu)
                            H = np.concatenate([o["truss"].double().numpy().reshape(nld, -1), o["beam"].double().numpy().reshape(nld, -1)], 1)
                            return H.T @ Aq
                        US = USC.UnitSuper(C.RF["KEYS"], "cpu", chunk=0)
                        def r_basis():
                            itU = item(np.where(np.isin(np.arange(n), ld), -1.0, 0.0)); Ht, Hb = US.unit_responses(mU, [itU])[0]
                            return np.concatenate([Ht.numpy(), Hb.reshape(nld, -1).numpy()], 1).T @ Aq
                        def r_fe():
                            lu = spla.splu(C.BL.assemble(b)[fr][:, fr].tocsc()); Sf = build_S(b)[:, fr].tocsr(); return Sf @ lu.solve(rhs(FZ[:Q]))
                        def r_fe_infl():
                            lu = spla.splu(C.BL.assemble(b)[fr][:, fr].tocsc()); Sf = build_S(b)[:, fr].tocsr(); Gm = Sf @ lu.solve(rhs(E)); return Gm @ Aq
                        r = {}
                        for nm, fn in (("1_L_direct", r_direct), ("2_L_batched", r_batched), ("3_L_influence", r_infl), ("4_UJ_basis", r_basis),
                                       ("5_FE_direct", r_fe), ("5b_FE_influence", r_fe_infl)):
                            r[nm] = med(fn, 3 if (Q >= 50 and nm == "1_L_direct") else reps)
                        R["routes"][Q] = r
                    # consistency checks (not timing)
                    o = mL.forward_multi(C.collate([b]), torch.tensor(np.stack([np.zeros((5, n)), np.zeros((5, n)), FZ[:5]], -1), dtype=torch.float32))
                    d5 = np.concatenate([o["truss"].double().numpy().reshape(5, -1), o["beam"].double().numpy().reshape(5, -1)], 1)
                    Aq = -FZ[:5, ld].T
                    S_ = mL.structure(C.collate([b])); oo = mL.loads(S_, Fu)
                    H = np.concatenate([oo["truss"].double().numpy().reshape(nld, -1), oo["beam"].double().numpy().reshape(nld, -1)], 1)
                    R["check_L_influence_vs_batched_maxrel"] = float(np.abs(H.T @ Aq - d5.T).max() / np.abs(d5).max())
                    lu = spla.splu(C.BL.assemble(b)[fr][:, fr].tocsc()); Sf = build_S(b)[:, fr].tocsr()
                    Ufe = Sf @ lu.solve(rhs(FZ[:5])); Gm = Sf @ lu.solve(rhs(E))
                    R["check_FE_influence_vs_direct_maxrel"] = float(np.abs(Gm @ Aq - Ufe).max() / np.abs(Ufe).max())
                if A.train:
                    R["train"] = {}
                    for route in ("L", "J"):
                        p = subprocess.run([sys.executable, __file__, "--one_train", route, path, str(gi), "--ckpt_L", A.ckpt_L, "--ckpt_U", A.ckpt_U,
                                            "--threads", str(A.threads), "--steps", str(A.steps), "--root", A.root], capture_output=True, text=True)
                        line = [l for l in p.stdout.splitlines() if l.startswith("{")]
                        R["train"][route] = json.loads(line[-1]) if line else dict(failed=True, stderr=p.stderr[-2000:])
                res.append(R)
                print(json.dumps(dict(name=name, nodes=n, nld=nld, routes=R["routes"],
                                      train={k: v.get("step_ms_median") for k, v in R.get("train", {}).items()},
                                      checks=[R["check_L_influence_vs_batched_maxrel"], R["check_FE_influence_vs_direct_maxrel"]])), f"{time.time() - t00:.0f}s", flush=True)
        out = dict(doc=__doc__, args=vars(A), torch_threads=torch.get_num_threads(), smoke=A.smoke,
                   note="indicative only unless run on an idle machine", results=res)
        if A.out:
            os.makedirs(os.path.dirname(os.path.abspath(A.out)), exist_ok=True); json.dump(out, open(A.out, "w"), indent=1, default=float)
            rr.rec["output"] = os.path.abspath(A.out); print("saved", A.out)
    C.run_guarded(rr, run)


if __name__ == "__main__":
    main()
