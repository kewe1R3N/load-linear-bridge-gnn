"""FE direct-solve vs model-L inference timing reference (new file; no training, no existing file edited).

Structures: the first --n ds2 TRAINING structures (truss_train, sorted) of each family (arch, girder, vierendeel) and set
(homog, het); sealed splits are refused (eaai2_common_L.guard_v2). Load cases per structure: built exactly as the development
set builder does (eaai2_build_dev_L.job -> eaai2_loads_L.dev_cases with groups main,dead,dlsw,d13,challenge,unseen,hl93,
design-tied magnitudes, real dead load, K = 12 HL-93 cases; 217-225 cases), unedited (base) sections:
  single  = 1 case  (the first case: patch-sweep position 1)
  sweep40 = the 40 moving-load positions (sw_patch 20 + sw_axle2 20) = the VAL envelope workload
  all     = every case of the evaluation set (225 for most structures)

FE (the solver of the label pipeline): build_multiload_L.fe_multi = baselines_L.assemble (12x12 / 6x6 element matrices built
with torch float64, global sparse CSC via scipy) restricted to the free DOFs -> scipy.sparse.linalg.splu (SuperLU, sequential;
default COLAMD ordering) -> lu.solve with all right-hand sides at once -> member forces per case with models_L.element_forces /
basic_from_local_torch (torch float64, loop over cases). This is the code that produced the dev / training-sampler labels; the
stored file labels came from the generators' own FE (arch19_fe_L.FE, also scipy splu). Timed phases: assemble, factorise,
solve, force recovery; total = their sum (factorise once, many right-hand sides).

Model L: GNNLoadLin (eaai2_common_L.build_model('L')), checkpoint from --ckpt or the selected checkpoint of --run
(validation.json, SHA-256 re-checked). Per workload, one structure at a time, every case of the workload as one batch
(Predictor.forward route): total = build item copies + collate (host -> device) + forward + outputs to host float64;
fwd = forward only. Batch-of-structures mode: --big_batch structures x 1 case per forward, time per structure.
CUDA: torch.cuda.synchronize() before every start and stop; --warmup forward passes before timing; best of --reps per value.

  CUDA_VISIBLE_DEVICES="" python code/eaai2_fe_timing_L.py --run eaai_v2/checkpoints/L_R2_e75_lr0.0003_s0 --device cpu \
      --threads 4 --n 50 --out eaai_v2/results/fe_timing/cpu
  python code/eaai2_fe_timing_L.py --run eaai_v2/checkpoints/L_R2_e75_lr0.0003_s0 --device cuda --parts nn --n 50 \
      --out eaai_v2/results/fe_timing/cuda          # later, GPU idle
Outputs: <out>/fe_timing.json (per structure rows + summary), <out>/fe_timing.md (table).
"""
import argparse, glob, json, os, platform, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
FAMS = ("arch", "girder", "vierendeel"); SETS = (("homog", ""), ("het", "_het"))
GROUPS = "main,dead,dlsw,d13,challenge,unseen,hl93"


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="/home/kewei/FEA_ds2"); ap.add_argument("--n", type=int, default=50, help="structures per family and set (FE)")
    ap.add_argument("--n_nn", type=int, default=None, help="structures per family and set for the network (default --n)")
    ap.add_argument("--parts", default="fe,nn"); ap.add_argument("--device", default="cpu"); ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--run", default=""); ap.add_argument("--ckpt", default=""); ap.add_argument("--model", default="L")
    ap.add_argument("--big_batch", type=int, default=32); ap.add_argument("--warmup", type=int, default=3); ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--out", required=True)
    return ap.parse_args()


def main():
    A = parse(); A.n_nn = A.n if A.n_nn is None else A.n_nn; parts = A.parts.split(",")
    if A.device == "cpu": os.environ["CUDA_VISIBLE_DEVICES"] = ""
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    import numpy as np, torch, scipy, scipy.sparse.linalg as spla
    import eaai2_common_L as EC, eaai2_evalcore_L as C
    import build_multiload_L as BM                          # sets CUDA_VISIBLE_DEVICES="" if unset -> restore
    if cvd is None: os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    else: os.environ["CUDA_VISIBLE_DEVICES"] = cvd
    import loadcases_L as LC, eaai2_loads_L as V2, ds2_loads_L as DL, diag13_common_L as D13, ds2_hl93eval_L as HE
    C.init("true", A.device, A.threads); torch.set_num_threads(A.threads); L, BL = C.L, C.BL
    cuda = A.device.startswith("cuda")
    sync = (lambda: torch.cuda.synchronize()) if cuda else (lambda: None)
    os.makedirs(A.out, exist_ok=True)

    # ------------------------------------------------------------ model
    m = None; ck = None
    if "nn" in parts:
        ck = A.ckpt
        if A.run:
            V = json.load(open(os.path.join(A.run, "validation.json"))); ck = V["selected"]["ckpt"]
            assert EC.sha256_file(ck) == V["selected"]["sha256"], "selected checkpoint hash mismatch"
        assert ck, "--ckpt or --run needed for the network part"
        m = EC.build_model(A.model); m.load_state_dict(torch.load(ck, map_location="cpu")); m = m.to(A.device).eval()

    # ------------------------------------------------------------ structures and cases
    S = []
    for fam in FAMS:
        for sname, suf in SETS:
            files = sorted(glob.glob(f"{A.root}/sprint_x_{fam}{suf}/truss_train/*.npz"))[:max(A.n, A.n_nn)]
            for i, f in enumerate(files):
                EC.guard_v2(f); EC.guard_v2(os.path.realpath(f))
                z = np.load(f); b = C.load_npz(f); dk = LC.Deck(b.pos.numpy(), b.bc_mask_dof.numpy())
                P_ref = LC.check_original(dk, b.load_vec.numpy())[0]
                mir = D13.Mirror(b, np.flatnonzero(dk.loadable)); hl = HE.cases(f, K=12)
                Fz, kinds, _ = V2.dev_cases(dk, P_ref, fam, i, sname == "het", DL.prange(z), b.dead, GROUPS.split(","), mir, hl, b.bc_mask_dof.numpy())
                Fz = np.asarray(Fz, dtype=np.float64); kinds = np.array(kinds)
                sw = np.flatnonzero(np.isin(kinds, ("sw_patch", "sw_axle2"))); assert len(sw) == 40
                fr = BL.free_dofs(b)
                S.append(dict(fam=fam, set=sname, i=i, file=f, b=b, Fz=Fz, sw=sw, n_nodes=int(b.pos.shape[0]), n_beams=int(b.beam_index.shape[1]),
                              n_trusses=int(b.member_index.shape[1]), n_free=int(len(fr)), n_cases=int(len(Fz))))
    print(f"{len(S)} structures loaded", flush=True)

    def fe_run(b, Fz):
        """build_multiload_L.fe_multi with timers (identical operations)."""
        t0 = time.perf_counter()
        fr = BL.free_dofs(b); K = BL.assemble(b)[fr][:, fr].tocsc(); t1 = time.perf_counter()
        lu = spla.splu(K); t2 = time.perf_counter()
        n = b.pos.shape[0]; F = np.zeros((len(Fz), n, 6)); F[:, :, 2] = np.asarray(Fz); F = F.reshape(len(Fz), -1)[:, fr].T
        U = np.zeros((len(Fz), 6 * n)); U[:, fr] = lu.solve(np.ascontiguousarray(F)).T; t3 = time.perf_counter()
        tN, qb = [], []
        for u in U:
            ef = L.element_forces(torch.tensor(u.reshape(-1, 6)), b)
            tN.append(ef["truss_N"].double().reshape(-1).numpy()); qb.append(L.basic_from_local_torch(ef["beam_local"]).double().numpy())
        t4 = time.perf_counter()
        return dict(assemble=t1 - t0, factor=t2 - t1, solve=t3 - t2, recover=t4 - t3, total=t4 - t0, nnz=int(K.nnz)), (np.array(tN), np.array(qb))

    def nn_run(b, Fz):
        sync(); t0 = time.perf_counter()
        items = []
        for fz in Fz:
            c = C.types.SimpleNamespace(**vars(b)); X = np.zeros((len(fz), 3)); X[:, 2] = fz; c.load_vec = torch.tensor(X); items.append(c)
        B = C.collate(items); sync(); t1 = time.perf_counter()
        with torch.no_grad():
            o = m.forward_all(B)
        sync(); t2 = time.perf_counter()
        tN, qb = o["truss"].double().cpu(), o["beam"].double().cpu(); t3 = time.perf_counter()
        return dict(prep=t1 - t0, fwd=t2 - t1, total=t3 - t0)

    def best(fn, *a):
        rs = [fn(*a) for _ in range(A.reps)]
        return {k: (min(r[k] for r in rs) if isinstance(rs[0][k], float) else rs[0][k]) for k in rs[0]}

    WL = (("single", lambda s: s["Fz"][:1]), ("sweep40", lambda s: s["Fz"][s["sw"]]), ("all", lambda s: s["Fz"]))
    rows = []
    # FE check: timed path == build_multiload_L.fe_multi
    if "fe" in parts:
        s0 = S[0]; _, (tN, qb) = fe_run(s0["b"], s0["Fz"][:5]); tN2, qb2 = BM.fe_multi(s0["b"], s0["Fz"][:5])
        ref = max(np.abs(qb2).max(), 1.0); fe_check = float(max(np.abs(qb - qb2).max(), np.abs(tN - tN2).max() if tN.size else 0) / ref)
        print(f"FE timed path vs build_multiload_L.fe_multi: max rel diff {fe_check:.2e} (fe_multi returns float32)", flush=True)
    else:
        fe_check = None
    if "nn" in parts:
        for _ in range(A.warmup):
            for w, sel in WL: nn_run(S[0]["b"], sel(S[0]))
    t_all = time.time()
    for k, s in enumerate(S):
        r = {x: s[x] for x in ("fam", "set", "i", "file", "n_nodes", "n_beams", "n_trusses", "n_free", "n_cases")}
        for w, sel in WL:
            if "fe" in parts and s["i"] < A.n: r["fe_" + w] = best(lambda b, F: fe_run(b, F)[0], s["b"], sel(s))
            if "nn" in parts and s["i"] < A.n_nn: r["nn_" + w] = best(nn_run, s["b"], sel(s))
        rows.append(r)
        if k % 25 == 0: print(f"{k + 1}/{len(S)} ({time.time() - t_all:.0f}s)", flush=True)

    # batch of structures, 1 case each (per-structure time)
    bb = {}
    if "nn" in parts:
        for fam in FAMS:
            for sname, _ in SETS:
                ss = [s for s in S if s["fam"] == fam and s["set"] == sname and s["i"] < A.n_nn]
                per = []
                for j in range(0, len(ss) - A.big_batch + 1, A.big_batch) or [0]:
                    ch = ss[j:j + A.big_batch]
                    if not ch: continue
                    def run_bb(ch=ch):
                        items = []
                        sync(); t0 = time.perf_counter()
                        for s in ch:
                            c = C.types.SimpleNamespace(**vars(s["b"])); X = np.zeros((s["n_nodes"], 3)); X[:, 2] = s["Fz"][0]; c.load_vec = torch.tensor(X); items.append(c)
                        with torch.no_grad():
                            o = m.forward_all(C.collate(items))
                        sync(); o["beam"].double().cpu(); return dict(total=(time.perf_counter() - t0) / len(ch))
                    run_bb()
                    per.append(best(run_bb)["total"])
                bb[f"{sname}_{fam}"] = dict(batch=min(A.big_batch, len(ss)), per_structure_s=per)

    # ------------------------------------------------------------ summary
    def q(v):
        v = np.asarray(v, dtype=float)
        return dict(median=float(np.median(v)), p90=float(np.quantile(v, .9)), n=int(len(v))) if len(v) else None
    summ = {}
    for fam in FAMS:
        for sname, _ in SETS:
            R = [r for r in rows if r["fam"] == fam and r["set"] == sname]; d = {}
            for x in ("n_nodes", "n_beams", "n_trusses", "n_free", "n_cases"): d[x] = q([r[x] for r in R])
            for w, _ in WL:
                for p in ("fe", "nn"):
                    RR = [r[f"{p}_{w}"] for r in R if f"{p}_{w}" in r]
                    if RR: d[f"{p}_{w}"] = {k: q([x[k] for x in RR]) for k in RR[0] if isinstance(RR[0][k], float)}
                both = [r for r in R if f"fe_{w}" in r and f"nn_{w}" in r]
                if both: d[f"ratio_{w}"] = q([r[f"fe_{w}"]["total"] / r[f"nn_{w}"]["total"] for r in both])
            if f"{sname}_{fam}" in bb and bb[f"{sname}_{fam}"]["per_structure_s"]:
                d["nn_single_bigbatch"] = q(bb[f"{sname}_{fam}"]["per_structure_s"]); d["nn_single_bigbatch"]["batch"] = bb[f"{sname}_{fam}"]["batch"]
            summ[f"{sname}_{fam}"] = d
    try:
        from threadpoolctl import threadpool_info
        tp = [dict(api=x.get("user_api"), lib=x.get("internal_api"), threads=x.get("num_threads")) for x in threadpool_info()]
    except Exception:
        tp = None
    env = dict(host=platform.node(), cpu=platform.processor(), python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
               torch=torch.__version__, torch_threads=torch.get_num_threads(), omp_num_threads=os.environ.get("OMP_NUM_THREADS"),
               threadpools=tp, device=A.device, gpu=torch.cuda.get_device_name(0) if cuda else None)
    res = dict(args=vars(A), ckpt=ck, ckpt_sha256=EC.sha256_file(ck) if ck else None, fe_solver=(
        "build_multiload_L.fe_multi: baselines_L.assemble (torch float64 element matrices, scipy CSC) -> scipy.sparse.linalg.splu "
        "(SuperLU, sequential, COLAMD) on free DOFs -> lu.solve(all RHS) -> models_L.element_forces per case"),
        fe_check_vs_fe_multi=fe_check, env=env, summary=summ, rows=rows, big_batch=bb, time=EC.now(), code_sha256=EC.sha256_file(__file__))
    json.dump(res, open(os.path.join(A.out, "fe_timing.json"), "w"), indent=1, default=str)

    ms = lambda d, k="total": "–" if not d else f"{1e3 * d[k]['median']:.1f} / {1e3 * d[k]['p90']:.1f}"
    lines = [f"# FE direct solve vs model {A.model} inference ({A.device}, {A.threads} threads)\n",
             f"ds2 truss_train, first {A.n} (FE) / {A.n_nn} (network) structures per family and set; times per structure in ms, median / P90 "
             f"(best of {A.reps}). Ratio = FE total / network total per structure (> 1: network faster). Checkpoint `{ck}`.\n",
             "| set | nodes | beams+trusses | free DOFs | cases | FE 1 | NN 1 (b1) | NN 1 (batch %d) | ratio 1 | FE 40 | NN 40 | ratio 40 | FE all | NN all | ratio all |" % A.big_batch,
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, d in summ.items():
        rt = lambda w: "–" if f"ratio_{w}" not in d else f"{d[f'ratio_{w}']['median']:.2f}"
        nbb = d.get("nn_single_bigbatch"); nbbs = "–" if not nbb else f"{1e3 * nbb['median']:.2f}"
        lines.append(f"| {key} | {d['n_nodes']['median']:.0f} | {d['n_beams']['median'] + d['n_trusses']['median']:.0f} | {d['n_free']['median']:.0f} | {d['n_cases']['median']:.0f} | "
                     f"{ms(d.get('fe_single'))} | {ms(d.get('nn_single'))} | {nbbs} | {rt('single')} | {ms(d.get('fe_sweep40'))} | {ms(d.get('nn_sweep40'))} | {rt('sweep40')} | "
                     f"{ms(d.get('fe_all'))} | {ms(d.get('nn_all'))} | {rt('all')} |")
    if "fe" in parts:
        lines += ["\nFE phase breakdown, median ms (assemble / factorise / solve / force recovery):\n", "| set | 1 case | 40 cases | all cases |", "|---|---|---|---|"]
        for key, d in summ.items():
            cell = lambda w: "–" if f"fe_{w}" not in d else " / ".join(f"{1e3 * d[f'fe_{w}'][k]['median']:.1f}" for k in ("assemble", "factor", "solve", "recover"))
            lines.append(f"| {key} | {cell('single')} | {cell('sweep40')} | {cell('all')} |")
    if "nn" in parts:
        lines += ["\nNetwork forward-only median ms (1 / 40 / all cases):\n", "| set | fwd 1 | fwd 40 | fwd all |", "|---|---|---|---|"]
        for key, d in summ.items():
            cell = lambda w: "–" if f"nn_{w}" not in d else f"{1e3 * d[f'nn_{w}']['fwd']['median']:.1f}"
            lines.append(f"| {key} | {cell('single')} | {cell('sweep40')} | {cell('all')} |")
    lines.append(f"\nFE solver: {res['fe_solver']}. Environment: {json.dumps(env, default=str)}")
    open(os.path.join(A.out, "fe_timing.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
