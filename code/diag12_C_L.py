"""diag12 Part C (inference): CPU cost curves, LOADLIN vs unit-response F0 vs exact FE. Timing only.
  python code/diag12_C_L.py [--threads 4]
Structures: per family the het test graph (first 100 of test_het_<fam>.pkl, unedited) of median node count and the largest.
Models: LOADLIN la1 seed 0, unit-load F0 seed 0 (float32, no grad, eval mode). Timings: medians of repeats after one warm-up
(time.perf_counter, ms); torch / BLAS threads fixed (--threads). The machine is shared (GPU trainings and other CPU jobs):
indicative only.
C1  one load case with k loaded nodes (k = 1, 2, 4, 8, 16, all loadable; downward 1e5 N at k loadable nodes spread evenly):
    LOADLIN direct  = collate(1 graph) + forward_all (structure stream + load stream);
    F0 unit route   = unitsuper_core_L.UnitSuper.predict (collate k unit copies + one batched forward_all + combine).
C2  Q load cases (Q = 1, 10, 100, 1000; random downward loads at all loadable nodes):
    (i-a) LOADLIN direct unbatched: Q x (collate + forward_all)
    (i-b) LOADLIN batched: collate once + forward_multi(b, F[Q]) (structure stream once, load stream batched over Q)
    (ii)  LOADLIN influence: set-up = structure + load stream on the n_ld unit loads (H, D x n_ld; also the full
          influence(b) over 3n unit loads timed); per case = float64 H @ f
    (iii) F0 unit basis: set-up = UnitSuper.unit_responses on all loadable nodes (one batched forward); per case = H @ f
    (iv)  exact FE: set-up = assemble + free-DOF slicing + SuperLU factor + recovery matrix S (cost_multiload_L.build_S, code
          reused verbatim); per case = back-substitution (Q right-hand sides in one call) + S @ U.
          (iv-b) FE influence: set-up (iv) + n_ld back-substitutions + S -> G; per case G @ f.
    Per-case times = (time of the per-case phase at Q = 1000) / 1000 (batched routes); break-even Q between routes from
    set-up + Q x per-case.
C3  structure stream vs load stream split: structure(b) and loads(S, F) for C = 1 and C = 1000.
Output: pilot_L/diag12/C_cost.json
"""
import argparse, ast, json, os, time, types
import numpy as np
import diag12_common_L as D

C = D.C; torch = C.torch
ap = argparse.ArgumentParser(); ap.add_argument("--threads", type=int, default=4); ap.add_argument("--n_pool", type=int, default=100)
A = ap.parse_args(); C.set_threads(A.threads)
import scipy.sparse.linalg as spla
import unitsuper_core_L as USC

# build_S from cost_multiload_L.py, reused verbatim (the script itself runs a study at import, so only this function is taken)
_src = open(f"{C.Y2R}/code/cost_multiload_L.py").read()
_fn = next(n for n in ast.parse(_src).body if isinstance(n, ast.FunctionDef) and n.name == "build_S")
_g = dict(np=np, torch=torch, types=types, BL=C.BL, L=C.L); exec(compile(ast.Module([_fn], []), "cost_multiload_L.build_S", "exec"), _g)
build_S = _g["build_S"]

mLL, _ = D.load_model(D.MODELS["LOADLIN_s0"]); mF0, _ = D.load_model(D.MODELS["F0unit_s0"])
KEYS = ("beam_A", "beam_E", "beam_G", "beam_Iy", "beam_Iz", "beam_J", "member_A", "member_E", "load_vec", "bc_mask_dof")
US = USC.UnitSuper(KEYS, "cpu", chunk=0)


def med(fn, reps):
    fn(); ts = []
    for _ in range(reps):
        t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
    return 1e3 * float(np.median(ts))


def reps_for(est_ms):
    return int(np.clip(2000 / max(est_ms, 1e-3), 3, 50))


def item(b, fz):
    c = types.SimpleNamespace(**vars(b)); X = np.zeros((b.pos.shape[0], 6)); X[:, 2] = fz; c.load_vec = torch.tensor(X); return c


def pick():
    import pickle
    out = []
    for f in C.FAMS:
        Dd = pickle.load(open(f"{C.Y2R}/pilot_L/multiload/test_het_{f}.pkl", "rb"))["graphs"][:A.n_pool]
        bs = [C.load(G["file"]) for G in Dd]; ns = np.array([b.pos.shape[0] for b in bs])
        o = np.argsort(ns, kind="stable"); imed = o[len(o) // 2]; imax = o[-1]
        out += [(f"{f}_median", Dd[imed]["file"], bs[imed]), (f"{f}_largest", Dd[imax]["file"], bs[imax])]
    return out


res = []; t00 = time.time()
for name, file, b in pick():
    ld = C.loadable(b); n = b.pos.shape[0]; Mt, Mb = b.member_index.shape[1], b.beam_index.shape[1]; nld = len(ld)
    R = dict(name=name, file=file, nodes=n, n_loadable=nld, trusses=Mt, beams=Mb, outputs=Mt + 6 * Mb, free_dof=int(len(C.BL.free_dofs(b))))
    rng = np.random.default_rng(0)
    with torch.no_grad():
        # ---------------- C1
        c1 = {}
        for k in (1, 2, 4, 8, 16, nld):
            if k > nld or (k == nld and k in c1): continue
            sel = ld[np.unique(np.round(np.linspace(0, nld - 1, k)).astype(int))]
            fz = np.zeros(n); fz[sel] = -1e5; it = item(b, fz)
            t_col = med(lambda: C.collate([it]), 30); B1 = C.collate([it])
            est = med(lambda: mLL.forward_all(B1), 3)
            t_ll = med(lambda: mLL.forward_all(B1), reps_for(est))
            t_ll_tot = med(lambda: mLL.forward_all(C.collate([it])), reps_for(est))
            est = med(lambda: US.predict(mF0, [it]), 3)
            t_f0 = med(lambda: US.predict(mF0, [it]), reps_for(est))
            Bu, _, _ = US.collate_units([it]); t_f0_fwd = med(lambda: mF0.forward_all(Bu), reps_for(est))
            c1[int(k)] = dict(LOADLIN_forward=t_ll, LOADLIN_collate=t_col, LOADLIN_total=t_ll_tot, F0unit_total=t_f0, F0unit_forward_only=t_f0_fwd)
        R["C1"] = c1
        # ---------------- C2
        QS = (1, 10, 100, 1000); FZ = np.zeros((1000, n)); FZ[:, ld] = -rng.uniform(0, 1e5, (1000, nld))
        its = [item(b, FZ[i]) for i in range(1000)]
        c2 = dict(Q={})
        B1 = C.collate([its[0]])
        t_one = med(lambda: mLL.forward_all(C.collate([its[0]])), 20)
        for Q in QS:
            r = {}
            nrep = 3 if Q >= 100 else 10
            r["LOADLIN_unbatched"] = med(lambda: [mLL.forward_all(C.collate([its[i]])) for i in range(Q)], nrep) if Q <= 100 else None
            FQ = torch.zeros(Q, n, 3); FQ[:, :, 2] = torch.tensor(FZ[:Q], dtype=torch.float32)
            r["LOADLIN_batched"] = med(lambda: mLL.forward_multi(C.collate([its[0]]), FQ), nrep)
            c2["Q"][Q] = r
        c2["LOADLIN_unbatched_per_case_Q1000_extrapolated"] = c2["Q"][100]["LOADLIN_unbatched"] / 100
        c2["Q"][1000]["LOADLIN_unbatched"] = c2["Q"][100]["LOADLIN_unbatched"] * 10; c2["Q1000_unbatched_is_extrapolated"] = True
        # (ii) LOADLIN influence
        Fu = torch.zeros(nld, n, 3); Fu[torch.arange(nld), torch.as_tensor(ld), 2] = -1.0
        def ll_setup():
            S = mLL.structure(C.collate([b])); o = mLL.loads(S, Fu)
            return C.flat(o["truss"].double().numpy(), o["beam"].double().numpy()).T   # (D, nld), -1 N columns
        c2["LOADLIN_infl_setup"] = med(ll_setup, 10); Hll = ll_setup()
        c2["LOADLIN_influence_full3n_setup"] = med(lambda: mLL.influence(C.collate([b])), 5)
        # (iii) F0 unit basis
        itU = item(b, np.where(np.isin(np.arange(n), ld), -1.0, 0.0))
        def f0_setup():
            if hasattr(itU, "_us"): del itU._us
            Ht, Hb = US.unit_responses(mF0, [itU])[0]
            return np.concatenate([Ht.numpy(), Hb.reshape(nld, -1).numpy()], 1).T     # (D, nld)
        c2["F0_basis_setup"] = med(f0_setup, 5); Hf0 = f0_setup()
        A_all = -FZ[:, ld].T                                                           # (nld, 1000) coefficients of the -1 N columns
        for Q in QS:
            c2["Q"][Q]["matvec"] = med(lambda: Hll @ A_all[:, :Q], 20)
        # check: influence route == direct (LOADLIN), F0 basis == F0 unit route
        dir10 = mLL.forward_multi(C.collate([b]), torch.tensor(np.stack([np.zeros((10, n)), np.zeros((10, n)), FZ[:10]], -1), dtype=torch.float32))
        dflat = C.flat(dir10["truss"].double().numpy(), dir10["beam"].double().numpy())
        c2["check_LOADLIN_infl_vs_direct_maxrel"] = float(np.abs((Hll @ A_all[:, :10]).T - dflat).max() / np.abs(dflat).max())
        # (iv) FE
        fr = C.BL.free_dofs(b)
        def fe_setup():
            K = C.BL.assemble(b)[fr][:, fr].tocsc(); lu = spla.splu(K); Sf = build_S(b)[:, fr].tocsr(); return lu, Sf
        c2["FE_setup"] = med(fe_setup, 10); lu, Sf = fe_setup()
        c2["FE_setup_parts"] = dict(assemble=med(lambda: C.BL.assemble(b)[fr][:, fr].tocsc(), 10),
                                    factor=med(lambda: spla.splu(C.BL.assemble(b)[fr][:, fr].tocsc()), 10) - med(lambda: C.BL.assemble(b)[fr][:, fr].tocsc(), 10),
                                    build_S=med(lambda: build_S(b)[:, fr].tocsr(), 10))
        def rhs(Fs):
            X = np.zeros((len(Fs), n, 6)); X[:, :, 2] = Fs; return np.ascontiguousarray(X.reshape(len(Fs), -1)[:, fr].T)
        for Q in QS:
            Fr = rhs(FZ[:Q]); c2["Q"][Q]["FE_cases"] = med(lambda: Sf @ lu.solve(Fr), 10 if Q < 1000 else 5)
        E = np.zeros((nld, n)); E[np.arange(nld), ld] = -1.0; Er = rhs(E)
        c2["FE_infl_extra_setup"] = med(lambda: Sf @ lu.solve(Er), 10); Gfe = Sf @ lu.solve(Er)
        Ufe = Sf @ lu.solve(rhs(FZ[:10]))
        c2["check_FE_infl_vs_direct_maxrel"] = float(np.abs(Gfe @ A_all[:, :10] - Ufe).max() / np.abs(Ufe).max())
        # model-vs-FE accuracy note (not timing): max rel deviation of LOADLIN / F0 basis from FE on these 10 cases
        c2["acc_LOADLIN_vs_FE_relF"] = float(np.linalg.norm(Hll @ A_all[:, :10] - Ufe) / np.linalg.norm(Ufe))
        c2["acc_F0basis_vs_FE_relF"] = float(np.linalg.norm(Hf0 @ A_all[:, :10] - Ufe) / np.linalg.norm(Ufe))
        R["C2"] = c2
        # per-route linear model: setup + Q * per_case
        q1000 = c2["Q"][1000]
        routes = {
            "LOADLIN_unbatched": (0.0, c2["LOADLIN_unbatched_per_case_Q1000_extrapolated"]),
            "LOADLIN_batched": (None, None),
            "LOADLIN_influence": (c2["LOADLIN_infl_setup"], q1000["matvec"] / 1000),
            "F0_basis": (c2["F0_basis_setup"], q1000["matvec"] / 1000),
            "FE_direct": (c2["FE_setup"], q1000["FE_cases"] / 1000),
            "FE_influence": (c2["FE_setup"] + c2["FE_infl_extra_setup"], q1000["matvec"] / 1000),
        }
        # ---------------- C3 split
        Bq = C.collate([b]); t_struct = med(lambda: mLL.structure(Bq), 20); S = mLL.structure(Bq)
        F1 = torch.zeros(1, n, 3); F1[0, :, 2] = torch.tensor(FZ[0], dtype=torch.float32)
        F1000 = torch.zeros(1000, n, 3); F1000[:, :, 2] = torch.tensor(FZ, dtype=torch.float32)
        t_l1 = med(lambda: mLL.loads(S, F1), 20); t_l1000 = med(lambda: mLL.loads(S, F1000), 5)
        R["C3"] = dict(structure=t_struct, loads_C1=t_l1, loads_C1000=t_l1000, loads_per_case_C1000=t_l1000 / 1000,
                       collate=med(lambda: C.collate([b]), 30),
                       F0_forward_one_graph=med(lambda: mF0.forward_all(C.collate([its[0]])), 20))
        routes["LOADLIN_batched"] = (R["C3"]["structure"] + R["C3"]["collate"], t_l1000 / 1000)
        R["routes_setup_percase_ms"] = routes
        be = {}
        names = list(routes)
        for i, a in enumerate(names):
            for bname in names[i + 1:]:
                (sa, pa), (sb, pb) = routes[a], routes[bname]
                if pa == pb: continue
                qstar = (sb - sa) / (pa - pb)
                be[f"{a}|{bname}"] = float(qstar) if qstar > 0 else None   # None: one route is never more expensive... (no crossing for Q>0)
        R["break_even_Q"] = be
    res.append(R); print(json.dumps(dict(name=name, nodes=n, nld=nld, C1=R["C1"], routes=routes, C3=R["C3"]), default=float), f"{time.time() - t00:.0f}s", flush=True)

json.dump(dict(args=vars(A), doc=__doc__, torch_threads=torch.get_num_threads(), results=res), open(f"{C.Y2R}/pilot_L/diag12/C_cost.json", "w"), indent=1, default=float)
print("done", f"{time.time() - t00:.0f}s")
