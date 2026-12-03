"""abl14 pre-training checks (CPU, development test structures only; nothing sealed).
  python code/abl14_checks_L.py [--ref CKPT] [--n 5] [--out pilot_L/abl14/checks.json]
 (0) parameter counts of L / L-local / L-global; init identity: with the same torch seed, every parameter shared with L
     has the same initial value as in GNNLoadLin (the ablated model is built as full L, then modules are deleted).
 (1) GNNLoadLinAbl(ablate="none") loaded with the trained reference state_dict (L_R1_e75_lr0.0003_s0, 100 %) vs
     GNNLoadLin with the same state_dict: forward_all on the 50 dev cases of n structures per set, and influence().
 (3) reach: for L-local the influence H is exactly 0 for every (member e=(i,j), load node a) with
     min(hop(a,i), hop(a,j)) > K on the member graph (the load stream's edge set), and generically non-zero within
     reach; counted on all 600 dev test structures (loadable deck nodes = where loads are applied, and all nodes).
     Same test for L-global and L (expect no exact zeros: the global channel reaches everything).
"""
import argparse, json, os, sys, time
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--ref", default="eaai_v1/checkpoints/L_R1_e75_lr0.0003_s0/ckpt_LOADLIN_pct100_step84375.pt")
ap.add_argument("--n", type=int, default=5); ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--out", default="pilot_L/abl14/checks.json")
A = ap.parse_args(); sys.argv = [sys.argv[0]]
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import diag10_common_L as C  # noqa: E402
import scipy.sparse as sp, scipy.sparse.csgraph as csg  # noqa: E402
import models_loadlin_L as LL  # noqa: E402
import abl14_models_L as AB  # noqa: E402
torch = C.torch; C.set_threads(A.threads); Y2R = C.Y2R
R = {}; t0 = time.time()
npar = lambda m: sum(p.numel() for p in m.parameters())

# ---------------------------------------------------------------- (0) parameters and init identity
torch.manual_seed(0); mL = LL.GNNLoadLin(d=256)
models = {"L": mL}
for ab in ("none", "local", "global"):
    torch.manual_seed(0); models[ab] = AB.GNNLoadLinAbl(d=256, ablate=ab)
sdL = mL.state_dict()
R["params"] = {k: npar(v) for k, v in models.items()}
R["params_removed_modules"] = {"local (gather+scatter)": sum(npar(mL.gather[k]) + npar(mL.scatter[k]) for k in range(mL.K)),
                               "global (edge_mix)": sum(npar(mL.edge_mix[k]) for k in range(mL.K))}
R["init_identity"] = {}
for ab in ("none", "local", "global"):
    sd = models[ab].state_dict()
    R["init_identity"][ab] = dict(n_tensors=len(sd), all_shared_equal=all(torch.equal(v, sdL[k]) for k, v in sd.items()),
                                  missing_vs_L=sorted({k.split(".")[0] for k in sdL if k not in sd}))
print("(0)", json.dumps(R["params"]), json.dumps(R["params_removed_modules"]), json.dumps(R["init_identity"]), flush=True)

# ---------------------------------------------------------------- (1) bit identity with the trained reference
sd_ref = torch.load(A.ref if os.path.isabs(A.ref) else f"{Y2R}/{A.ref}", map_location="cpu")
ref = LL.GNNLoadLin(d=256); ref.load_state_dict(sd_ref); ref.eval()
ab0 = AB.GNNLoadLinAbl(d=256, ablate="none"); ab0.load_state_dict(sd_ref); ab0.eval()
n_eq = n_tot = 0; maxd = 0.0; inf_eq = True; inf_d = 0.0
import types  # noqa: E402
for ts in C.TESTSETS:
    for gi, G, b, be, ld in C.iter_testset(ts, A.n):
        items = []
        for fz in G["states"]["edit"]["Fz"]:
            c = types.SimpleNamespace(**vars(be)); X = np.zeros((len(fz), 3)); X[:, 2] = fz; c.load_vec = torch.tensor(X); items.append(c)
        B = C.collate(items)
        with torch.no_grad():
            o1, o2 = ref.forward_all(B), ab0.forward_all(B)
        for k in ("truss", "beam"):
            n_tot += 1; n_eq += int(torch.equal(o1[k], o2[k])); maxd = max(maxd, float((o1[k] - o2[k]).abs().max()) if o1[k].numel() else 0.0)
        if gi == 0:
            Bs = C.collate([be]); H1, H2 = ref.influence(Bs), ab0.influence(Bs)
            for k in ("truss", "beam"):
                inf_eq &= bool(torch.equal(H1[k], H2[k])); inf_d = max(inf_d, float((H1[k] - H2[k]).abs().max()) if H1[k].numel() else 0.0)
R["bit_identity"] = dict(ref=A.ref, structures_per_set=A.n, cases=50, tensors_compared=n_tot, tensors_bit_equal=n_eq, max_abs_diff=maxd,
                         influence_bit_equal=inf_eq, influence_max_abs_diff=inf_d)
print("(1)", json.dumps(R["bit_identity"]), f"{time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- (3) reach
def hops(b):
    mem = torch.cat([b.member_index, b.beam_index], 1).numpy(); n = b.pos.shape[0]
    Adj = sp.coo_matrix((np.ones(mem.shape[1]), (mem[0], mem[1])), shape=(n, n))
    D = csg.shortest_path(Adj, directed=False, unweighted=True)
    return np.minimum(D[:, mem[0]], D[:, mem[1]]).T, D      # (members, nodes): member distance to every node


K = mL.K
# exactness test on influence matrices (random-init models; same seed) for n structures per set
torch.manual_seed(1); chk = {}
for ab in ("local", "global"):
    models[ab].eval()
mLe = mL.eval()
ex = {k: dict(beyond_pairs=0, beyond_exact_zero=0, beyond_max_abs_rel=0.0, within_pairs=0, within_nonzero=0) for k in ("local", "global", "L")}
for ts in C.TESTSETS:
    for gi, G, b, be, ld in C.iter_testset(ts, A.n):
        dm, _ = hops(be); Bs = C.collate([be])
        for key, m in (("local", models["local"]), ("global", models["global"]), ("L", mLe)):
            H = m.influence(Bs)
            Hm = torch.cat([H["truss"].abs().amax(-1), H["beam"].abs().amax(1).amax(-1)]).double().numpy()   # (members, nodes) [rows trusses; beams]
            Hm = Hm / max(Hm.max(), 1e-300)
            far, near = dm > K, dm <= K
            e = ex[key]; e["beyond_pairs"] += int(far.sum()); e["beyond_exact_zero"] += int((Hm[far] == 0).sum())
            e["beyond_max_abs_rel"] = max(e["beyond_max_abs_rel"], float(Hm[far].max()) if far.any() else 0.0)
            e["within_pairs"] += int(near.sum()); e["within_nonzero"] += int((Hm[near] > 0).sum())
R["reach_exactness"] = dict(K=K, structures_per_set=A.n, note="random-init models (seed 0); |H| max over load dof and member output; rel. to max|H|", **ex)
print("(3a)", json.dumps(R["reach_exactness"]), f"{time.time() - t0:.0f}s", flush=True)

# counts on all 600 dev structures
cnt = {}
for ts in C.TESTSETS:
    rows = []
    for gi, G, b, be, ld in C.iter_testset(ts, None):
        dm, D = hops(b); nm = dm.shape[0]
        Fz = np.asarray(G["states"]["edit"]["Fz"]); kinds = np.array(G["kinds"])
        # fraction of the applied load (sum |Fz|) out of reach of a member, per case, max over members
        out_frac = []
        for k in range(len(Fz)):
            w = np.abs(Fz[k]); out_frac.append(float(((dm > K) * w[None]).sum(1).max() / w.sum()))
        rows.append(dict(diam=int(D[np.isfinite(D)].max()), members=nm, nodes=b.pos.shape[0], n_ld=len(ld),
                         frac_beyond_ld=float((dm[:, ld] > K).mean()), frac_beyond_all=float((dm > K).mean()),
                         frac_members_with_any_beyond_ld=float((dm[:, ld] > K).any(1).mean()),
                         max_out_of_reach_load_frac_case=out_frac, kinds=kinds))
    agg = lambda k: [float(np.min([r[k] for r in rows])), float(np.median([r[k] for r in rows])), float(np.max([r[k] for r in rows]))]
    of = np.array([r["max_out_of_reach_load_frac_case"] for r in rows]); kinds = rows[0]["kinds"]
    cnt[ts] = dict(n=len(rows), diameter_min_med_max=agg("diam"), members_min_med_max=agg("members"), loadable_nodes_min_med_max=agg("n_ld"),
                   pairs_beyond_K_member_x_loadable_min_med_max=agg("frac_beyond_ld"), pairs_beyond_K_member_x_allnodes_min_med_max=agg("frac_beyond_all"),
                   members_with_some_loadable_node_beyond_K_min_med_max=agg("frac_members_with_any_beyond_ld"),
                   worst_member_out_of_reach_load_fraction_median_by_kind={kd: float(np.median(of[:, kinds == kd])) for kd in np.unique(kinds)},
                   total_pairs_member_x_loadable=int(sum(r["members"] * r["n_ld"] for r in rows)),
                   total_pairs_beyond_K_member_x_loadable=int(round(sum(r["frac_beyond_ld"] * r["members"] * r["n_ld"] for r in rows))))
    print("(3b)", ts, json.dumps(cnt[ts]), flush=True)
R["reach_counts_dev600"] = cnt
R["seconds"] = time.time() - t0
os.makedirs(os.path.dirname(f"{Y2R}/{A.out}"), exist_ok=True)
json.dump(R, open(f"{Y2R}/{A.out}", "w"), indent=1); print("written", A.out)
