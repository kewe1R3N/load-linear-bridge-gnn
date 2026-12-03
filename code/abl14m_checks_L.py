"""abl14m pre-training checks (CPU, development test structures only; nothing sealed).
  python code/abl14m_checks_L.py [--n 5] [--out pilot_L/abl14/checks_abl14m.json]
 (0) parameter counts of L / L-local / L-global / L-local-m / L-global-m, per propagation term (ranks), difference to L;
     init identity for seeds 0, 1, 2: every parameter of the shared modules (all except edge_mix / self_mix / gather /
     scatter) equals GNNLoadLin's initial value for the same torch seed, and the global CPU RNG state after construction
     equals that after constructing GNNLoadLin.
 (1) reach: for L-local-m the influence H is exactly 0 for every (member e=(i,j), load node a) with
     min(hop(a,i), hop(a,j)) > K on the member graph, and non-zero within reach (random init, n structures per set);
     same counts for L-global-m (expect no exact zeros).
"""
import argparse, json, os, sys, time
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=5); ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--out", default="pilot_L/abl14/checks_abl14m.json")
A = ap.parse_args(); sys.argv = [sys.argv[0]]
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import diag10_common_L as C  # noqa: E402
import scipy.sparse as sp, scipy.sparse.csgraph as csg  # noqa: E402
import models_loadlin_L as LL  # noqa: E402
import abl14_models_L as AB  # noqa: E402
import abl14m_models_L as ABM  # noqa: E402
torch = C.torch; C.set_threads(A.threads); Y2R = C.Y2R
R = {}; t0 = time.time()
npar = lambda m: sum(p.numel() for p in m.parameters())
TERMS = ABM.TERMS

# ---------------------------------------------------------------- (0) parameters and init identity
torch.manual_seed(0); mL = LL.GNNLoadLin(d=256)
models = {"L": mL}
for ab in ("local", "global"):
    torch.manual_seed(0); models[ab] = AB.GNNLoadLinAbl(d=256, ablate=ab)
    torch.manual_seed(0); models[ab + "-m"] = ABM.GNNLoadLinAblM(d=256, ablate=ab)
nL = npar(mL)
R["params"] = {k: dict(total=npar(v), diff_vs_L=npar(v) - nL, rel_diff_vs_L=(npar(v) - nL) / nL,
                       terms={t: dict(rank=getattr(v, t)[0].W.shape[0], params=npar(getattr(v, t)),
                                      alpha_head=list(getattr(v, t)[0].alpha.weight.shape), W=list(getattr(v, t)[0].W.shape))
                              for t in TERMS if hasattr(v, t)},
                       shared_non_propagation=sum(p.numel() for n_, p in v.named_parameters() if n_.split(".")[0] not in TERMS))
               for k, v in models.items()}
print("(0a)", json.dumps({k: (v["total"], v["diff_vs_L"], {t: x["rank"] for t, x in v["terms"].items()}) for k, v in R["params"].items()}), flush=True)
R["init_identity"] = {}
for seed in (0, 1, 2):
    torch.manual_seed(seed); ref = LL.GNNLoadLin(d=256); rng_L = torch.get_rng_state(); sdL = ref.state_dict()
    for ab in ("local", "global"):
        torch.manual_seed(seed); m = ABM.GNNLoadLinAblM(d=256, ablate=ab); rng_m = torch.get_rng_state()
        sd = m.state_dict(); shared = [k for k in sd if k.split(".")[0] not in TERMS]
        R["init_identity"][f"{ab}-m_seed{seed}"] = dict(
            n_tensors=len(sd), n_shared_tensors=len(shared), shared_all_equal=all(torch.equal(sd[k], sdL[k]) for k in shared),
            shared_keys_equal_L_nonprop=sorted(shared) == sorted(k for k in sdL if k.split(".")[0] not in TERMS),
            rng_state_after_construction_equal_L=bool(torch.equal(rng_L, rng_m)),
            propagation_W_std={t: float(torch.stack([b.W for b in getattr(m, t)]).std()) for t in m.ranks},
            L_propagation_W_std={t: float(torch.stack([b.W for b in getattr(ref, t)]).std()) for t in m.ranks})
print("(0b)", json.dumps(R["init_identity"]), flush=True)


# ---------------------------------------------------------------- (1) reach (random init, seed 0)
def hops(b):
    mem = torch.cat([b.member_index, b.beam_index], 1).numpy(); n = b.pos.shape[0]
    Adj = sp.coo_matrix((np.ones(mem.shape[1]), (mem[0], mem[1])), shape=(n, n))
    D = csg.shortest_path(Adj, directed=False, unweighted=True)
    return np.minimum(D[:, mem[0]], D[:, mem[1]]).T, D


K = mL.K
ex = {k: dict(beyond_pairs=0, beyond_exact_zero=0, beyond_max_abs_rel=0.0, within_pairs=0, within_nonzero=0) for k in ("local-m", "global-m")}
for k in ex: models[k].eval()
for ts in C.TESTSETS:
    for gi, G, b, be, ld in C.iter_testset(ts, A.n):
        dm, _ = hops(be); Bs = C.collate([be])
        for key in ex:
            H = models[key].influence(Bs)
            Hm = torch.cat([H["truss"].abs().amax(-1), H["beam"].abs().amax(1).amax(-1)]).double().numpy()
            Hm = Hm / max(Hm.max(), 1e-300)
            far, near = dm > K, dm <= K
            e = ex[key]; e["beyond_pairs"] += int(far.sum()); e["beyond_exact_zero"] += int((Hm[far] == 0).sum())
            e["beyond_max_abs_rel"] = max(e["beyond_max_abs_rel"], float(Hm[far].max()) if far.any() else 0.0)
            e["within_pairs"] += int(near.sum()); e["within_nonzero"] += int((Hm[near] > 0).sum())
R["reach_exactness"] = dict(K=K, structures_per_set=A.n, note="random-init models (seed 0); |H| max over load dof and member output; rel. to max|H|", **ex)
print("(1)", json.dumps(R["reach_exactness"]), f"{time.time() - t0:.0f}s", flush=True)
R["pass"] = dict(
    params_equal_L=all(R["params"][k]["diff_vs_L"] == 0 for k in ("local-m", "global-m")),
    init_shared_equal=all(v["shared_all_equal"] and v["shared_keys_equal_L_nonprop"] and v["rng_state_after_construction_equal_L"] for v in R["init_identity"].values()),
    local_m_out_of_reach_exact_zero=ex["local-m"]["beyond_pairs"] > 0 and ex["local-m"]["beyond_exact_zero"] == ex["local-m"]["beyond_pairs"]
    and ex["local-m"]["within_nonzero"] == ex["local-m"]["within_pairs"],
    global_m_reaches_all=ex["global-m"]["beyond_exact_zero"] == 0)
R["seconds"] = time.time() - t0
print("pass", json.dumps(R["pass"]), flush=True)
os.makedirs(os.path.dirname(f"{Y2R}/{A.out}"), exist_ok=True)
json.dump(R, open(f"{Y2R}/{A.out}", "w"), indent=1); print("written", A.out)
