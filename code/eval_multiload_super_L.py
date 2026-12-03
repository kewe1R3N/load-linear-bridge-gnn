"""Superposition evaluation on the fixed multi-load test sets (pilot_L/multiload/test_*.pkl): the model is run once per
loadable deck node with a downward unit load (one batched call per structure and state), the responses are cached, and
every test load case f (all loads downward, on loadable deck nodes only) is predicted as
    q_hat(f) = sum_k (-f_k) q_hat(-e_k)          (coefficients -f_k >= 0)
Direct (non-superposed) prediction with the same model is computed in the same pass for comparison. Metrics, test sets
and tables are those of eval_multiload_L.py (per-case normalised governing error, envelopes, stored single pattern).
  python code/eval_multiload_super_L.py MODEL.pt [--out x.json] [--states edit,base] [--d 256] [--threads 4]
Model type is detected from the checkpoint: GNNLoadLin (key 'lift.weight'; twin LOADNL if 'nl_bias') or L.GNNForceL (F0).
For GNNLoadLin superposition must reproduce direct prediction to float round-off: the script reports the maximum relative
difference max|q_super - q_direct| / max|q_direct| over all cases ('lin_check').
CPU by default.
"""
import argparse, json, os, pickle, sys, glob, types, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np
Y2R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("--out", default=""); ap.add_argument("--dir", default=f"{Y2R}/pilot_L/multiload")
ap.add_argument("--states", default="edit,base"); ap.add_argument("--d", type=int, default=256); ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--nl_norm", default="none", choices=("none", "rms"), help="LOADNL twin only")
A = ap.parse_args()
src = open(f"{Y2R}/code/real_force_L.py").read().split("\n")
defs = "\n".join(src[:next(i for i, l in enumerate(src) if l.startswith("t0 = time.time(); train"))]).replace('dev = "cuda"', 'dev = "cpu"')
sys.argv = ["real_force_L.py", "--out", "/tmp", "--arm", "F0", "--train", "_het", "--d", str(A.d)]
g = {"__file__": f"{Y2R}/code/real_force_L.py", "__name__": "rfl"}; exec(compile(defs, f"{Y2R}/code/real_force_L.py", "exec"), g)
torch, L, util, collate, load, fe = (g[k] for k in ("torch", "L", "util", "collate", "load", "fe")); torch.set_num_threads(A.threads)
sys.path.insert(0, f"{Y2R}/code"); import loadcases_L as LC
sd = torch.load(A.model, map_location="cpu")
if "lift.weight" in sd:
    import models_loadlin_L as LL
    MTYPE = "LOADNL" if "nl_bias" in sd else "LOADLIN"; m = LL.GNNLoadLin(d=A.d, **(dict(nonlin=True, nl_norm=A.nl_norm) if MTYPE == "LOADNL" else {}))
else:
    MTYPE = "F0"; m = L.GNNForceL(d=A.d, global_mode="vnode")
m.load_state_dict(sd); m.eval(); print("model", A.model, "type", MTYPE, flush=True)


def edited(b, e):
    be = types.SimpleNamespace(**vars(b))
    for k in ("beam_Iy", "beam_Iz", "beam_J"):
        v = getattr(b, k).clone(); v[e] *= 2.0; setattr(be, k, v)
    return be


def forward(s, Fz):
    """Direct prediction for every row of Fz (C, Nn): one batched model call; truss (C, Mt), beam (C, Mb, 6) float64."""
    items = []
    for fz in Fz:
        c = types.SimpleNamespace(**vars(s)); X = np.zeros((len(fz), 3)); X[:, 2] = fz; c.load_vec = torch.tensor(X); items.append(c)
    with torch.no_grad():
        o = m.forward_all(collate(items))
    C, mt, mb = len(items), s.member_index.shape[1], s.beam_index.shape[1]
    return o["truss"].double().reshape(C, mt), o["beam"].double().reshape(C, mb, 6)


def unit_responses(s, ld):
    """Responses to a downward unit load (-1 N) on each loadable node: one batched call with len(ld) graphs."""
    U = np.zeros((len(ld), s.pos.shape[0])); U[np.arange(len(ld)), ld] = -1.0
    return forward(s, U)


def superpose(H, ld, Fz):
    Fz = np.asarray(Fz, dtype=np.float64)
    off = np.delete(Fz, ld, axis=1)
    assert np.abs(off).max(initial=0) == 0 and Fz.max() <= 0, "loads must be downward and on loadable deck nodes only"
    c = torch.tensor(-Fz[:, ld])                                     # (C, n_ld) >= 0
    return c @ H[0], torch.einsum("ck,kbj->cbj", c, H[1])


def gn(uP, uF):
    M = uF.max(); gov = uF >= 0.5 * M; return float((uP - uF).abs()[gov].max() / M)


MODES = ("direct", "super")
SWEEPS = {"sw_patch": ("sw_patch",), "sw_axle2": ("sw_axle2",), "sw_both": ("sw_patch", "sw_axle2")}
res = {}; t0 = time.time(); states = A.states.split(","); lin_check = []; nld = []; tim = dict(direct50=[], unit=[], super50=[])
for path in sorted(glob.glob(f"{A.dir}/test_*.pkl")):
    ts_name = os.path.basename(path)[5:-4]; D = pickle.load(open(path, "rb"))
    R = {md: {st: dict(case={}, env={k: [] for k in SWEEPS}, single=[]) for st in states} for md in MODES}
    for G in D["graphs"]:
        b = load(G["file"]); be = edited(b, G["e"]); kinds = np.array(G["kinds"])
        ld = np.flatnonzero(LC.Deck(b.pos.numpy(), b.bc_mask_dof.numpy()).loadable); nld.append(len(ld))
        for st in states:
            s = be if st == "edit" else b; S = G["states"][st]
            Fall = np.vstack([S["Fz"], s.load_vec.numpy()[:, 2][None]])   # 50 test cases + stored single pattern
            ta = time.perf_counter(); Pd = forward(s, Fall); tb = time.perf_counter()
            H = unit_responses(s, ld); tc = time.perf_counter(); Ps = superpose(H, ld, Fall); td = time.perf_counter()
            tim["direct50"].append(tb - ta); tim["unit"].append(tc - tb); tim["super50"].append(td - tc)
            sc_ = max(float(Pd[0].abs().max()), float(Pd[1].abs().max()))
            lin_check.append(max(float((Ps[0] - Pd[0]).abs().max()), float((Ps[1] - Pd[1]).abs().max())) / sc_)
            uF = [util(s, torch.tensor(S["tN"][k]).double(), torch.tensor(S["qb"][k]).double()) for k in range(len(kinds))]
            if st == "edit":
                tF, qF = fe(s); uF1 = util(s, tF, qF)
            for md, P in zip(MODES, (Pd, Ps)):
                uP = [util(s, P[0][k], P[1][k]) for k in range(len(kinds))]; RR = R[md][st]
                for kd in np.unique(kinds):
                    RR["case"].setdefault(kd, []).append([gn(uP[k], uF[k]) for k in np.flatnonzero(kinds == kd)])
                for sw, kk in SWEEPS.items():
                    ii = np.flatnonzero(np.isin(kinds, kk)); EF = torch.stack([uF[k] for k in ii]).max(0).values; EP = torch.stack([uP[k] for k in ii]).max(0).values
                    M = float(EF.max()); j = int(EP.argmax())
                    RR["env"][sw].append(dict(gn=gn(EP, EF), id_exact=float(EF[j]) >= (1 - 1e-6) * M, id_2pct=float(EF[j]) >= 0.98 * M))
                u1 = util(s, P[0][-1], P[1][-1])                          # stored single pattern
                RR["single"].append(gn(u1, uF1) if st == "edit" else float((u1 - util(s, s.tN, s.qb)).abs().quantile(0.9)))
    res[ts_name] = R; print(ts_name, f"{time.time() - t0:.0f}s", flush=True)


def summarise(Rs, st):
    o = {}
    for kd in sorted(set().union(*[R[st]["case"].keys() for R in Rs])):
        per = [x for R in Rs for x in R[st]["case"][kd]]; flat = np.concatenate([np.array(x) for x in per])
        o[kd] = dict(n_cases=len(flat), P90=float(np.quantile(flat, .9)), median=float(np.median(flat)), P90_graph_worst=float(np.quantile([max(x) for x in per], .9)))
    for sw in SWEEPS:
        E = [x for R in Rs for x in R[st]["env"][sw]]
        o["env_" + sw] = dict(n=len(E), P90=float(np.quantile([x["gn"] for x in E], .9)), median=float(np.median([x["gn"] for x in E])),
                              id_exact=float(np.mean([x["id_exact"] for x in E])), id_2pct=float(np.mean([x["id_2pct"] for x in E])))
    sv = [x for R in Rs for x in R[st]["single"]]
    o["single"] = dict(n=len(sv), P90=float(np.quantile(sv, .9)), what="gn edited (real_force_L p90_gov_norm)" if st == "edit" else "ordinary P90 (real_force_L ordinary_P90)")
    return o


summ = {md: {} for md in MODES}
for md in MODES:
    keys = list(res) + ["homog_all", "het_all"]
    for k in keys:
        Rs = [res[k][md]] if k in res else [v[md] for kk, v in res.items() if kk.startswith(k.split("_")[0] + "_")]
        summ[md][k] = {st: summarise(Rs, st) for st in states}
for st in states:
    for md in MODES:
        print(f"\n== {MTYPE} {md} | state {st}: per-case normalised governing error (P90 over graph x case) | envelope P90 / id_exact / id_2pct | single pattern")
        for k, oo in summ[md].items():
            o = oo[st]; cs = [kd for kd in o if not kd.startswith("env_") and kd != "single"]
            print(f"{k:18s} " + " ".join(f"{kd} {o[kd]['P90']:.3f}" for kd in cs) + " | " +
                  " ".join(f"{sw} {o['env_' + sw]['P90']:.3f}/{o['env_' + sw]['id_exact']:.2f}/{o['env_' + sw]['id_2pct']:.2f}" for sw in SWEEPS) + f" | single {o['single']['P90']:.4f}")
    print(f"\n== headline, state {st} (P90): envelope sw_both | rand_axles | rand_patch | rand_deadlive | rand_full | single")
    for k in ("homog_all", "het_all"):
        for md in MODES:
            o = summ[md][k][st]
            print(f"{k:10s} {md:6s} env {o['env_sw_both']['P90']:.4f} | axles {o['rand_axles']['P90']:.4f} | patch {o['rand_patch']['P90']:.4f} | "
                  f"deadlive {o['rand_deadlive']['P90']:.4f} | full {o['rand_full']['P90']:.4f} | single {o['single']['P90']:.4f}")
lc = np.array(lin_check); nl = np.array(nld)
budget = dict(n_loadable_min=int(nl.min()), n_loadable_median=float(np.median(nl)), n_loadable_max=int(nl.max()),
              super_graph_evals_per_structure_state="n_loadable (one batched call)", direct_graph_evals_per_case=1,
              t_direct_50plus1_cases_median_s=float(np.median(tim["direct50"])), t_unit_responses_median_s=float(np.median(tim["unit"])),
              t_superpose_51_cases_median_s=float(np.median(tim["super50"])))
print(f"\nlin_check max|q_super - q_direct| / max|q_direct| per (graph, state): max {lc.max():.3e} median {np.median(lc):.3e}  "
      f"({'should be round-off for LOADLIN' if MTYPE == 'LOADLIN' else 'F0 is not additive: this is the superposition defect'})")
print("budget", json.dumps(budget))
out = A.out or os.path.join(f"{Y2R}/pilot_L/unitload", "evalsuper_" + os.path.basename(A.model).replace(".pt", ".json"))
json.dump(dict(model=A.model, mtype=MTYPE, summary=summ, lin_check=dict(max=float(lc.max()), median=float(np.median(lc)), all=lc.tolist()), budget=budget,
               raw={k: {md: {st: dict(case=v[md][st]["case"], env=v[md][st]["env"], single=v[md][st]["single"]) for st in states} for md in MODES} for k, v in res.items()}),
          open(out, "w")); print("saved", out)
