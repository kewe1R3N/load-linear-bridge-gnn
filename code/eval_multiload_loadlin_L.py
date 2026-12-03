"""Evaluate an F0 model (L.GNNForceL d=256 vnode, as trained by real_force_L.py) on the fixed multi-load test sets
(pilot_L/multiload/test_*.pkl, built by build_multiload_L.py). CPU by default.
  python code/eval_multiload_L.py MODEL.pt [--out results.json] [--states edit,base] [--d 256]
  (this copy, eval_multiload_loadlin_L.py: GNNLoadLin checkpoints; add --nonlin 1 [--nl_norm rms] for the LOADNL twin)
Metrics (u = utilisation as real_force_L.util, FE labels from the pickles):
  per case  : gn = max over governing members (u_FE >= 0.5 max u_FE, of THAT case) of |u_pred - u_FE| / max u_FE;
              reported per family: P90 / median over all (graph, case) pairs, and P90 over graphs of the worst case.
  envelope  : per sweep (sw_patch: 20 positions of a 20 %-span patch; sw_axle2: 20 positions of a 2-axle group) and for
              both sweeps together (sw_both, 40 positions): U_env = max over positions, per member, for FE and prediction;
              env_gn = max over envelope-governing members (U_FE_env >= 0.5 max) of |U_pred_env - U_FE_env| / max U_FE_env,
              P90 over graphs; id_exact = fraction of graphs where the FE envelope of argmax(U_pred_env) is the maximum
              (relative tolerance 1e-6, so mirror-symmetric ties count as identified); id_2pct = within 2 % of the maximum.
  single    : the stored single pattern (real_force_L evaluation): gn on the edited state, ordinary P90 on the base state.
"""
import argparse, json, os, pickle, sys, glob, types, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np
Y2R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("--out", default=""); ap.add_argument("--dir", default=f"{Y2R}/pilot_L/multiload")
ap.add_argument("--states", default="edit,base"); ap.add_argument("--d", type=int, default=256); ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--nonlin", type=int, default=0, help="1: checkpoint is the nonlinear twin GNNLoadLin(nonlin=True) (arm LOADNL)")
ap.add_argument("--nl_norm", default="none", choices=("none", "rms"), help="twin only: as --ll_nl_norm in training")
A = ap.parse_args()
src = open(f"{Y2R}/code/real_force_L.py").read().split("\n")
defs = "\n".join(src[:next(i for i, l in enumerate(src) if l.startswith("t0 = time.time(); train"))]).replace('dev = "cuda"', 'dev = "cpu"')
sys.argv = ["real_force_L.py", "--out", "/tmp", "--arm", "F0", "--train", "_het", "--d", str(A.d)]
g = {"__file__": f"{Y2R}/code/real_force_L.py", "__name__": "rfl"}; exec(compile(defs, f"{Y2R}/code/real_force_L.py", "exec"), g)
torch, L, util, collate, load, fe = (g[k] for k in ("torch", "L", "util", "collate", "load", "fe")); torch.set_num_threads(A.threads)
sys.path.insert(0, f"{Y2R}/code"); import models_loadlin_L as LL; m = LL.GNNLoadLin(d=A.d, **(dict(nonlin=True, nl_norm=A.nl_norm) if A.nonlin else {})); m.load_state_dict(torch.load(A.model, map_location="cpu")); m.eval()


def edited(b, e):
    be = types.SimpleNamespace(**vars(b))
    for k in ("beam_Iy", "beam_Iz", "beam_J"):
        v = getattr(b, k).clone(); v[e] *= 2.0; setattr(be, k, v)
    return be


def predict(s, Fz):
    items = []
    for fz in Fz:
        c = types.SimpleNamespace(**vars(s)); X = np.zeros((len(fz), 3)); X[:, 2] = fz; c.load_vec = torch.tensor(X); items.append(c)
    with torch.no_grad():
        o = m.forward_all(collate(items))
    mt, mb = s.member_index.shape[1], s.beam_index.shape[1]
    return [(o["truss"][k * mt:(k + 1) * mt].double(), o["beam"][k * mb:(k + 1) * mb].double()) for k in range(len(items))]


def gn(uP, uF):
    M = uF.max(); gov = uF >= 0.5 * M; return float((uP - uF).abs()[gov].max() / M)


SWEEPS = {"sw_patch": ("sw_patch",), "sw_axle2": ("sw_axle2",), "sw_both": ("sw_patch", "sw_axle2")}
res = {}; t0 = time.time(); states = A.states.split(",")
for path in sorted(glob.glob(f"{A.dir}/test_*.pkl")):
    ts_name = os.path.basename(path)[5:-4]; D = pickle.load(open(path, "rb"))
    R = {st: dict(case={}, env={k: [] for k in SWEEPS}, single=[]) for st in states}
    for G in D["graphs"]:
        b = load(G["file"]); be = edited(b, G["e"]); kinds = np.array(G["kinds"])
        for st in states:
            s = be if st == "edit" else b; S = G["states"][st]
            P = predict(s, S["Fz"])
            uF = [util(s, torch.tensor(S["tN"][k]).double(), torch.tensor(S["qb"][k]).double()) for k in range(len(kinds))]
            uP = [util(s, *P[k]) for k in range(len(kinds))]
            for kd in np.unique(kinds):
                R[st]["case"].setdefault(kd, []).append([gn(uP[k], uF[k]) for k in np.flatnonzero(kinds == kd)])
            for sw, kk in SWEEPS.items():
                ii = np.flatnonzero(np.isin(kinds, kk)); EF = torch.stack([uF[k] for k in ii]).max(0).values; EP = torch.stack([uP[k] for k in ii]).max(0).values
                M = float(EF.max()); j = int(EP.argmax())
                R[st]["env"][sw].append(dict(gn=gn(EP, EF), id_exact=float(EF[j]) >= (1 - 1e-6) * M, id_2pct=float(EF[j]) >= 0.98 * M))
            (t1, q1), = predict(s, [s.load_vec.numpy()[:, 2]])          # stored single pattern
            if st == "edit":
                tF, qF = fe(s); R[st]["single"].append(gn(util(s, t1, q1), util(s, tF, qF)))
            else:
                R[st]["single"].append(float((util(s, t1, q1) - util(s, s.tN, s.qb)).abs().quantile(0.9)))
    res[ts_name] = R; print(ts_name, f"{time.time() - t0:.0f}s", flush=True)


def summarise(Rs):
    out = {}
    for st in states:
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
        out[st] = o
    return out


summ = {k: summarise([v]) for k, v in res.items()}
for grp in ("homog", "het"):
    summ[f"{grp}_all"] = summarise([v for k, v in res.items() if k.startswith(grp + "_")])
for st in states:
    print(f"\n== state {st}: per-case normalised governing error (P90 over graph x case) | envelope P90 / id_exact / id_2pct | single pattern")
    for k, o in summ.items():
        o = o[st]; cs = [kd for kd in o if not kd.startswith("env_") and kd != "single"]
        print(f"{k:18s} " + " ".join(f"{kd} {o[kd]['P90']:.3f}" for kd in cs) + " | " +
              " ".join(f"{sw} {o['env_' + sw]['P90']:.3f}/{o['env_' + sw]['id_exact']:.2f}/{o['env_' + sw]['id_2pct']:.2f}" for sw in SWEEPS) + f" | single {o['single']['P90']:.4f}")
out = A.out or os.path.join(A.dir, "eval_" + os.path.basename(A.model).replace(".pt", ".json"))
json.dump(dict(model=A.model, summary=summ, raw={k: {st: dict(case=v[st]["case"], env=v[st]["env"], single=v[st]["single"]) for st in states} for k, v in res.items()}),
          open(out, "w")); print("saved", out)
