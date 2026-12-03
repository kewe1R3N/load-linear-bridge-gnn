"""diag8-style decision analysis on the multi-load models: compute stage (CPU, read-only on models and data).
  python code/diag8_newmodels_compute_L.py {F0|LOADLIN|LOADNL} MODEL.pt OUT_ROWS.pkl
Per structure (edited state, single-member I,J x2 edit as in the test protocol), for
  test : pilot_L/multiload/test_{homog,het}_{fam}.pkl  (truss_test_audit [0:100], edit rng(1); = diag8 test structures)
  cal  : pilot_L/loadlin/cal_multiload/cal_{homog,het}_{fam}.pkl (truss_test_audit [100:250], edit rng(2); = diag8 calibration
         structures, built by code/build_multiload_cal_L.py)
stores member utilisations (real_force_L.util) for
  single : the stored original load pattern; FE by real_force_L.fe on the edited graph (as diag8 / eval_multiload_*)
  env    : per-member max over the 40 sweep positions (sw_patch + sw_axle2); FE labels from the pickles
plus homogeneity checks done by re-prediction (as diag3 did for "missed violation at 1.02"):
  Mh102 / Mh098 : predicted max u for the stored pattern scaled so that the true max u = 1.02 / 0.98
  env_Mh102     : predicted envelope max with all 40 sweep loads scaled so that the true envelope max = 1.02 (first 10 graphs per file)
Model construction / loading identical to code/eval_multiload_L.py (F0) and code/eval_multiload_loadlin_L.py (LOADLIN, LOADNL)."""
import os, sys, glob, types, pickle, hashlib, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np
Y2R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KIND, MODEL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
src = open(f"{Y2R}/code/real_force_L.py").read().split("\n")
defs = "\n".join(src[:next(i for i, l in enumerate(src) if l.startswith("t0 = time.time(); train"))]).replace('dev = "cuda"', 'dev = "cpu"')
sys.argv = ["real_force_L.py", "--out", "/tmp", "--arm", "F0", "--train", "_het", "--d", "256"]
g = {"__file__": f"{Y2R}/code/real_force_L.py", "__name__": "rfl"}; exec(compile(defs, f"{Y2R}/code/real_force_L.py", "exec"), g)
torch, L, util, collate, load, fe = (g[k] for k in ("torch", "L", "util", "collate", "load", "fe"))
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
if KIND == "F0":
    m = L.GNNForceL(d=256, global_mode="vnode")
else:
    sys.path.insert(0, f"{Y2R}/code"); import models_loadlin_L as LL
    m = LL.GNNLoadLin(d=256, **(dict(nonlin=True, nl_norm="none") if KIND == "LOADNL" else {}))
m.load_state_dict(torch.load(MODEL, map_location="cpu")); m.eval()
SW = ("sw_patch", "sw_axle2"); NCHECK = 10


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
    return [util(s, o["truss"][k * mt:(k + 1) * mt].double(), o["beam"][k * mb:(k + 1) * mb].double()).numpy() for k in range(len(items))]


def ghash(f):
    z = np.load(f); return hashlib.md5(np.round(z["pos"], 5).tobytes() + z["beam_index"].tobytes()).hexdigest()


rows = []; t0 = time.time()
for split, pat in (("test", f"{Y2R}/pilot_L/multiload/test_*.pkl"), ("cal", f"{Y2R}/pilot_L/loadlin/cal_multiload/cal_*.pkl")):
    for path in sorted(glob.glob(pat)):
        st_, fam = os.path.basename(path)[:-4].split("_")[1:]; D = pickle.load(open(path, "rb"))
        for gi, G in enumerate(D["graphs"]):
            b = load(G["file"]); be = edited(b, G["e"]); kinds = np.array(G["kinds"]); S = G["states"]["edit"]
            ii = np.flatnonzero(np.isin(kinds, SW)); assert len(ii) == 40
            tF, qF = fe(be); uFs = util(be, tF, qF).numpy(); M = float(uFs.max())
            f0 = be.load_vec.numpy()[:, 2]
            uFe = np.stack([util(be, torch.tensor(S["tN"][k]).double(), torch.tensor(S["qb"][k]).double()).numpy() for k in ii]).max(0)
            Me = float(uFe.max())
            Fz = [f0, f0 * 1.02 / M, f0 * 0.98 / M] + [S["Fz"][k] for k in ii]
            if gi < NCHECK: Fz += [S["Fz"][k] * 1.02 / Me for k in ii]
            U = predict(be, Fz)
            uPs = U[0]; uPe = np.stack(U[3:43]).max(0)
            r = dict(split=split, set=st_, fam=fam, f=os.path.basename(G["file"]), e=G["e"], gh=ghash(G["file"]),
                     uF=uFs.astype(np.float64), uP=uPs.astype(np.float64), uFe=uFe, uPe=uPe,
                     Mh102=float(U[1].max()), Mh098=float(U[2].max()))
            if gi < NCHECK: r["env_Mh102"] = float(np.stack(U[43:83]).max(0).max())
            rows.append(r)
        print(split, st_, fam, len(rows), f"{time.time() - t0:.0f}s", flush=True)
pickle.dump(dict(kind=KIND, model=MODEL, rows=rows), open(OUT, "wb")); print("saved", OUT)
