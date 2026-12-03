"""Post hoc audit of train / final-test independence (new file; reads structure files only, no model; written 2026-11-25).
Per family, training = <root>/sprint_x_<fam>/truss_train, test = <root>/eaai_final_<fam>/final_test (homog files; the het
versions share the base geometry). For every test structure:
  same_seed     generator seed also present in training
  exact_geom    a training structure with the same node count and max |pos difference| < 1e-6 x span
  d_par         distance to the nearest training structure in generator-parameter space: all numeric entries of
                ds2_meta['params'] that vary in training + n_nodes, n_beams, n_truss, each divided by its training standard
                deviation; root-mean-square over the parameters; structures with a different string parameter are excluded
  d_ref         the same distance for training structures among themselves (leave-one-out): reference scale
Output: JSON with per-structure rows and a summary.   python code/eaai2_neardup_L.py --root /home/kewei/FEA_ds2 --out x.json"""
import argparse, glob, json, os
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--out", required=True); A = ap.parse_args()


def load(d):
    R = []
    for f in sorted(glob.glob(os.path.join(d, "*.npz"))):
        z = np.load(f, allow_pickle=True); m = json.loads(str(z["ds2_meta"])); p = dict(m["params"])
        p.update(n_nodes=m["n_nodes"], n_beams=m["n_beams"], n_truss=m["n_truss"])
        R.append(dict(file=os.path.relpath(f, A.root), seed=m["seed"], p=p, pos=z["pos"].astype(np.float64)))
    return R


res = {}
for fam in ("girder", "arch", "vierendeel"):
    tr = load(f"{A.root}/sprint_x_{fam}/truss_train"); te = load(f"{A.root}/eaai_final_{fam}/final_test")
    num = sorted(k for k, v in tr[0]["p"].items() if isinstance(v, (int, float)) and not isinstance(v, bool))
    cat = sorted(k for k, v in tr[0]["p"].items() if isinstance(v, (str, bool)))
    X = np.array([[float(r["p"][k]) for k in num] for r in tr]); sd = X.std(0); keep = sd > 1e-12 * (np.abs(X).max(0) + 1e-300)
    num = [k for k, q in zip(num, keep) if q]; X = X[:, keep] / sd[keep]; Y = np.array([[float(r["p"][k]) for k in num] for r in te]) / sd[keep]
    ct = [tuple(r["p"][k] for k in cat) for r in tr]; seeds = {r["seed"] for r in tr}
    def nn(y, c, skip=None):
        d = np.sqrt(((X - y) ** 2).mean(1)); d[[i for i, q in enumerate(ct) if q != c]] = np.inf
        if skip is not None: d[skip] = np.inf
        j = int(np.argmin(d)); return float(d[j]), j
    ref = [nn(X[i], ct[i], i)[0] for i in range(len(tr))]; rows = []
    for r, y in zip(te, Y):
        d, j = nn(y, tuple(r["p"][k] for k in cat)); span = np.ptp(r["pos"][:, 0])
        ex = any(t["pos"].shape == r["pos"].shape and np.abs(t["pos"] - r["pos"]).max() < 1e-6 * span for t in tr)
        rows.append(dict(file=r["file"], seed=r["seed"], same_seed=r["seed"] in seeds, exact_geom=bool(ex), d_par=d, nn_file=tr[j]["file"]))
    dp = np.array([r["d_par"] for r in rows]); rf = np.array(ref); rf = rf[np.isfinite(rf)]
    res[fam] = dict(n_train=len(tr), n_test=len(te), params=num, cat=cat, same_seed=int(sum(r["same_seed"] for r in rows)),
                    exact_geom=int(sum(r["exact_geom"] for r in rows)), seed_range_train=[min(seeds), max(seeds)],
                    seed_range_test=[min(r["seed"] for r in rows), max(r["seed"] for r in rows)],
                    d_par_test=dict(min=float(dp.min()), p10=float(np.quantile(dp, .1)), median=float(np.median(dp)), p90=float(np.quantile(dp, .9))),
                    d_ref_train=dict(min=float(rf.min()), p10=float(np.quantile(rf, .1)), median=float(np.median(rf)), p90=float(np.quantile(rf, .9))), rows=rows)
    print(fam, {k: v for k, v in res[fam].items() if k != "rows"}, flush=True)
json.dump(res, open(A.out, "w"), indent=1)
