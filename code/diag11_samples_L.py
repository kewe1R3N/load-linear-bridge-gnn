"""diag11: fixed evaluation load samples for D (governing metric) and E (cancellation), shared by all models.
  python code/diag11_samples_L.py [--n 50]
For every test structure in pilot_L/diag10/feH_edit.pkl (600, state edit) and every distribution in
diag11_common_L.E_DISTS (iid_pos, rand_sign, alt, single, sin_pos, sin_sgn): --n unit-norm coefficient vectors
(positive = downward), RNG default_rng([set index, graph index, 1100 + distribution index]).
Output: pilot_L/diag11/samples_DE.pkl  {testset: [ {file, ld, dist: (n, n_ld) array} ]}
"""
import argparse, os, pickle
import numpy as np
import diag10_common_L as C
import diag11_common_L as D

ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=50); A = ap.parse_args()
OUT = f"{C.Y2R}/pilot_L/diag11"; os.makedirs(OUT, exist_ok=True)
cache = pickle.load(open(f"{C.Y2R}/pilot_L/diag10/feH_edit.pkl", "rb")); res = {}
for si, ts in enumerate(C.TESTSETS):
    fam = ts.split("_")[1]; res[ts] = []
    for (gi, G, b, be, ld), ch in zip(C.iter_testset(ts, len(cache[ts])), cache[ts]):
        assert ch["file"] == G["file"] and np.array_equal(ch["ld"], ld)
        geo = D.Geo(be, ld); a_orig = -be.load_vec.numpy()[ld, 2].astype(np.float64)
        rec = dict(file=G["file"], ld=ld, npat_alt=len(geo.pats))
        for di, dn in enumerate(D.E_DISTS):
            rec[dn] = D.sample_dist(dn, geo, np.random.default_rng([si, gi, 1100 + di]), A.n, fam, a_orig)
        res[ts].append(rec)
    print(ts, len(res[ts]), "alt patterns min", min(r["npat_alt"] for r in res[ts]), flush=True)
pickle.dump(res, open(f"{OUT}/samples_DE.pkl", "wb")); print("saved")
