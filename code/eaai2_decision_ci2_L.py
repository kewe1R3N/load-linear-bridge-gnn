"""Paired intervals for the HL-93 Strength I check-flip measures on the sealed test (new file, post hoc, 2026-12-02, added
in response to an external review: the flip rates of the decision table had no intervals, and the unsafe flips were given
only as a share of all frames). No model is run: the frozen prediction files of L and N (150 epochs, seeds 0, 1, 2) are read
with the unchanged per-structure routine of eaai2_decision_L.process_file (env 'hl93_strength'); the bootstrap is that of
eaai2_decision_ci_L.py (2000 replicates, seed 20261114, base geometries resampled with replacement within each family).

Measures, per section regime (edit state, main members, envelope over the HL-93 Strength I cases of a frame):
  flip         FE and predicted frame maximum on different sides of 1.0             (share of all frames)
  unsafe       FE maximum > 1.0 and predicted maximum <= 1.0                          (share of all frames)
  unsafe_cond  unsafe flips / frames with FE maximum > 1.0  (missed exceedances; ratio of sums, per seed and in the bootstrap)
  flip_near    flips / frames with |FE maximum - 1| <= 0.10
Delta = mean over seeds of (rate_L - rate_N), percentage points, 95 % percentile interval.

  python code/eaai2_decision_ci2_L.py --pred eaai_v2/results/sealed/final_v2/pred_test --out eaai_v2/results/sealed/compile_20261129/decision_ci2_flips.json
"""
import argparse, glob, json, os, sys, zipfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eaai2_common_L as EC  # noqa: E402
_g = EC.guard_v2; EC.guard_v2 = lambda p, sealed=False: _g(p, True)          # post hoc read of the sealed prediction files
import eaai2_decision_L as DEC  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--pred", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--models", default="L_e150,N_e150"); ap.add_argument("--nboot", type=int, default=2000); ap.add_argument("--boot_seed", type=int, default=20261114)
A = ap.parse_args(); MODS = A.models.split(","); SEEDS = (0, 1, 2); ENV = "hl93_strength"
rows = {}
for m in MODS:
    for s in SEEDS:
        d = {}
        for f in sorted(glob.glob(os.path.join(A.pred, f"{m}_s{s}__test_*.npz"))):
            zf = zipfile.ZipFile(f); st = DEC.small(zf, "blk_state").astype(str); bid = DEC.small(zf, "blk_base_id").astype(str)[st == "edit"]
            recs = DEC.process_file(f)["recs"]; assert len(recs) == len(bid), f
            for r, b in zip(recs, bid):
                e = r["env"][ENV]; assert e is not None, f
                d[(r["set"], r["fam"], str(b))] = dict(flip=float(e["flip"]), unsafe=float(e["unsafe_flip"]), exceed=float(e["maxF"] > 1.0),
                                                       near=float(abs(e["maxF"] - 1.0) <= 0.10), maxF=e["maxF"])
        rows[(m, s)] = d; print(m, s, len(d), flush=True)
keys = sorted(rows[(MODS[0], 0)]); assert all(sorted(v) == keys for v in rows.values()), "structures differ between files"
for k in keys:                                                                 # FE side must be identical across models / seeds
    v = [rows[ms][k]["maxF"] for ms in rows]; assert max(v) - min(v) < 1e-6 * max(1.0, abs(v[0])), k
geo = sorted({(k[1], k[2]) for k in keys}); gi = {g: i for i, g in enumerate(geo)}; gfam = np.array([g[0] for g in geo])
rng = np.random.default_rng(A.boot_seed); W = np.zeros((A.nboot, len(geo)))
for f in sorted(set(gfam)):
    ids = np.flatnonzero(gfam == f); W[:, ids] = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=A.nboot)
MEAS = {"flip": ("flip", None), "unsafe": ("unsafe", None), "unsafe_cond": ("unsafe", "exceed"), "flip_near": ("flip", "near")}
out = dict(definitions=__doc__, nboot=A.nboot, boot_seed=A.boot_seed, n_geometries=len(geo), results={})
for reg in sorted({k[0] for k in keys}):
    kk = [k for k in keys if k[0] == reg]; g = np.array([gi[(k[1], k[2])] for k in kk]); w = W[:, g]; o = {}
    for ms, (num, den) in MEAS.items():
        X = {m: np.array([[rows[(m, s)][k][num] for k in kk] for s in SEEDS]) for m in MODS}
        D = np.array([rows[(MODS[0], 0)][k][den] for k in kk]) if den else np.ones(len(kk))
        rate = {m: (X[m] * D).sum(1) / D.sum() for m in MODS}                                   # per seed
        diff = ((X[MODS[0]] - X[MODS[1]]) * D).mean(0)                                          # per structure, mean over seeds
        rep = (w * diff).sum(1) / (w * D).sum(1)
        o[ms] = dict(n=len(kk), n_den=int(D.sum()), **{f"rate_{m}_per_seed": rate[m].tolist() for m in MODS},
                     **{f"count_{m}_per_seed": (X[m] * D).sum(1).astype(int).tolist() for m in MODS},
                     **{f"rate_{m}": float(rate[m].mean()) for m in MODS}, delta=float(rate[MODS[0]].mean() - rate[MODS[1]].mean()),
                     ci95=[float(np.quantile(rep, .025)), float(np.quantile(rep, .975))])
        print(reg, ms, {k: (np.round(v, 4).tolist() if isinstance(v, list) else round(v, 4) if isinstance(v, float) else v) for k, v in o[ms].items()}, flush=True)
    out["results"][reg] = o
os.makedirs(os.path.dirname(A.out), exist_ok=True); json.dump(out, open(A.out, "w"), indent=1); print("written", A.out)
