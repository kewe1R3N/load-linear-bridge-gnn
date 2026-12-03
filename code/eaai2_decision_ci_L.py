"""Paired intervals for the pre-declared decision-level measures on the sealed test (new file, post hoc, 2026-11-29; approved
by the author the same day). No model is run: the frozen prediction files of L and N (150 epochs, seeds 0, 1, 2) are read
with the unchanged per-structure routine of eaai2_decision_L.process_file, and the bootstrap of eaai2_stats_L.run_stats is
reproduced (2000 replicates, seed 20261114, base geometries resampled with replacement within each family; a drawn geometry
brings both section regimes).

Measures (edit state, main members, envelope sw_both), per section regime:
  miss99   governing member missed beyond 1 % of the FE frame maximum            -> the key secondary criterion of the protocol:
           L below N in both regimes with a paired interval that excludes zero
  under5   predicted frame maximum more than 5 % below the FE maximum (descriptive; counts and intervals)
Reported: rate per seed and model, counts, Delta = mean over seeds of (rate_L - rate_N) with its 95 % percentile interval.

  python code/eaai2_decision_ci_L.py --pred eaai_v2/results/sealed/final_v2/pred_test --out eaai_v2/results/sealed/compile_20261129/decision_ci.json
"""
import argparse, glob, json, os, sys, zipfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eaai2_common_L as EC  # noqa: E402
_g = EC.guard_v2; EC.guard_v2 = lambda p, sealed=False: _g(p, True)          # post hoc read of the sealed prediction files
import eaai2_decision_L as DEC  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--pred", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--models", default="L_e150,N_e150"); ap.add_argument("--nboot", type=int, default=2000); ap.add_argument("--boot_seed", type=int, default=20261114)
A = ap.parse_args(); MODS = A.models.split(","); SEEDS = (0, 1, 2); MEAS = {"miss99": lambda e: float(e["miss_tol99"]), "under5": lambda e: float(e["signed"] < -0.05)}
rows = {}                                                                     # (model, seed) -> {(set, fam, base_id): {measure: value}}
for m in MODS:
    for s in SEEDS:
        d = {}
        for f in sorted(glob.glob(os.path.join(A.pred, f"{m}_s{s}__test_*.npz"))):
            zf = zipfile.ZipFile(f); st = DEC.small(zf, "blk_state").astype(str); bid = DEC.small(zf, "blk_base_id").astype(str)[st == "edit"]
            recs = DEC.process_file(f)["recs"]; assert len(recs) == len(bid), f
            for r, b in zip(recs, bid): d[(r["set"], r["fam"], str(b))] = {k: fn(r["env"]["env_sw_both"]) for k, fn in MEAS.items()}
        rows[(m, s)] = d; print(m, s, len(d), flush=True)
keys = sorted(rows[(MODS[0], 0)]); assert all(sorted(v) == keys for v in rows.values()), "structures differ between files"
geo = sorted({(k[1], k[2]) for k in keys}); gi = {g: i for i, g in enumerate(geo)}; gfam = np.array([g[0] for g in geo])
rng = np.random.default_rng(A.boot_seed); W = np.zeros((A.nboot, len(geo)))
for f in sorted(set(gfam)):
    ids = np.flatnonzero(gfam == f); W[:, ids] = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=A.nboot)
out = dict(definitions=__doc__, nboot=A.nboot, boot_seed=A.boot_seed, n_geometries=len(geo), results={})
for reg in sorted({k[0] for k in keys}):
    kk = [k for k in keys if k[0] == reg]; g = np.array([gi[(k[1], k[2])] for k in kk]); o = {}
    for ms in MEAS:
        X = {m: np.array([[rows[(m, s)][k][ms] for k in kk] for s in SEEDS]) for m in MODS}          # (seed, structure)
        d = (X[MODS[0]] - X[MODS[1]]).mean(0); w = W[:, g]; rep = (w * d).sum(1) / w.sum(1)
        o[ms] = dict(n=len(kk), **{f"rate_{m}_per_seed": X[m].mean(1).tolist() for m in MODS}, **{f"count_{m}_per_seed": X[m].sum(1).astype(int).tolist() for m in MODS},
                     **{f"rate_{m}": float(X[m].mean()) for m in MODS}, delta=float(d.mean()), ci95=[float(np.quantile(rep, .025)), float(np.quantile(rep, .975))])
        print(reg, ms, {k: (np.round(v, 4).tolist() if isinstance(v, list) else round(v, 4) if isinstance(v, float) else v) for k, v in o[ms].items()}, flush=True)
    out["results"][reg] = o
os.makedirs(os.path.dirname(A.out), exist_ok=True); json.dump(out, open(A.out, "w"), indent=1); print("written", A.out)
