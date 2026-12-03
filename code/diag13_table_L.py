"""diag13 step 3: tables, paired bootstrap, flips, decomposition, plots from pilot_L/diag13/rows/<TAG>.pkl.
Output: pilot_L/diag13/{cells.csv, pairs.csv, contrasts.csv, struct_flips.csv, decomp.csv, summary.json, tables.md, *.png}.
DEVELOPMENT SET, EXPLORATORY.

Per structure and cell (coverage c, alpha): the metric is averaged over the loads of that cell (3 window positions x
2 sides for c15 / c40 / ax2; 2 sides for c100). 'fa' = the signed antisymmetric part alone (fixed-scale metrics only).
Seed-mean ('mean'): per-structure metric averaged over the 3 seeds for medians / P90s of a model is NOT used; instead,
as in ENDPOINTS, statistics are computed per seed and then averaged over seeds. Paired differences use matched seeds
(L s with Jft s / U s). Bootstrap: 2000 resamples of structures (stratified by family for *_all groups), seed 20261114,
the same resample used for every seed; the 'mean' row's interval is that of the seed-averaged statistic.
"""
import csv, json, os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pilot_L", "diag13")
TESTSETS = [f"{h}_{f}" for h in ("homog", "het") for f in ("vierendeel", "arch", "girder")]
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
COVS = ("c15", "c40", "c100", "ax2")
METRICS = ("gn", "eb", "ebs", "ebg", "ew", "dmax")
FIXED = ("eb", "ebs", "ebg", "ew", "dmax")
NB = 2000
MODELS = {"L": [f"L{s}" for s in range(3)], "Jft": [f"Jft{s}" for s in range(3)], "U": [f"U{s}" for s in range(3)],
          "N": [f"N{s}" for s in range(3)], "J": ["J0"]}
MODELS = {k: [t for t in v if os.path.exists(f"{OUT}/rows/{t}.pkl")] for k, v in MODELS.items()}
MODELS = {k: v for k, v in MODELS.items() if v}
PAIRS = [("L", "Jft"), ("L", "U")] + ([("L", "N")] if len(MODELS.get("N", [])) == 3 else [])

# ------------------------------------------------------------------ load
raw = {}; rows = None; ts_of = None
for m, tags in MODELS.items():
    for t in tags:
        d = pickle.load(open(f"{OUT}/rows/{t}.pkl", "rb")); rows = rows or d["rows"]
        ts_l, X = [], {k: [] for k in METRICS + ("umax",) if k not in ("ebs", "ebg")}
        for ts in TESTSETS:
            for r in d["data"][ts]:
                ts_l.append(ts)
                for k in X: X[k].append(r[k])
        raw[t] = {k: np.array(v) for k, v in X.items()}
        # ebs: |du| max scaled by the max FE utilisation of the symmetric part f_s (alpha 0 row) of the SAME base load
        rr = d["rows"]; i0 = {(r["layout"], r["side"]): i for i, r in enumerate(rr) if r["comp"] == "alpha" and r["alpha"] == 0.0}
        den = raw[t]["umax"][:, [i0[(r["layout"], r["side"])] for r in rr]]
        raw[t]["ebs"] = raw[t]["eb"] / den
        # ebg: the same fixed per-base scale, but max over the governing members only (= gn * max u_FE(row) / max u_FE(f_s))
        raw[t]["ebg"] = raw[t]["gn"] * raw[t]["umax"] / den
        if ts_of is None: ts_of = np.array(ts_l)
        assert np.array_equal(ts_of, np.array(ts_l))
NS = len(ts_of)
cov_r = np.array([r["cov"] for r in rows]); pos_r = np.array([r["pos"] for r in rows]); comp_r = np.array([r["comp"] for r in rows])
al_r = np.array([r["alpha"] for r in rows], dtype=float); side_r = np.array([r["side"] for r in rows])


def cellmask(c, a, pos=None):
    m = cov_r == c
    if pos is not None: m &= pos_r == pos
    return m & (comp_r == "fa") if a == "fa" else m & (comp_r == "alpha") & np.isclose(al_r, a)


CELLS = [(c, a) for c in COVS for a in ALPHAS + ("fa",)]
V = {t: {k: {cl: raw[t][k][:, cellmask(*cl)].mean(1) for cl in CELLS} for k in METRICS + ("umax",)} for t in raw}
GROUPS = {ts: np.flatnonzero(ts_of == ts) for ts in TESTSETS}
GROUPS["homog_all"] = np.flatnonzero(np.char.startswith(ts_of.astype(str), "homog"))
GROUPS["het_all"] = np.flatnonzero(np.char.startswith(ts_of.astype(str), "het"))
GORDER = ["homog_arch", "het_arch", "homog_girder", "het_girder", "homog_vierendeel", "het_vierendeel", "homog_all", "het_all"]
rng = np.random.default_rng(20261114)
BOOT = {}
for g in GORDER:
    idx = GROUPS[g]; fams = np.array([ts_of[i].split("_")[1] for i in idx])
    B = np.concatenate([rng.choice(np.flatnonzero(fams == f), (NB, (fams == f).sum())) for f in sorted(set(fams))], 1)
    BOOT[g] = B                      # positions into idx


def q90(x, axis=None): return np.quantile(x, 0.9, axis=axis)


def valid(t, k, cl):
    v = V[t][k][cl]; return np.isfinite(v).all()


# ------------------------------------------------------------------ cells (per model, seed)
cells = []
for g in GORDER:
    idx = GROUPS[g]
    for m, tags in MODELS.items():
        for k in METRICS:
            for cl in CELLS:
                if cl[1] == "fa" and k == "gn": continue
                if not all(valid(t, k, cl) for t in tags): continue
                med = [float(np.median(V[t][k][cl][idx])) for t in tags]; p90 = [float(q90(V[t][k][cl][idx])) for t in tags]
                r = dict(group=g, model=m, metric=k, cov=cl[0], alpha=cl[1], n=len(idx))
                for s, t in enumerate(tags): r[f"med_s{t[-1]}"] = med[s]; r[f"p90_s{t[-1]}"] = p90[s]
                r["med_mean"] = float(np.mean(med)); r["p90_mean"] = float(np.mean(p90)); cells.append(r)
# truth scale
for g in GORDER:
    idx = GROUPS[g]
    for cl in CELLS:
        if cl[1] == "fa": continue
        v = V["L0"]["umax"][cl][idx]; cells.append(dict(group=g, model="FE", metric="umax_over_Uref", cov=cl[0], alpha=cl[1], n=len(idx),
                                                        med_mean=float(np.median(v)), p90_mean=float(q90(v))))

# ------------------------------------------------------------------ paired differences
pairs = []; DIFF = {}
for g in GORDER:
    idx = GROUPS[g]; B = BOOT[g]
    for A_, B_ in PAIRS:
        for k in METRICS:
            for cl in CELLS:
                if cl[1] == "fa" and k == "gn": continue
                if not all(valid(t, k, cl) for t in MODELS[A_] + MODELS[B_]): continue
                ds, p90d, bm, bp, fr = [], [], [], [], []
                for ta, tb in zip(MODELS[A_], MODELS[B_]):
                    va, vb = V[ta][k][cl][idx], V[tb][k][cl][idx]
                    if k == "dmax": va, vb = np.abs(va), np.abs(vb)          # |signed max-util error| for ranking
                    d = va - vb; ds.append(d); DIFF[(g, A_, B_, k, cl, ta[-1])] = d
                    p90d.append(q90(va) - q90(vb)); fr.append(float((d < 0).mean()))
                    bm.append(d[B].mean(1)); bp.append(q90(va[B], axis=1) - q90(vb[B], axis=1))
                bm, bp = np.array(bm), np.array(bp)
                for s in range(len(ds) + 1):
                    if s < len(ds):
                        mean_d, p90_d, bmm, bpp, f_, sd = ds[s].mean(), p90d[s], bm[s], bp[s], fr[s], str(s)
                    else:
                        dm = np.mean(ds, 0); mean_d, p90_d, bmm, bpp, sd = dm.mean(), np.mean(p90d), bm.mean(0), bp.mean(0), "mean"
                        f_ = float((dm < 0).mean())
                    pairs.append(dict(group=g, pair=f"{A_}-{B_}", metric=k, cov=cl[0], alpha=cl[1], seed=sd,
                                      mean_diff=float(mean_d), mean_lo=float(np.quantile(bmm, .025)), mean_hi=float(np.quantile(bmm, .975)),
                                      p90_diff=float(p90_d), p90_lo=float(np.quantile(bpp, .025)), p90_hi=float(np.quantile(bpp, .975)),
                                      median_diff=float(np.median(ds[s] if s < len(ds) else np.mean(ds, 0))), frac_A_better=f_))

# ------------------------------------------------------------------ contrasts of the per-structure mean gap
contr = []
for g in GORDER:
    idx = GROUPS[g]; B = BOOT[g]
    for A_, B_ in PAIRS:
        for k in METRICS:
            defs = [(f"alpha1-alpha0@{c}", (c, 1.0), (c, 0.0)) for c in COVS] + \
                   [(f"c15-c100@a{a}", ("c15", a), ("c100", a)) for a in (0.0, 1.0)] + [(f"c40-c100@a{a}", ("c40", a), ("c100", a)) for a in (0.0, 1.0)] + \
                   [(f"ax2-c100@a{a}", ("ax2", a), ("c100", a)) for a in (0.0, 1.0)]
            for nm, c1, c2 in defs:
                if (g, A_, B_, k, c1, "0") not in DIFF or (g, A_, B_, k, c2, "0") not in DIFF: continue
                vals, bs = [], []
                for s in [t[-1] for t in MODELS[A_]]:
                    x = DIFF[(g, A_, B_, k, c1, s)] - DIFF[(g, A_, B_, k, c2, s)]; vals.append(x.mean()); bs.append(x[B].mean(1))
                bs = np.array(bs); r = dict(group=g, pair=f"{A_}-{B_}", metric=k, contrast=nm)
                for s, v in enumerate(vals): r[f"s{s}"] = float(v); r[f"s{s}_lo"] = float(np.quantile(bs[s], .025)); r[f"s{s}_hi"] = float(np.quantile(bs[s], .975))
                r["mean"] = float(np.mean(vals)); r["mean_lo"] = float(np.quantile(bs.mean(0), .025)); r["mean_hi"] = float(np.quantile(bs.mean(0), .975))
                contr.append(r)

# ------------------------------------------------------------------ structure-level ranking changes (seed-stable)
sflip = []
REF = ("c100", 0.0)
for g in GORDER:
    idx = GROUPS[g]
    for A_, B_ in PAIRS:
        for k in METRICS:
            if (g, A_, B_, k, REF, "0") not in DIFF: continue
            ref = np.array([DIFF[(g, A_, B_, k, REF, s)] for s in "012"])
            for cl in CELLS:
                if (g, A_, B_, k, cl, "0") not in DIFF: continue
                x = np.array([DIFF[(g, A_, B_, k, cl, s)] for s in "012"])
                Abet3 = (x < 0).all(0); Bbet3 = (x > 0).all(0); rA3 = (ref < 0).all(0); rB3 = (ref > 0).all(0)
                sflip.append(dict(group=g, pair=f"{A_}-{B_}", metric=k, cov=cl[0], alpha=cl[1], n=len(idx),
                                  A_better_all3=float(Abet3.mean()), B_better_all3=float(Bbet3.mean()),
                                  flip_Aref_to_Bcell_all3=float((rA3 & Bbet3).mean()), flip_Bref_to_Acell_all3=float((rB3 & Abet3).mean()),
                                  seed_sign_agree=float(((x < 0).all(0) | (x > 0).all(0)).mean())))


def wcsv(name, R):
    keys = list(dict.fromkeys(k for r in R for k in r))
    with open(f"{OUT}/{name}", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); [w.writerow(r) for r in R]


wcsv("cells.csv", cells); wcsv("pairs.csv", pairs); wcsv("contrasts.csv", contr); wcsv("struct_flips.csv", sflip)
# per-position detail of the L-Jft / L-U per-structure mean difference
det = []
for g in GORDER:
    idx = GROUPS[g]
    for A_, B_ in PAIRS:
        for k in ("gn", "eb", "ebs", "ebg"):
            for c in COVS:
                for p in sorted(set(pos_r[cov_r == c])):
                    for a in ALPHAS:
                        msk = cellmask(c, a, p); ds = []
                        for ta, tb in zip(MODELS[A_], MODELS[B_]):
                            va, vb = raw[ta][k][idx][:, msk].mean(1), raw[tb][k][idx][:, msk].mean(1); ds.append(va - vb)
                        if not np.isfinite(ds).all(): continue
                        det.append(dict(group=g, pair=f"{A_}-{B_}", metric=k, cov=c, pos=p, alpha=a,
                                        **{f"mean_diff_s{s}": float(d.mean()) for s, d in enumerate(ds)}, mean_diff_mean=float(np.mean(ds))))
wcsv("pairs_by_position.csv", det)
json.dump(dict(models=MODELS, pairs=PAIRS, n_structures=NS, groups={g: len(v) for g, v in GROUPS.items()}, n_boot=NB, boot_seed=20261114,
               cells=CELLS), open(f"{OUT}/summary.json", "w"), indent=1, default=str)
pickle.dump(dict(V=V, ts_of=ts_of, MODELS=MODELS), open(f"{OUT}/cellvalues.pkl", "wb"))
print("tables written", len(cells), len(pairs), len(contr), len(sflip))
