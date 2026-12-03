"""EAAI v2 paired development-set comparison (new file; paired_dev_L.py is NOT edited). EXPLORATORY, development data only:
reads eaai2_predict_L prediction files (never sealed data; every path passes eaai2_common_L.guard_v2), state 'edit'.

Per structure (gn = eaai_metrics_L.gn on main members: eaai2_metrics_L.Pred2 with --members main zeroes non-main utilisations):
  env      : live moving-load envelope sw_both (40 sweep positions)           [primary endpoint quantity]
  dl_env   : dead + live sweep envelope dl_sw_both
  axles / patch / deadlive : worst gn over the 3 random cases of that kind; full : the single rand_full case
  oneside / offset         : worst over the 10 ch_oneside / ch_offset cases
  hl93_service / hl93_strength : worst over the structure's HL-93 evaluation cases
(kinds missing in a data set are skipped). Same analyses as paired_dev_L: absolute P90 per model x seed x load x group (+ mean,
range), relative change ref vs X per seed, paired per-seed P90 difference with a structure bootstrap (2000 replicates, seed
20261114, one draw matrix per (comparison, group) shared across seeds), pooled mean over seeds, share of structures where ref is
better, leave-one-seed-out, family breakdown.

  python code/eaai2_paired_dev_L.py --pred L:0=a.npz L:1=b.npz N:0=c.npz ... --ref L --vs N,Jft,U --out eaai_v2/results/paired_dev
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eaai_metrics_L as M  # noqa: E402
import eaai2_metrics_L as M2  # noqa: E402
import eaai2_common_L as EC  # noqa: E402

LOADS = {"env": ("env", ("sw_patch", "sw_axle2")), "dl_env": ("env", ("dl_sw_patch", "dl_sw_axle2")), "axles": ("case", "rand_axles"),
         "patch": ("case", "rand_patch"), "deadlive": ("case", "rand_deadlive"), "full": ("case", "rand_full"), "oneside": ("case", "ch_oneside"),
         "offset": ("case", "ch_offset"), "hl93_service": ("case", "hl93_service"), "hl93_strength": ("case", "hl93_strength")}
GROUPS = ["homog_all", "het_all", "homog_girder", "homog_vierendeel", "homog_arch", "het_girder", "het_vierendeel", "het_arch"]
NB = 2000; BSEED = 20261114


def q90(x): return float(np.quantile(x, 0.9))


def extract(path, members):
    P = M2.Pred2(EC.guard_v2(path), members); sel = np.flatnonzero(P.b["state"].astype(str) == "edit"); r = {k: [] for k in LOADS}
    for i in sel:
        B = P.block(i); k = B["kinds"]; uP, uF = B["uP"], B["uF"]
        for L, (typ, kd) in LOADS.items():
            if typ == "env":
                ii = np.flatnonzero(np.isin(k, kd)); r[L].append(M.gn(uP[ii].max(0), uF[ii].max(0)) if len(ii) and all(x in k for x in kd) else np.nan)
            else:
                g = [M.gn(uP[j], uF[j]) for j in np.flatnonzero(k == kd)]; r[L].append(max(g) if g else np.nan)
    d = dict(src=P.b["src"][sel].astype(str), gidx=P.b["gidx"][sel], set=P.b["set"][sel].astype(str), fam=P.b["fam"][sel].astype(str),
             base_id=P.b["base_id"][sel].astype(str), ckpt=P.meta["ckpt"], ckpt_sha256=P.meta["ckpt_sha256"])
    for L in LOADS: d[L] = np.array(r[L], dtype=float)
    return d


def gmask(D, g):
    s, f = g.split("_"); m = D["set"] == s
    return m if f == "all" else m & (D["fam"] == f)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", nargs="+", required=True); ap.add_argument("--ref", default="L"); ap.add_argument("--vs", default="N,Jft,U")
    ap.add_argument("--members", default="main", choices=["main", "all"]); ap.add_argument("--out", default=os.path.join(EC.EAAI2, "results", "paired_dev"))
    A = ap.parse_args(); os.makedirs(A.out, exist_ok=True)
    D = {}
    for s in A.pred:
        m, sd, p = M.parse_spec(s); D[(m, sd)] = extract(p, A.members)
    keys = list(D); ref0 = D[keys[0]]
    for k, d in D.items():
        assert (d["src"] == ref0["src"]).all() and (d["gidx"] == ref0["gidx"]).all(), ("prediction files do not cover the same structures", k)
    models = list(dict.fromkeys(m for m, _ in keys)); seeds = {m: [s for mm, s in keys if mm == m] for m in models}
    loads = [L for L in LOADS if np.isfinite(ref0[L]).any()]; groups = [g for g in GROUPS if gmask(ref0, g).any()]
    absrows, A_ = [], {}
    for m in models:
        for L in loads:
            for g in groups:
                v = [q90(D[(m, s)][L][gmask(ref0, g)]) for s in seeds[m]]; A_[(m, L, g)] = v
                absrows.append(dict(model=m, load=L, group=g, per_seed=dict(zip(seeds[m], v)), mean=float(np.mean(v)), min=min(v), max=max(v)))
    rng = np.random.default_rng(BSEED); paired = []
    for X in [x for x in A.vs.split(",") if x in models and x != A.ref]:
        common = [s for s in seeds[A.ref] if s in seeds[X]]
        for L in loads:
            for g in ("homog_all", "het_all"):
                mk = np.flatnonzero(gmask(ref0, g)); n = len(mk); IDX = rng.integers(0, n, size=(NB, n)); per = []; boots = []
                for s in common:
                    a, b = D[(A.ref, s)][L][mk], D[(X, s)][L][mk]; d = a - b
                    bd = np.quantile(a[IDX], .9, axis=1) - np.quantile(b[IDX], .9, axis=1); boots.append(bd)
                    per.append(dict(seed=s, n=n, P90_ref=q90(a), P90_X=q90(b), P90_diff=q90(a) - q90(b), CI=[float(np.quantile(bd, .025)), float(np.quantile(bd, .975))],
                                    rel=(q90(a) - q90(b)) / q90(b), frac_ref_better=float(np.mean(d < 0)), median_d=float(np.median(d))))
                pb = np.mean(boots, 0) if boots else np.array([np.nan])
                pooled = dict(P90_diff_mean=float(np.mean([p["P90_diff"] for p in per])) if per else None, CI=[float(np.quantile(pb, .025)), float(np.quantile(pb, .975))],
                              n_seeds_ref_better=int(sum(p["P90_diff"] < 0 for p in per)),
                              leave_one_seed_out={f"drop_{s}": float(np.mean([p["P90_diff"] for p in per if p["seed"] != s])) for s in common} if len(common) > 1 else None)
                paired.append(dict(ref=A.ref, vs=X, load=L, group=g, per_seed=per, pooled=pooled))
    fam = []
    for X in [x for x in A.vs.split(",") if x in models and x != A.ref]:
        for L in loads:
            for g in groups[2:]:
                mk = gmask(ref0, g)
                for s in [s for s in seeds[A.ref] if s in seeds[X]]:
                    a, b = D[(A.ref, s)][L][mk], D[(X, s)][L][mk]
                    fam.append(dict(vs=X, load=L, group=g, seed=s, P90_ref=q90(a), P90_X=q90(b), frac_ref_better=float(np.mean(a < b))))
    res = dict(note="DEVELOPMENT SET, EXPLORATORY. d = gn_ref - gn_X per structure (negative = ref better); members " + A.members,
               files={f"{m}:{s}": dict(ckpt=str(D[(m, s)]["ckpt"]), sha=str(D[(m, s)]["ckpt_sha256"])) for m, s in keys},
               absolute=absrows, paired=paired, family=fam)
    json.dump(res, open(os.path.join(A.out, "paired_dev.json"), "w"), indent=1)
    with open(os.path.join(A.out, "abs_p90.csv"), "w") as f:
        f.write("model,load,group,mean,min,max\n")
        for r in absrows: f.write(f"{r['model']},{r['load']},{r['group']},{r['mean']:.6f},{r['min']:.6f},{r['max']:.6f}\n")
    print("loads", loads, "| models", models, "| saved", A.out)


if __name__ == "__main__":
    main()
