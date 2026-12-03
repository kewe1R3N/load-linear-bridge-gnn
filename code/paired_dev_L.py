"""Paired development-set comparison N / U / Jft / L (sampler R0, seeds 0-2), EXPLORATORY, development data only.

Reads prediction files of code/eaai_predict_L.py in eaai_v1/predictions/dev/ (never sealed data), state 'edit'.
Per structure (gn = eaai_metrics_L.gn, normalised governing error):
  env      : moving-load envelope sw_both (40 sweep positions), gn of the per-member max utilisation (eaai_metrics_L def.)
  axles / patch / deadlive : worst gn over the 3 random cases of that kind in the structure
  full     : gn of the single rand_full case
  (also the case-level P90 over structure x case, as in validation.json 'case_rand_*_P90', for the reproduction check)
Outputs in eaai_v1/results/paired_dev/.

  python code/paired_dev_L.py            (extract + analyse; per-structure cache perstruct_*.npz is reused)
"""
import json, os, sys, hashlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eaai_metrics_L as M  # noqa: E402

Y2R = os.path.dirname(HERE); EA = f"{Y2R}/eaai_v1"; PD = f"{EA}/predictions/dev"; OUT = f"{EA}/results/paired_dev"
CK = f"{EA}/checkpoints"
RUNS = {"N": "hist_N_R0_e75_s{}", "U": "hist_U_unit_e75_s{}", "Jft": "Jft_R0_e36_lr0.0001_s{}", "L": "hist_L_R0_e75_s{}"}
PRED = {"N": "test_N_s{}", "U": "test_U_s{}", "Jft": "test_Jft_s{}", "L": "test_L_s{}"}
MODELS = ["N", "U", "Jft", "L"]; SEEDS = [0, 1, 2]
LOADS = ["env", "axles", "patch", "deadlive", "full"]
KIND = {"axles": "rand_axles", "patch": "rand_patch", "deadlive": "rand_deadlive", "full": "rand_full"}
GROUPS = ["homog_all", "het_all", "homog_girder", "homog_vierendeel", "homog_arch", "het_girder", "het_vierendeel", "het_arch"]
NB = 2000; BSEED = 20261114


def q90(x): return float(np.quantile(x, 0.9))


def extract(model, seed):
    cache = f"{OUT}/perstruct_{model}_s{seed}.npz"
    path = f"{PD}/{PRED[model].format(seed)}.npz"
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=False)
        if str(z["pred_path"]) == path and os.path.getmtime(cache) > os.path.getmtime(path):
            return {k: z[k] for k in z.files}
    P = M.Pred(path); sel = np.flatnonzero(P.b["state"].astype(str) == "edit")
    r = {k: [] for k in LOADS}; cases = {k: [] for k in KIND}
    for i in sel:
        B = P.block(i); k = B["kinds"]; uP, uF = B["uP"], B["uF"]
        ii = np.flatnonzero(np.isin(k, ("sw_patch", "sw_axle2"))); assert len(ii) == 40
        r["env"].append(M.gn(uP[ii].max(0), uF[ii].max(0)))
        for L, kd in KIND.items():
            g = [M.gn(uP[j], uF[j]) for j in np.flatnonzero(k == kd)]; assert len(g) == (1 if kd == "rand_full" else 3)
            r[L].append(max(g)); cases[L].append(g + [np.nan] * (3 - len(g)))
    d = dict(pred_path=np.array(path), ckpt=np.array(P.meta["ckpt"]), ckpt_sha256=np.array(P.meta["ckpt_sha256"]),
             src=P.b["src"][sel].astype(str), gidx=P.b["gidx"][sel], set=P.b["set"][sel].astype(str), fam=P.b["fam"][sel].astype(str),
             base_id=P.b["base_id"][sel].astype(str))
    for L in LOADS: d[L] = np.array(r[L])
    for L in KIND: d["cases_" + L] = np.array(cases[L])
    np.savez(cache, **d); return d


def gmask(D, g):
    s, f = g.split("_"); m = D["set"] == s
    return m if f == "all" else m & (D["fam"] == f)


def main():
    os.makedirs(OUT, exist_ok=True)
    D = {(m, s): extract(m, s) for m in MODELS for s in SEEDS}
    ref = D[("L", 0)]
    for k, d in D.items():
        assert (d["src"] == ref["src"]).all() and (d["gidx"] == ref["gidx"]).all() and (d["base_id"] == ref["base_id"]).all(), k
    # ---------------- provenance + reproduction of validation.json
    prov, repro = [], []
    for m in MODELS:
        for s in SEEDS:
            V = json.load(open(f"{CK}/{RUNS[m].format(s)}/validation.json")); sel = V["selected"]
            c = [c for c in V["curve"] if c["sha256"] == sel["sha256"]][0]; d = D[(m, s)]
            prov.append(dict(model=m, seed=s, pred=str(d["pred_path"]), pred_ckpt=str(d["ckpt"]), pred_sha=str(d["ckpt_sha256"]),
                             selected_ckpt=sel["ckpt"], selected_sha=sel["sha256"], selected_pct=sel["pct"], sha_match=str(d["ckpt_sha256"]) == sel["sha256"]))
            for g in ("homog_all", "het_all") + tuple(GROUPS[2:]):
                mk = gmask(d, g); vs = c["summary"][g]
                row = dict(model=m, seed=s, group=g, env_new=q90(d["env"][mk]), env_val=vs["env_sw_both"])
                for L, kd in KIND.items():
                    x = d["cases_" + L][mk].ravel(); row[f"{L}_caseP90_new"] = q90(x[np.isfinite(x)]); row[f"{L}_caseP90_val"] = vs[f"case_{kd}_P90"]
                row["max_abs_diff"] = max(abs(row["env_new"] - row["env_val"]), *[abs(row[f"{L}_caseP90_new"] - row[f"{L}_caseP90_val"]) for L in KIND])
                repro.append(row)
    json.dump(dict(provenance=prov, reproduction=repro), open(f"{OUT}/repro_check.json", "w"), indent=1)
    # ---------------- table 1: absolute P90 per model x seed x load x group (+ mean, range); relative change L vs X
    rows = []; A = {}
    for m in MODELS:
        for L in LOADS:
            for g in GROUPS:
                v = [q90(D[(m, s)][L][gmask(ref, g)]) for s in SEEDS]; A[(m, L, g)] = v
                rows.append(dict(model=m, load=L, group=g, s0=v[0], s1=v[1], s2=v[2], mean=float(np.mean(v)), min=min(v), max=max(v)))
    with open(f"{OUT}/abs_p90.csv", "w") as f:
        f.write("model,load,group,s0,s1,s2,mean,min,max\n")
        for r in rows: f.write(",".join(str(r[k]) if isinstance(r[k], str) else f"{r[k]:.6f}" for k in ("model", "load", "group", "s0", "s1", "s2", "mean", "min", "max")) + "\n")
    rel = []
    for X in ("N", "U", "Jft"):
        for L in LOADS:
            for g in GROUPS:
                a, b = A[("L", L, g)], A[(X, L, g)]; ps = [(a[i] - b[i]) / b[i] for i in range(3)]
                rel.append(dict(vs=X, load=L, group=g, rel_s0=ps[0], rel_s1=ps[1], rel_s2=ps[2], rel_of_means=(np.mean(a) - np.mean(b)) / np.mean(b),
                                n_seeds_L_better=int(sum(p < 0 for p in ps))))
    with open(f"{OUT}/rel_L_vs_X.csv", "w") as f:
        f.write("vs,load,group,rel_s0,rel_s1,rel_s2,rel_of_means,n_seeds_L_better\n")
        for r in rel: f.write(f"{r['vs']},{r['load']},{r['group']},{r['rel_s0']:.4f},{r['rel_s1']:.4f},{r['rel_s2']:.4f},{r['rel_of_means']:.4f},{r['n_seeds_L_better']}\n")
    # ---------------- paired analyses
    rng = np.random.default_rng(BSEED)
    comps = [("Jft", "env"), ("Jft", "full"), ("Jft", "deadlive"), ("U", "axles")]
    PG = ["homog_all", "het_all"]; paired = []; fam_rows = []
    for X, L in comps:
        for g in PG:
            mk = np.flatnonzero(gmask(ref, g)); n = len(mk)
            IDX = rng.integers(0, n, size=(NB, n))       # one draw matrix per (comparison, group), shared across seeds
            a = np.stack([D[("L", s)][L][mk] for s in SEEDS]); b = np.stack([D[(X, s)][L][mk] for s in SEEDS]); d = a - b
            bootdiff = np.stack([np.quantile(a[s][IDX], .9, axis=1) - np.quantile(b[s][IDX], .9, axis=1) for s in SEEDS])   # (3, NB)
            per = []
            for s in SEEDS:
                p90d = q90(a[s]) - q90(b[s])
                top = np.argsort(-np.abs(d[s]))[: int(round(0.1 * n))]
                dz = d[s].copy(); dz[top] = 0; a_cf = b[s] + dz
                gap_cf = q90(a_cf) - q90(b[s])
                tl, tb = set(np.argsort(-a[s])[: n // 10]), set(np.argsort(-b[s])[: n // 10])
                # gap in the tail: mean of each model's own worst 10 %
                tail_gap = float(np.mean(np.sort(a[s])[-n // 10:]) - np.mean(np.sort(b[s])[-n // 10:]))
                per.append(dict(seed=s, n=n, P90_L=q90(a[s]), P90_X=q90(b[s]), P90_diff=p90d, P90_diff_CI=[float(np.quantile(bootdiff[s], .025)), float(np.quantile(bootdiff[s], .975))],
                                rel=p90d / q90(b[s]), frac_L_better=float(np.mean(d[s] < 0)), frac_tie=float(np.mean(d[s] == 0)),
                                median_d=float(np.median(d[s])), mean_d=float(np.mean(d[s])),
                                top10_absd_share_of_sum_d=float(d[s][top].sum() / d[s].sum()) if d[s].sum() != 0 else None,
                                P90_diff_if_top10_absd_set_equal=gap_cf,
                                frac_P90_gap_removed_by_top10=float(1 - gap_cf / p90d) if p90d != 0 else None,
                                mean_worst10_L_minus_X=tail_gap, worst10_overlap=len(tl & tb) / max(1, n // 10),
                                worst10_fam_L={f: int(sum(ref["fam"][mk][j] == f for j in tl)) for f in ("girder", "vierendeel", "arch")},
                                worst10_fam_X={f: int(sum(ref["fam"][mk][j] == f for j in tb)) for f in ("girder", "vierendeel", "arch")},
                                top10_absd_fam={f: int(sum(ref["fam"][mk][j] == f for j in top)) for f in ("girder", "vierendeel", "arch")}))
            pooled_boot = bootdiff.mean(0)
            pooled = dict(P90_diff_mean_over_seeds=float(np.mean([p["P90_diff"] for p in per])),
                          CI=[float(np.quantile(pooled_boot, .025)), float(np.quantile(pooled_boot, .975))],
                          frac_L_better_mean=float(np.mean([p["frac_L_better"] for p in per])),
                          median_d_seedmean_per_structure=float(np.median(d.mean(0))), mean_d=float(d.mean()),
                          frac_L_better_on_seedmean_d=float(np.mean(d.mean(0) < 0)),
                          leave_one_seed_out_P90_diff={f"drop_s{s}": float(np.mean([p["P90_diff"] for p in per if p["seed"] != s])) for s in SEEDS},
                          n_seeds_L_better_P90=int(sum(p["P90_diff"] < 0 for p in per)), n_seeds_CI_excludes_0=int(sum(p["P90_diff_CI"][1] < 0 or p["P90_diff_CI"][0] > 0 for p in per)))
            paired.append(dict(L_vs=X, load=L, group=g, per_seed=per, pooled=pooled))
        for g in GROUPS[2:]:
            mk = gmask(ref, g)
            for s in SEEDS:
                a, b = D[("L", s)][L][mk], D[(X, s)][L][mk]; d = a - b
                fam_rows.append(dict(L_vs=X, load=L, group=g, seed=s, n=int(mk.sum()), P90_L=q90(a), P90_X=q90(b), P90_diff=q90(a) - q90(b),
                                     frac_L_better=float(np.mean(d < 0)), median_d=float(np.median(d)), mean_d=float(np.mean(d))))
    json.dump(dict(note="DEVELOPMENT SET, EXPLORATORY. d = gn_L - gn_X per structure (negative = L better). Bootstrap: structures "
                        f"resampled with replacement within group, {NB} replicates, seed {BSEED}, one draw matrix per (comparison, group) "
                        "shared across seeds; pooled = mean over seeds of the per-seed P90 difference on the same draw.",
                   paired=paired, family=fam_rows), open(f"{OUT}/paired_L_vs_X.json", "w"), indent=1)
    with open(f"{OUT}/paired_family.csv", "w") as f:
        f.write("L_vs,load,group,seed,n,P90_L,P90_X,P90_diff,frac_L_better,median_d,mean_d\n")
        for r in fam_rows: f.write(f"{r['L_vs']},{r['load']},{r['group']},{r['seed']},{r['n']},{r['P90_L']:.5f},{r['P90_X']:.5f},{r['P90_diff']:.5f},{r['frac_L_better']:.3f},{r['median_d']:.5f},{r['mean_d']:.5f}\n")
    with open(f"{OUT}/paired_summary.csv", "w") as f:
        f.write("L_vs,load,group,seed,P90_L,P90_X,P90_diff,CI_lo,CI_hi,rel,frac_L_better,median_d,mean_d,top10_share_sum_d,frac_gap_removed_top10,worst10_overlap,mean_worst10_diff\n")
        for p in paired:
            for r in p["per_seed"]:
                f.write(f"{p['L_vs']},{p['load']},{p['group']},{r['seed']},{r['P90_L']:.5f},{r['P90_X']:.5f},{r['P90_diff']:.5f},{r['P90_diff_CI'][0]:.5f},{r['P90_diff_CI'][1]:.5f},"
                        f"{r['rel']:.4f},{r['frac_L_better']:.3f},{r['median_d']:.5f},{r['mean_d']:.5f},{r['top10_absd_share_of_sum_d']},{r['frac_P90_gap_removed_by_top10']},{r['worst10_overlap']:.2f},{r['mean_worst10_L_minus_X']:.5f}\n")
            q = p["pooled"]
            f.write(f"{p['L_vs']},{p['load']},{p['group']},pooled,,,{q['P90_diff_mean_over_seeds']:.5f},{q['CI'][0]:.5f},{q['CI'][1]:.5f},,{q['frac_L_better_mean']:.3f},,{q['mean_d']:.5f},,,,\n")
    print("done", OUT)


if __name__ == "__main__":
    main()
