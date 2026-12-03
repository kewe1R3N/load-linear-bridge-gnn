"""EAAI v2 statistics (ENDPOINTS_v2 §6): paired cluster bootstrap over base geometries on v2 prediction files. Thin wrapper
around code/eaai_stats_L.py (NOT edited): the bootstrap (family-stratified multinomial counts over base geometries, one count
matrix for every model / seed / group / comparison), the exact weighted P90 (eaai_stats_L.wquantile), the per-file, per-model
(mean over seeds) and per-comparison (per seed and mean over paired seeds) statistics and their 95 % percentile intervals are
v1's code and definitions. v2 changes only the per-structure metric:
  * prediction files are read with eaai2_metrics_L.Pred2(members) (default main: non-main utilisations zeroed = governing set
    restricted to main members; utilisation as stored by eaai2_predict_L, i.e. true moduli for ds2 runs);
  * metrics: env_<envelope> for every eaai2_metrics_L.ENVS envelope (sw_both = primary, dl_sw_both, sw_patch, sw_axle2),
    worst_<kind> = per structure the worst gn over the cases of that kind (rand_axles, rand_patch, rand_deadlive, rand_full,
    ch_oneside, ch_offset, hl93_service, hl93_strength, ...), single; several metrics per call (--metrics).
Sealed prediction files (paths with a sealed marker) need --sealed AND an approved FREEZE_v2.json (eaai2_freeze_L gate).

  python code/eaai2_stats_L.py --pred L:0=a.npz ... N:0=b.npz ... --compare L-N L-U --out stats.json
         [--metrics env_sw_both env_dl_sw_both worst_hl93_strength ...] [--members main] [--groups het_all homog_all ...]
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eaai_metrics_L as EM  # noqa: E402
import eaai_stats_L as ES  # noqa: E402   (wquantile, ci; v1 definitions)
import eaai2_metrics_L as M2  # noqa: E402
import eaai2_common_L as EC  # noqa: E402

DEFAULT_METRICS = ("env_sw_both", "env_dl_sw_both", "worst_rand_axles", "worst_rand_patch", "worst_rand_deadlive", "worst_rand_full",
                   "worst_ch_oneside", "worst_ch_offset", "worst_hl93_service", "worst_hl93_strength")


def metric_table(P, metrics, state):
    """dict metric -> (n_blocks,) per-structure values (nan where undefined or other state)."""
    pb = EM.per_block(P, M2.ENVS); st = P.b["state"].astype(str); out = {}
    for m in metrics:
        if m.startswith("env_"):
            v = [(x["gn"] if x is not None else np.nan) for x in pb["env"][m[4:]]]
        elif m.startswith("worst_"):
            d = pb["case"].get(m[6:], {}); v = [max(d[i]["gn"]) if i in d else np.nan for i in range(P.nb)]
        elif m == "single":
            v = [(x if x is not None else np.nan) for x in pb["single"]]
        else:
            raise ValueError(m)
        v = np.array(v, dtype=float); v[st != state] = np.nan; out[m] = v
    return out


def run_stats(specs, compares, metrics, groups, members="main", state="edit", nboot=2000, boot_seed=20261114, sealed=False):
    Ps = {f"{m}:{s}": M2.Pred2(EC.guard_v2(p, sealed), members) for m, s, p in specs}
    ref = next(iter(Ps.values())); keys = [ref.key(i) for i in range(ref.nb)]
    for k, P in Ps.items():
        assert [P.key(i) for i in range(P.nb)] == keys, f"{k}: structures / states differ from the first file (pairing impossible)"
        assert (P.b["base_id"] == ref.b["base_id"]).all()
    bid = ref.b["base_id"].astype(str); fam = ref.b["fam"].astype(str); ug, ginv = np.unique(bid, return_inverse=True); gfam = {}
    for g, f in zip(ginv, fam): assert gfam.setdefault(g, f) == f, "a base geometry appears in two families"
    gfam = np.array([gfam[g] for g in range(len(ug))])
    rng = np.random.default_rng(boot_seed); W = np.zeros((nboot, len(ug)))
    for f in sorted(set(gfam)):                                      # identical to eaai_stats_L.main
        ids = np.flatnonzero(gfam == f); W[:, ids] = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=nboot)
    G = EM.groups_of(ref); T = {k: metric_table(P, metrics, state) for k, P in Ps.items()}
    out = dict(definitions=__doc__, members=members, state=state, nboot=nboot, boot_seed=boot_seed, n_geometries=int(len(ug)),
               n_geometries_per_family={f: int((gfam == f).sum()) for f in sorted(set(gfam))}, files={k: P.path for k, P in Ps.items()},
               note="intervals: test-geometry sampling only; training-seed uncertainty is not included (all seeds listed)", metrics={})
    for met in metrics:
        if not any(np.isfinite(T[k][met]).any() for k in T): continue
        mo = {}
        for g in groups:
            if g not in G: continue
            sel = np.flatnonzero(G[g] & (ref.b["state"].astype(str) == state)); reps, point = {}, {}
            for k in T:
                x = T[k][met][sel]; ok = np.isfinite(x)
                if not ok.any(): continue
                x, gi = x[ok], ginv[sel][ok]; o = np.argsort(x, kind="stable")
                point[k] = float(np.quantile(x, .9)); reps[k] = ES.wquantile(x[o], W[:, gi[o]])
            if not point: continue
            go = dict(n_structures=int(len(sel)), per_file={k: dict(P90=point[k], ci95=ES.ci(reps[k])) for k in point}, per_model={}, compare={})
            for m in dict.fromkeys(k.split(":")[0] for k in point):
                ks = [k for k in point if k.split(":")[0] == m]
                go["per_model"][m] = dict(seeds={k.split(":")[1]: point[k] for k in ks}, mean=float(np.mean([point[k] for k in ks])),
                                          mean_ci95=ES.ci(np.mean([reps[k] for k in ks], 0)))
            for c in compares:
                a, b = c.split("-"); sa = {k.split(":")[1]: k for k in point if k.split(":")[0] == a}; sb = {k.split(":")[1]: k for k in point if k.split(":")[0] == b}
                seeds = sorted(set(sa) & set(sb)); d = dict(paired_seeds=seeds, per_seed={})
                for s in seeds:
                    ra, rb = reps[sa[s]], reps[sb[s]]; pa, pb_ = point[sa[s]], point[sb[s]]
                    d["per_seed"][s] = dict(P90_A=pa, P90_B=pb_, diff=pa - pb_, diff_ci95=ES.ci(ra - rb), rel_reduction=(pb_ - pa) / pb_,
                                            rel_reduction_ci95=ES.ci((rb - ra) / rb), share_reps_A_lt_B=float(np.mean(ra < rb)))
                if seeds:
                    ra = np.mean([reps[sa[s]] for s in seeds], 0); rb = np.mean([reps[sb[s]] for s in seeds], 0)
                    pa = float(np.mean([point[sa[s]] for s in seeds])); pb_ = float(np.mean([point[sb[s]] for s in seeds]))
                    d["mean_over_seeds"] = dict(P90_A=pa, P90_B=pb_, diff=pa - pb_, diff_ci95=ES.ci(ra - rb), rel_reduction=(pb_ - pa) / pb_,
                                                rel_reduction_ci95=ES.ci((rb - ra) / rb), share_reps_A_lt_B=float(np.mean(ra < rb)))
                go["compare"][c] = d
            mo[g] = go
        out["metrics"][met] = mo
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", nargs="+", required=True); ap.add_argument("--compare", nargs="*", default=[]); ap.add_argument("--out", required=True)
    ap.add_argument("--metrics", nargs="*", default=list(DEFAULT_METRICS)); ap.add_argument("--members", default="main", choices=["main", "all"])
    ap.add_argument("--groups", nargs="*", default=["het_all", "homog_all", "het_arch", "het_girder", "het_vierendeel", "homog_arch", "homog_girder", "homog_vierendeel"])
    ap.add_argument("--state", default="edit"); ap.add_argument("--nboot", type=int, default=2000); ap.add_argument("--boot_seed", type=int, default=20261114)
    ap.add_argument("--sealed", action="store_true"); A = ap.parse_args()
    import eaai2_freeze_L as FR
    FR.gate(A.sealed)
    out = run_stats([EM.parse_spec(s) for s in A.pred], A.compare, A.metrics, A.groups, A.members, A.state, A.nboot, A.boot_seed, A.sealed)
    os.makedirs(os.path.dirname(os.path.abspath(A.out)), exist_ok=True); json.dump(out, open(A.out, "w"), indent=1)
    for met, mo in out["metrics"].items():
        for g in ("homog_all", "het_all"):
            if g not in mo: continue
            for c, d in mo[g]["compare"].items():
                if "mean_over_seeds" in d:
                    v = d["mean_over_seeds"]; print(f"{met:22s} {g:9s} {c}: mean diff {v['diff']:+.4f} [{v['diff_ci95'][0]:+.4f}, {v['diff_ci95'][1]:+.4f}]")
    print("saved", A.out)


if __name__ == "__main__":
    main()
