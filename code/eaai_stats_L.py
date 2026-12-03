"""EAAI v1 (spec v1.1 sec. 5.4): paired cluster bootstrap over base geometries.

  python code/eaai_stats_L.py --pred L:0=a.npz L:1=b.npz ... N:0=c.npz ... --compare L-N [L-U ...] --out stats.json
         [--state edit] [--metric env_sw_both] [--groups het_all homog_all ...] [--nboot 2000] [--boot_seed 20261114]

Statistic: P90 over structures of a per-structure metric (default: envelope sw_both normalised governing error,
eaai_metrics_L.per_block), computed per prediction file (= model x seed). Nothing is averaged before the P90.
Resampling unit = base geometry (eaai_predict_L blk_base_id; the homog and het versions of a geometry share it): a
geometry is drawn together with all its structures (homog / het), both states and all cases. Draws are stratified by
family: within each family, as many geometries as it has, with replacement. One count matrix (nboot x n_geometries) is
drawn once and used for every model, seed, group and comparison (paired). Replicate P90 = np.quantile (linear) of the
expanded sample, computed exactly from integer weights.
Reported: per model and seed the point P90 and its 95 % percentile interval; per comparison A-B and seed s
(seed s of A paired with seed s of B) the difference P90_A - P90_B, the relative reduction (P90_B - P90_A) / P90_B and their
intervals; the same for the mean over the paired seeds (mean of per-seed P90s inside every replicate).
These intervals reflect sampling of test geometries only, NOT training-seed uncertainty; all seeds are listed.
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eaai_metrics_L as EM

DEFAULT_GROUPS = ("het_all", "homog_all")


def metric_values(P, metric, state):
    pb = EM.per_block(P); st = P.b["state"].astype(str)
    if metric.startswith("env_"):
        v = [(x["gn"] if x is not None else np.nan) for x in pb["env"][metric[4:]]]
    elif metric.startswith("envkey_"):                     # envkey_<env>:<key>, e.g. envkey_sw_both:du_gov_abs
        env, key = metric[7:].split(":")
        v = [(x[key] if x is not None else np.nan) for x in pb["env"][env]]
    elif metric == "single":
        v = [(x if x is not None else np.nan) for x in pb["single"]]
    else:
        raise ValueError(metric)
    v = np.array(v, dtype=float); v[st != state] = np.nan
    return v


def wquantile(sorted_vals, Wsorted, p=0.9):
    """Rows of Wsorted (NB, n) = integer weights of sorted_vals; returns np.quantile(expanded, p, linear) per row."""
    cw = np.cumsum(Wsorted, axis=1); n = cw[:, -1]; h = (n - 1) * p; k = np.floor(h)
    lo = (cw <= k[:, None]).sum(1); hi = (cw <= (k + 1)[:, None]).sum(1)
    hi = np.minimum(hi, len(sorted_vals) - 1)
    return sorted_vals[lo] + (h - k) * (sorted_vals[hi] - sorted_vals[lo])


def ci(x): return [float(np.quantile(x, .025)), float(np.quantile(x, .975))]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pred", nargs="+", required=True); ap.add_argument("--compare", nargs="*", default=[])
    ap.add_argument("--out", required=True); ap.add_argument("--state", default="edit"); ap.add_argument("--metric", default="env_sw_both")
    ap.add_argument("--groups", nargs="*", default=list(DEFAULT_GROUPS)); ap.add_argument("--nboot", type=int, default=2000)
    ap.add_argument("--boot_seed", type=int, default=20261114); A = ap.parse_args()
    import eaai_evalcore_L as C
    rr = C.RunRecord(__file__, A, seeds=dict(bootstrap=A.boot_seed), extra_code=("eaai_stats_L.py", "eaai_metrics_L.py"))

    def run():
        files = [EM.parse_spec(s) for s in A.pred]; rr.set_data([p for _, _, p in files])
        Ps = {f"{m}:{s}": EM.Pred(C.guard(p)) for m, s, p in files}
        ref = next(iter(Ps.values())); keys = [ref.key(i) for i in range(ref.nb)]
        for k, P in Ps.items():
            assert [P.key(i) for i in range(P.nb)] == keys, f"{k}: structures / states differ from the first file (pairing impossible)"
            assert (P.b["base_id"] == ref.b["base_id"]).all()
        bid = ref.b["base_id"].astype(str); fam = ref.b["fam"].astype(str)
        ug, ginv = np.unique(bid, return_inverse=True)
        gfam = {}
        for g, f in zip(ginv, fam):
            assert gfam.setdefault(g, f) == f, "a base geometry appears in two families"
        gfam = np.array([gfam[g] for g in range(len(ug))])
        rng = np.random.default_rng(A.boot_seed); W = np.zeros((A.nboot, len(ug)))
        for f in sorted(set(gfam)):
            ids = np.flatnonzero(gfam == f)
            W[:, ids] = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=A.nboot)
        G = EM.groups_of(ref)
        vals = {k: metric_values(P, A.metric, A.state) for k, P in Ps.items()}
        out = dict(definitions=__doc__, metric=A.metric, state=A.state, nboot=A.nboot, boot_seed=A.boot_seed,
                   n_geometries=int(len(ug)), n_geometries_per_family={f: int((gfam == f).sum()) for f in sorted(set(gfam))},
                   note="intervals: test-geometry sampling only; training-seed uncertainty is not included (all seeds listed)",
                   files={k: P.path for k, P in Ps.items()}, groups={})
        for g in A.groups:
            sel = np.flatnonzero(G[g] & (ref.b["state"].astype(str) == A.state))
            reps, point = {}, {}
            for k, v in vals.items():
                x = v[sel]; ok = np.isfinite(x); x, gi = x[ok], ginv[sel][ok]; o = np.argsort(x, kind="stable")
                point[k] = float(np.quantile(x, .9)); reps[k] = wquantile(x[o], W[:, gi[o]])
                assert abs(wquantile(x[o], np.ones((1, len(x))))[0] - point[k]) < 1e-12
            go = dict(n_structures=int(len(sel)), per_file={k: dict(P90=point[k], ci95=ci(reps[k])) for k in vals}, compare={})
            models = list(dict.fromkeys(k.split(":")[0] for k in vals))
            for m in models:
                ks = [k for k in vals if k.split(":")[0] == m]
                go.setdefault("per_model", {})[m] = dict(seeds={k.split(":")[1]: point[k] for k in ks}, mean=float(np.mean([point[k] for k in ks])),
                                                          mean_ci95=ci(np.mean([reps[k] for k in ks], 0)))
            for c in A.compare:
                a, b = c.split("-"); sa = {k.split(":")[1]: k for k in vals if k.split(":")[0] == a}; sb = {k.split(":")[1]: k for k in vals if k.split(":")[0] == b}
                seeds = sorted(set(sa) & set(sb)); d = dict(paired_seeds=seeds, per_seed={})
                for s in seeds:
                    ra, rb = reps[sa[s]], reps[sb[s]]; pa, pb_ = point[sa[s]], point[sb[s]]
                    d["per_seed"][s] = dict(P90_A=pa, P90_B=pb_, diff=pa - pb_, diff_ci95=ci(ra - rb), rel_reduction=(pb_ - pa) / pb_,
                                            rel_reduction_ci95=ci((rb - ra) / rb), share_reps_A_lt_B=float(np.mean(ra < rb)))
                if seeds:
                    ra = np.mean([reps[sa[s]] for s in seeds], 0); rb = np.mean([reps[sb[s]] for s in seeds], 0)
                    pa = float(np.mean([point[sa[s]] for s in seeds])); pb_ = float(np.mean([point[sb[s]] for s in seeds]))
                    d["mean_over_seeds"] = dict(P90_A=pa, P90_B=pb_, diff=pa - pb_, diff_ci95=ci(ra - rb), rel_reduction=(pb_ - pa) / pb_,
                                                rel_reduction_ci95=ci((rb - ra) / rb), share_reps_A_lt_B=float(np.mean(ra < rb)))
                go["compare"][c] = d
            out["groups"][g] = go
        os.makedirs(os.path.dirname(os.path.abspath(A.out)), exist_ok=True); json.dump(out, open(A.out, "w"), indent=1)
        rr.rec["output"] = os.path.abspath(A.out)
        for g, go in out["groups"].items():
            print(f"== {g} ({A.metric}, state {A.state}, n = {go['n_structures']}, {out['n_geometries']} geometries, {A.nboot} reps)")
            for k, v in go["per_file"].items(): print(f"   {k:8s} P90 {v['P90']:.4f} [{v['ci95'][0]:.4f}, {v['ci95'][1]:.4f}]")
            for c, d in go["compare"].items():
                for s, v in d["per_seed"].items():
                    print(f"   {c} seed {s}: diff {v['diff']:+.4f} [{v['diff_ci95'][0]:+.4f}, {v['diff_ci95'][1]:+.4f}]  rel. reduction {v['rel_reduction']:+.3f} "
                          f"[{v['rel_reduction_ci95'][0]:+.3f}, {v['rel_reduction_ci95'][1]:+.3f}]")
                if "mean_over_seeds" in d:
                    v = d["mean_over_seeds"]
                    print(f"   {c} mean : diff {v['diff']:+.4f} [{v['diff_ci95'][0]:+.4f}, {v['diff_ci95'][1]:+.4f}]  rel. reduction {v['rel_reduction']:+.3f} "
                          f"[{v['rel_reduction_ci95'][0]:+.3f}, {v['rel_reduction_ci95'][1]:+.3f}]")
        print("saved", A.out)
    C.run_guarded(rr, run)


if __name__ == "__main__":
    main()
