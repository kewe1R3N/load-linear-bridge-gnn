"""diag8-style decision analysis on the multi-load models: analysis stage.
Input : pilot_L/loadlin/diag8_rows/{MODEL}.pkl (code/diag8_newmodels_compute_L.py).
Output: pilot_L/loadlin/diag8_newmodels.json; compact tables on stdout.
Procedure = diag8 (scratchpad diag8_analyse.py) items 'global' / 'per_family' conformal margins and triage, + diag3 D4 items:
  M = max_e u_FE, Mh = max_e u_pred (governing = max over members), edited state.
  (a) share_under = P(Mh < M)
  (b) missed violation at 1.02: structure scaled (load factor 1.02 / M) so that true max u = 1.02; missed iff predicted max <= 1,
      i.e. Mh * 1.02 / M <= 1 (exact for these models, all positively homogeneous of degree 1; checked by re-prediction).
      Also false alarm at 0.98 (predicted max > 1 when true max = 0.98).
  (c) split-conformal one-sided margin: score s = (M - Mh) / Mh on the calibration set, q = ceil((n+1)(1-alpha))-th smallest;
      miss iff s_test > q.  'global' = one q for all; 'per_family' = q per family (homog + het pooled per family, as diag8).
  (d) triage at alpha 0.05: load level Lv = target true max u. accept iff Lv * Mh/M * (1 + m) <= 1; plain reject iff Lv * Mh/M > 1;
      otherwise to FE. Band: L_accept = 1 / ((1+m) Mh/M), L_reject = M / Mh (median / P10 / P90 over test structures).
  3. signed bias (Mh - M) / M: median, P10, P90.
  Envelope variant: u -> U_env = per-member max over the 40 sweep positions (sw_patch + sw_axle2), FE and prediction separately;
  calibration scores from the calibration-set envelopes.
Groups: all, homog, het, families pooled over sets, and set x family.
Reproduction check: the same functions applied to diag8's own rows (model A, scratchpad diag8_rows.pkl) if present."""
import os, json, pickle, glob, numpy as np
from scipy import stats
Y2R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCR = "/tmp/claude-1000/-home-kewei-code/b09292c2-0136-40e5-ac4d-674eae75f99c/scratchpad"
FAMS = ("vierendeel", "arch", "girder"); SETS = ("homog", "het"); ALPHAS = (0.10, 0.05, 0.02)
LS = (0.80, 0.90, 0.95, 0.98, 1.00, 1.02, 1.05, 1.10, 1.20)
MODELS = {"LOADLIN": ["LOADLIN_seed0", "LOADLIN_seed1", "LOADLIN_seed2"],
          "LOADNL_twin": ["LOADNL_seed0", "LOADNL_seed1", "LOADNL_seed2"],
          "F0_multiload": ["F0_lr1e-3_seed0", "F0_lr1e-3_seed2", "F0_lr3e-4_seed1"]}


def cp(k, n, conf=0.95):
    lo = 0.0 if k == 0 else stats.beta.ppf((1 - conf) / 2, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(1 - (1 - conf) / 2, k + 1, n - k)
    return [float(lo), float(hi)]


def cq(scores, alpha):
    s = np.sort(np.asarray(scores)); n = len(s); k = int(np.ceil((n + 1) * (1 - alpha)))
    return float(s[min(k, n) - 1]) if k <= n else float("inf")


def groups(rows):
    st = np.array([r["set"] for r in rows]); fm = np.array([r["fam"] for r in rows])
    out = [("all", np.ones(len(rows), bool))] + [(s, st == s) for s in SETS] + [(f, fm == f) for f in FAMS] + \
          [(f"{s} {f}", (st == s) & (fm == f)) for s in SETS for f in FAMS]
    return out


def analyse(T, C, kF, kP):
    """T, C: test / calibration rows; kF, kP: keys of FE / predicted member utilisation vectors."""
    M = np.array([r[kF].max() for r in T]); Mh = np.array([r[kP].max() for r in T])
    Mc = np.array([r[kF].max() for r in C]); Mhc = np.array([r[kP].max() for r in C])
    s, sc = (M - Mh) / Mh, (Mc - Mhc) / Mhc; bias = (Mh - M) / M; rr = Mh / M
    fam_t = np.array([r["fam"] for r in T]); fam_c = np.array([r["fam"] for r in C])
    G = groups(T); res = dict(n_test=len(T), n_cal=len(C))
    # (a), (b), 3
    ab = {}
    for g, sel in G:
        b = bias[sel]
        ab[g] = dict(n=int(sel.sum()), share_under=float(np.mean(Mh[sel] < M[sel])),
                     missed_at_1p02=float(np.mean(rr[sel] * 1.02 <= 1.0)), false_alarm_at_0p98=float(np.mean(rr[sel] * 0.98 > 1.0)),
                     bias_median=float(np.median(b)), bias_p10=float(np.quantile(b, .1)), bias_p90=float(np.quantile(b, .9)),
                     bias_mean=float(b.mean()))
    res["a_b_bias"] = ab
    res["cal_share_under"] = float(np.mean(Mhc < Mc)); res["cal_bias_median"] = float(np.median((Mhc - Mc) / Mc))
    res["ks_test_vs_cal_s"] = [float(x) for x in stats.ks_2samp(s, sc)]
    # (c) margins
    def margin(method, alpha, side=1.0):
        if method == "global":
            return np.full(len(T), side * cq(side * sc, alpha))
        m = np.zeros(len(T))
        for f in FAMS:
            m[fam_t == f] = side * cq(side * sc[fam_c == f], alpha)
        return m
    c = {}
    for meth in ("global", "per_family"):
        c[meth] = {}
        for al in ALPHAS:
            m = margin(meth, al); miss = s > m
            d = dict(margin_mean=float(m.mean()), realised={})
            if meth == "per_family":
                d["margin_by_family"] = {f: float(m[fam_t == f][0]) for f in FAMS}
            for g, sel in G:
                k, n = int(miss[sel].sum()), int(sel.sum()); d["realised"][g] = dict(miss=k / n, k=k, n=n, ci95=cp(k, n))
            c[meth][str(al)] = d
    res["c_conformal"] = c
    # (d) triage at alpha 0.05
    dd = {}
    for meth in ("global", "per_family"):
        m = margin(meth, 0.05); L_acc = 1.0 / ((1 + m) * rr); L_rej = 1.0 / rr
        o = dict(margin_mean=float(m.mean()), band=dict(L_accept_below_median=float(np.median(L_acc)), L_accept_below_p10=float(np.quantile(L_acc, .1)),
                                                       L_reject_above_median=float(np.median(L_rej)), L_reject_above_p90=float(np.quantile(L_rej, .9)),
                                                       width_median=float(np.median(L_rej - L_acc)), width_p90=float(np.quantile(L_rej - L_acc, .9)),
                                                       share_accept_at_all_L_le_1=float(np.mean(L_acc >= 1.0))), per_L={})
        for Lv in LS:
            acc = Lv <= L_acc + 1e-12; rej = (Lv > L_rej) & ~acc; tofe = ~acc & ~rej
            e = {}
            for g, sel in G:
                e[g] = dict(accept=float(acc[sel].mean()), reject=float(rej[sel].mean()), to_FE=float(tofe[sel].mean()),
                            wrong_accept=float((acc & (Lv > 1))[sel].mean()), wrong_reject=float((rej & (Lv <= 1))[sel].mean()))
            o["per_L"][str(Lv)] = e
        dd[meth] = o
    res["d_triage_alpha0p05"] = dd
    return res


def checks(T, C):
    gt, gc = {r["gh"] for r in T}, {r["gh"] for r in C}
    M = np.array([r["uF"].max() for r in T]); Mh = np.array([r["uP"].max() for r in T])
    out = dict(n_test=len(T), n_cal=len(C), geometry_overlap_cal_test=len(gt & gc), n_distinct_geom_test=len(gt), n_distinct_geom_cal=len(gc),
               homog_single_1p02_max_rel_dev=float(np.max(np.abs(np.array([r["Mh102"] for r in T]) - 1.02 * Mh / M) / (1.02 * Mh / M))),
               homog_single_0p98_max_rel_dev=float(np.max(np.abs(np.array([r["Mh098"] for r in T]) - 0.98 * Mh / M) / (0.98 * Mh / M))),
               missed_1p02_by_reprediction_all=float(np.mean(np.array([r["Mh102"] for r in T]) <= 1.0)),
               missed_1p02_by_ratio_all=float(np.mean(1.02 * Mh / M <= 1.0)))
    E = [r for r in T + C if "env_Mh102" in r]
    out["homog_env_1p02_max_rel_dev"] = float(max(abs(r["env_Mh102"] - 1.02 * r["uPe"].max() / r["uFe"].max()) / (1.02 * r["uPe"].max() / r["uFe"].max()) for r in E))
    out["homog_env_n_checked"] = len(E)
    return out


def leaves(d, p=()):
    if isinstance(d, dict):
        for k, v in d.items(): yield from leaves(v, p + (k,))
    else:
        yield p, d


def aggregate(per_seed):
    """mean / min / max over seeds of every numeric leaf (lists: elementwise skipped)."""
    first = per_seed[0]; out = {}
    for p, v in leaves(first):
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            vals = []
            for d in per_seed:
                x = d
                for k in p: x = x[k]
                vals.append(float(x))
            node = out
            for k in p[:-1]: node = node.setdefault(k, {})
            node[p[-1]] = dict(mean=float(np.mean(vals)), min=float(np.min(vals)), max=float(np.max(vals)), seeds=vals)
    return out


if __name__ == "__main__":
    OUT = dict(definitions=__doc__, data=dict(
        test="pilot_L/multiload/test_{homog,het}_{fam}.pkl = truss_test_audit files [0:100] per family x {homog, het}, edit rng(1); n = 600; "
             "identical files and edited members to diag8's test set",
        calibration="pilot_L/loadlin/cal_multiload/cal_{homog,het}_{fam}.pkl built by code/build_multiload_cal_L.py = truss_test_audit files "
                    "[100:250] per family x {homog, het}, edit rng(2); n = 900; identical files and edited members to diag8's calibration set",
        single="stored original load pattern of each file, FE by real_force_L.fe on the edited graph",
        envelope="per-member max over the 40 sweep positions (20 patch 20 % span + 20 two-axle) of the multi-load pickles, edited state"),
        models={}, per_seed={}, summary={})
    # reproduction of diag8 on its own rows
    if os.path.exists(f"{SCR}/diag8_rows.pkl"):
        R = pickle.load(open(f"{SCR}/diag8_rows.pkl", "rb"))
        T = [dict(r, uP=r["uA"]) for r in R if r["split"] == "test"]; C = [dict(r, uP=r["uA"]) for r in R if r["split"] == "cal"]
        rep = analyse(T, C, "uF", "uP")
        OUT["reproduction_diag8_modelA"] = dict(margins={a: rep["c_conformal"]["global"][a]["margin_mean"] for a in ("0.1", "0.05", "0.02")},
                                                realised_all={a: rep["c_conformal"]["global"][a]["realised"]["all"]["miss"] for a in ("0.1", "0.05", "0.02")},
                                                share_under_all=rep["a_b_bias"]["all"]["share_under"],
                                                triage_global=rep["d_triage_alpha0p05"]["global"]["band"],
                                                accept_0p95=rep["d_triage_alpha0p05"]["global"]["per_L"]["0.95"]["all"]["accept"],
                                                reject_1p05=rep["d_triage_alpha0p05"]["global"]["per_L"]["1.05"]["all"]["reject"],
                                                full=rep)
    for mname, runs in MODELS.items():
        OUT["per_seed"][mname] = {}
        for run in runs:
            D = pickle.load(open(f"{Y2R}/pilot_L/loadlin/diag8_rows/{run}.pkl", "rb")); rows = D["rows"]
            T = [r for r in rows if r["split"] == "test"]; C = [r for r in rows if r["split"] == "cal"]
            OUT["models"].setdefault(mname, {})[run] = D["model"]
            OUT["per_seed"][mname][run] = dict(checks=checks(T, C), single=analyse(T, C, "uF", "uP"), envelope=analyse(T, C, "uFe", "uPe"))
        OUT["summary"][mname] = aggregate([OUT["per_seed"][mname][r] for r in runs])
    json.dump(OUT, open(f"{Y2R}/pilot_L/loadlin/diag8_newmodels.json", "w"), indent=1)

    # ---------------- compact tables ----------------
    if "reproduction_diag8_modelA" in OUT:
        r = OUT["reproduction_diag8_modelA"]; print("REPRO diag8 model A:", json.dumps({k: v for k, v in r.items() if k != "full"}))
    GR = ["homog", "het", "vierendeel", "arch", "girder", "homog arch", "het arch"]
    for mname, runs in MODELS.items():
        print(f"\n######## {mname}")
        for run in runs: print(" checks", run, json.dumps(OUT["per_seed"][mname][run]["checks"]))
        for what in ("single", "envelope"):
            S = OUT["summary"][mname][what]; P = [OUT["per_seed"][mname][r][what] for r in runs]
            f = lambda x: f"{x['mean']:.3f} [{x['min']:.3f},{x['max']:.3f}]"
            print(f" == {what}")
            for g in GR:
                a = S["a_b_bias"][g]
                print(f"  {g:12s} under {f(a['share_under'])} miss1.02 {f(a['missed_at_1p02'])} fa0.98 {f(a['false_alarm_at_0p98'])} "
                      f"bias med {f(a['bias_median'])} P10 {f(a['bias_p10'])} P90 {f(a['bias_p90'])}")
            for meth in ("global", "per_family"):
                for al in ("0.1", "0.05", "0.02"):
                    c = S["c_conformal"][meth][al]
                    print(f"  conf {meth:10s} a={al:4s} margin {f(c['margin_mean'])} | " + " ".join(f"{g} {f(c['realised'][g]['miss'])}" for g in ["all"] + GR))
                t = S["d_triage_alpha0p05"][meth]
                print(f"  triage {meth}: band acc<= {f(t['band']['L_accept_below_median'])} rej> {f(t['band']['L_reject_above_median'])} width med {f(t['band']['width_median'])} p90 {f(t['band']['width_p90'])}"
                      f" | L0.95 acc {f(t['per_L']['0.95']['all']['accept'])} wrongacc {f(t['per_L']['0.95']['all']['wrong_accept'])} | L1.05 rej {f(t['per_L']['1.05']['all']['reject'])} wrongacc {f(t['per_L']['1.05']['all']['wrong_accept'])}")
