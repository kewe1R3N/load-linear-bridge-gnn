"""diag8 extension: group-wise split-conformal calibration, per seed (no inference; reuses pilot_L/loadlin/diag8_rows/*.pkl).
Definitions as code/diag8_newmodels_analyse_L.py: M = max_e u_FE, Mh = max_e u_pred (edited state), score s = (M - Mh)/Mh,
q = ceil((n+1)(1-alpha))-th smallest calibration score (inf if index > n), miss iff s_test > q.
Schemes: G global; S per set (homog / het); F per family (homog+het pooled); FS per family x set (6 groups, n_cal = 150 each).
Triage at a given alpha: target true max utilisation L, rr = Mh/M (models degree-1 homogeneous => prediction at L is L*rr):
  accept iff L*rr*(1+q) <= 1; reject iff L*rr > 1 and not accepted; otherwise undecided (to FE).
  Band per structure: L_acc = 1/((1+q) rr), L_rej = 1/rr.
Risk under ASSUMED true-utilisation distributions (not data): L ~ D independent of structure, structure drawn uniformly from the
600 test structures (empirical rr). Computed exactly via CDF of D: P(accept) = mean_j F(L_acc_j), etc.
Cluster bootstrap: test structures resampled by base geometry (gh; homog/het pairs share gh), 2000 replicates, calibration fixed
(margins not re-estimated) => interval for the test miss rate given the calibrated margin only.
Outputs pilot_L/loadlin/diag8_groupcal.json; tables on stdout."""
import os, json, pickle, numpy as np
from scipy import stats
Y2R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAMS = ("vierendeel", "arch", "girder"); SETS = ("homog", "het"); ALPHAS = (0.10, 0.05, 0.02); SCHEMES = ("G", "S", "F", "FS")
MODELS = {"LOADLIN": ["LOADLIN_seed0", "LOADLIN_seed1", "LOADLIN_seed2"],
          "LOADNL_twin": ["LOADNL_seed0", "LOADNL_seed1", "LOADNL_seed2"],
          "F0_multiload": ["F0_lr1e-3_seed0", "F0_lr1e-3_seed2", "F0_lr3e-4_seed1"]}
ACC_L = (0.90, 0.95, 0.98); REJ_L = (1.02, 1.05)
DISTS = {"U(0.8,1.2)": stats.uniform(0.8, 0.4), "N(1.0,0.03)": stats.norm(1.0, 0.03), "N(0.95,0.05)": stats.norm(0.95, 0.05)}
NB = 2000


def cp(k, n, conf=0.95):
    lo = 0.0 if k == 0 else stats.beta.ppf((1 - conf) / 2, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(1 - (1 - conf) / 2, k + 1, n - k)
    return [float(lo), float(hi)]


def cq(scores, alpha):
    s = np.sort(np.asarray(scores)); n = len(s); k = int(np.ceil((n + 1) * (1 - alpha)))
    return (float(s[k - 1]) if k <= n else float("inf")), k, n


def key(scheme, st, fm):
    return {"G": np.full(len(st), "all", object), "S": st.astype(object), "F": fm.astype(object),
            "FS": np.array([f"{a} {b}" for a, b in zip(st, fm)], object)}[scheme]


def eval_groups(st, fm):
    G = [("all", np.ones(len(st), bool)), ("homog", st == "homog"), ("het", st == "het")]
    return G + [(f"{s} {f}", (st == s) & (fm == f)) for s in SETS for f in FAMS]


def analyse(T, C, kF, kP, rng):
    M = np.array([r[kF].max() for r in T]); Mh = np.array([r[kP].max() for r in T])
    Mc = np.array([r[kF].max() for r in C]); Mhc = np.array([r[kP].max() for r in C])
    s, sc, rr = (M - Mh) / Mh, (Mc - Mhc) / Mhc, Mh / M
    st, fm = np.array([r["set"] for r in T]), np.array([r["fam"] for r in T])
    stc, fmc = np.array([r["set"] for r in C]), np.array([r["fam"] for r in C])
    gh = np.array([r["gh"] for r in T]); ug, gi = np.unique(gh, return_inverse=True)
    W = rng.multinomial(len(ug), np.full(len(ug), 1 / len(ug)), size=NB).astype(float)  # NB x ngeom, shared across schemes
    G = eval_groups(st, fm); res = dict(n_test=len(T), n_cal=len(C), n_geom_test=int(len(ug)))
    # 5. exchangeability: KS cal vs test per group
    res["ks"] = {g: dict(p=float(stats.ks_2samp(s[sel], sc[selc]).pvalue), n_test=int(sel.sum()), n_cal=int(selc.sum()))
                 for (g, sel), (_, selc) in zip(G, eval_groups(stc, fmc))}
    out = {}
    for sch in SCHEMES:
        kt, kc = key(sch, st, fm), key(sch, stc, fmc); out[sch] = {}
        for al in ALPHAS:
            q = {}; m = np.zeros(len(T))
            for g in np.unique(kc):
                v, k, n = cq(sc[kc == g], al); q[g] = dict(q=v, k=k, n_cal=n, at_max=bool(k == n)); m[kt == g] = v
            miss = s > m; d = dict(margins=q, realised={})
            for g, sel in G:
                k, n = int(miss[sel].sum()), int(sel.sum()); d["realised"][g] = dict(miss=k / n, k=k, n=n, ci95_binom=cp(k, n))
            for g, sel in G[:3]:  # cluster bootstrap for pooled rates
                km = np.bincount(gi, weights=(miss & sel).astype(float), minlength=len(ug))
                nm = np.bincount(gi, weights=sel.astype(float), minlength=len(ug))
                b = (W @ km) / np.maximum(W @ nm, 1)
                d["realised"][g]["ci95_cluster_boot"] = [float(np.quantile(b, .025)), float(np.quantile(b, .975))]
            La, Lr = 1.0 / ((1 + m) * rr), 1.0 / rr
            eff = {}
            for Lv in ACC_L + REJ_L:
                acc = Lv <= La + 1e-12; rej = (Lv > Lr) & ~acc
                eff[str(Lv)] = {g: dict(accept=float(acc[sel].mean()), reject=float(rej[sel].mean()), to_FE=float((~acc & ~rej)[sel].mean()))
                                for g, sel in G}
            d["efficiency"] = eff
            w = np.maximum(Lr - La, 0)
            d["band"] = dict(L_accept_median=float(np.median(La)), L_reject_median=float(np.median(Lr)),
                             width_median=float(np.median(w)), width_p90=float(np.quantile(w, .9)))
            rk = {}
            for dn, D in DISTS.items():
                Fa, Fr, F1 = D.cdf(La), D.cdf(Lr), D.cdf(1.0)
                pacc = float(Fa.mean()); acc_ex = float(np.maximum(Fa - F1, 0).mean())  # P(accept & L>1)
                pund = float(np.maximum(Fr - Fa, 0).mean())  # undecided: La < L <= Lr
                rk[dn] = dict(P_exceed=float(1 - F1), P_accept=pacc, P_accept_given_exceed=acc_ex / (1 - F1),
                              P_exceed_given_accept=(acc_ex / pacc if pacc > 0 else None), share_to_FE=pund,
                              P_reject=float(1 - np.maximum(Fr, Fa).mean()))
            d["risk_assumed_dists"] = rk
            out[sch][str(al)] = d
    res["schemes"] = out
    return res


def leaves(d, p=()):
    if isinstance(d, dict):
        for k, v in d.items(): yield from leaves(v, p + (k,))
    else:
        yield p, d


def aggregate(per_seed):
    out = {}
    for p, _ in leaves(per_seed[0]):
        vals = []
        for d in per_seed:
            x = d
            for k in p: x = x[k]
            vals.append(x)
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
            node = out
            for k in p[:-1]: node = node.setdefault(k, {})
            node[p[-1]] = dict(mean=float(np.mean(vals)), min=float(np.min(vals)), max=float(np.max(vals)))
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(20261113)
    OUT = dict(definitions=__doc__, per_seed={}, summary={})
    for mname, runs in MODELS.items():
        OUT["per_seed"][mname] = {}
        for run in runs:
            rows = pickle.load(open(f"{Y2R}/pilot_L/loadlin/diag8_rows/{run}.pkl", "rb"))["rows"]
            T = [r for r in rows if r["split"] == "test"]; C = [r for r in rows if r["split"] == "cal"]
            OUT["per_seed"][mname][run] = dict(single=analyse(T, C, "uF", "uP", rng), envelope=analyse(T, C, "uFe", "uPe", rng))
        OUT["summary"][mname] = aggregate([OUT["per_seed"][mname][r] for r in runs])
    json.dump(OUT, open(f"{Y2R}/pilot_L/loadlin/diag8_groupcal.json", "w"), indent=1, default=float)

    GR = ["all", "homog", "het"] + [f"{s} {f}" for s in SETS for f in FAMS]
    for mname, runs in MODELS.items():
        for what in ("single", "envelope"):
            print(f"\n######## {mname} {what}")
            for run in runs:
                R = OUT["per_seed"][mname][run][what]
                print(f" -- {run}  KS p: " + " ".join(f"{g}={R['ks'][g]['p']:.2f}" for g in GR))
                for sch in SCHEMES:
                    for al in ("0.1", "0.05", "0.02"):
                        d = R["schemes"][sch][al]
                        print(f"  {sch:2s} a={al:4s} q " + ",".join(f"{g}:{v['q']*100:.1f}%{'*' if v['at_max'] else ''}" for g, v in d["margins"].items())
                              + " | miss " + " ".join(f"{g}={d['realised'][g]['miss']:.3f}" for g in GR))
                    d = R["schemes"][sch]["0.05"]; r = d["realised"]
                    print(f"     a=.05 CI all binom {r['all']['ci95_binom']} boot {r['all']['ci95_cluster_boot']} het boot {r['het']['ci95_cluster_boot']}")
                    print("     eff " + " ".join(f"acc{L}={d['efficiency'][str(L)]['all']['accept']:.3f}" for L in ACC_L) + " "
                          + " ".join(f"rej{L}={d['efficiency'][str(L)]['all']['reject']:.3f}" for L in REJ_L)
                          + f" band {d['band']['L_accept_median']:.3f}-{d['band']['L_reject_median']:.3f} w {d['band']['width_median']:.3f}")
                    for dn, v in d["risk_assumed_dists"].items():
                        print(f"     {dn:12s} Pacc {v['P_accept']:.3f} P(acc|ex) {v['P_accept_given_exceed']:.4f} P(ex|acc) {v['P_exceed_given_accept']:.4f} FE {v['share_to_FE']:.3f}")
