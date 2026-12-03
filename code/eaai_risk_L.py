"""EAAI v1 (spec v1.1 sec. 5.5): design-related evaluation (split-conformal margins, triage, risk) from prediction files.

  python code/eaai_risk_L.py --run MODEL:SEED=TEST.npz,CAL.npz [...] --out risk.json [--floor 1] [--boot_seed 20261113]
         [--repro pilot_L/loadlin/diag8_groupcal.json --repro_map L:0=LOADLIN/LOADLIN_seed0 ...]

Definitions = code/diag8_groupcal_L.py (and diag8_newmodels_analyse_L.py); full formulas in eaai_v1/protocol/RISK_PROTOCOL.md.
Per structure, edited state (rows as diag8_newmodels_compute_L.py, taken from the prediction files):
  single    : u of the stored load pattern (case kind 'single'; FE = real_force_L.fe);
  envelope  : per-member max over the cases of ENVELOPE kinds (sw_patch + sw_axle2, 40 positions), FE and prediction separately.
  M = max_e u_FE, Mh = max_e u_pred, score s = (M - Mh) / Mh, rr = Mh / M.
Margin per calibration group: q = ceil((n+1)(1-alpha))-th smallest calibration score (inf if the index exceeds n);
  with --floor 1 (protocol default) q := max(q, 0) ("margin lower bound 0", spec 5.5); --floor 0 = the historical rule.
Schemes: G global; S per set; F per family (sets pooled); FS per set x family (main, spec 5.5); G is the control.
  miss iff s_test > q (realised miss = P(true max > (1+q) predicted max)).
Triage at target true max utilisation L (models used here are positively homogeneous of degree 1; prediction at L = L rr):
  accept iff L rr (1+q) <= 1; reject iff L rr > 1 and not accepted; otherwise undecided (to FE).
  Band per structure: L_acc = 1/((1+q) rr), L_rej = 1/rr ('uncertain range' = (L_acc, L_rej]).
  accept rate at L = 0.95; missed exceedance at L = 1.02 = accept rate at L = 1.02 (true max 1.02 accepted).
Risk 1 (data): P(accepted | truly exceeds) at fixed L > 1 (= accept rate at L = 1.02, 1.05) and the realised miss rate.
Risk 2 (SCENARIO, assumed distributions of true max utilisation L ~ D independent of the structure; not data):
  P(exceed | accepted) = P(accept & L > 1) / P(accept), with P(accept) = mean_j F_D(L_acc_j) etc. (exact via CDF).
Accept-vs-risk curve: scheme FS (and G), alpha grid ALPHA_CURVE: accept rate at L = 0.95, realised miss, scenario risks.
Intervals: exact Clopper-Pearson (binomial) per group; cluster bootstrap over base geometry of the test set (2000
  replicates, calibration margins held fixed) for 'all' and each set.
Each model / seed is calibrated separately with its own calibration predictions. Every run is processed in the order given,
single before envelope, sharing one rng (default seed 20261113, as diag8_groupcal_L.py) so the historical bootstrap
draws are reproduced when the historical order is used.
"""
import argparse, json, os, sys
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eaai_metrics_L as EM

ALPHAS = (0.10, 0.05, 0.02); SCHEMES = ("G", "S", "F", "FS")
ACC_L = (0.90, 0.95, 0.98); REJ_L = (1.02, 1.05)
DISTS = {"U(0.8,1.2)": stats.uniform(0.8, 0.4), "N(1.0,0.03)": stats.norm(1.0, 0.03), "N(0.95,0.05)": stats.norm(0.95, 0.05)}
ALPHA_CURVE = (0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30)
ENVELOPE = ("sw_patch", "sw_axle2")
NB = 2000


def rows_from(P, state="edit"):
    rows = []
    for i in range(P.nb):
        if str(P.b["state"][i]) != state: continue
        B = P.block(i); k = B["kinds"]; ii = np.flatnonzero(np.isin(k, ENVELOPE)); js = np.flatnonzero(k == "single")
        assert all(x in k for x in ENVELOPE), "envelope kinds missing"
        r = dict(set=str(P.b["set"][i]), fam=str(P.b["fam"][i]), gh=str(P.b["base_id"][i]), f=str(P.b["file"][i]),
                 uFe=B["uF"][ii].max(0), uPe=B["uP"][ii].max(0), n_env=len(ii))
        if len(js): r["uF"], r["uP"] = B["uF"][js[0]], B["uP"][js[0]]
        rows.append(r)
    return rows


def cp(k, n, conf=0.95):
    lo = 0.0 if k == 0 else stats.beta.ppf((1 - conf) / 2, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(1 - (1 - conf) / 2, k + 1, n - k)
    return [float(lo), float(hi)]


def cq(scores, alpha, floor):
    s = np.sort(np.asarray(scores)); n = len(s); k = int(np.ceil((n + 1) * (1 - alpha)))
    q = float(s[k - 1]) if k <= n else float("inf")
    return (max(q, 0.0) if floor else q), k, n


def key(scheme, st, fm):
    return {"G": np.full(len(st), "all", object), "S": st.astype(object), "F": fm.astype(object),
            "FS": np.array([f"{a} {b}" for a, b in zip(st, fm)], object)}[scheme]


def eval_groups(st, fm, sets, fams):
    G = [("all", np.ones(len(st), bool))] + [(s, st == s) for s in sets]
    return G + [(f"{s} {f}", (st == s) & (fm == f)) for s in sets for f in fams if ((st == s) & (fm == f)).any()]


def triage(La, Lr, Lv):
    acc = Lv <= La + 1e-12; rej = (Lv > Lr) & ~acc; return acc, rej


def scen(La, Lr):
    rk = {}
    for dn, D in DISTS.items():
        Fa, Fr, F1 = D.cdf(La), D.cdf(Lr), D.cdf(1.0)
        pacc = float(Fa.mean()); acc_ex = float(np.maximum(Fa - F1, 0).mean()); pund = float(np.maximum(Fr - Fa, 0).mean())
        rk[dn] = dict(P_exceed=float(1 - F1), P_accept=pacc, P_accept_given_exceed=acc_ex / (1 - F1),
                      P_exceed_given_accept=(acc_ex / pacc if pacc > 0 else None), share_to_FE=pund, P_reject=float(1 - np.maximum(Fr, Fa).mean()))
    return rk


def analyse(T, C, kF, kP, rng, floor, sets, fams):
    M = np.array([r[kF].max() for r in T]); Mh = np.array([r[kP].max() for r in T])
    Mc = np.array([r[kF].max() for r in C]); Mhc = np.array([r[kP].max() for r in C])
    s, sc, rr = (M - Mh) / Mh, (Mc - Mhc) / Mhc, Mh / M
    st, fm = np.array([r["set"] for r in T]), np.array([r["fam"] for r in T])
    stc, fmc = np.array([r["set"] for r in C]), np.array([r["fam"] for r in C])
    gh = np.array([r["gh"] for r in T]); ug, gi = np.unique(gh, return_inverse=True)
    W = rng.multinomial(len(ug), np.full(len(ug), 1 / len(ug)), size=NB).astype(float)
    G = eval_groups(st, fm, sets, fams); Gc = dict(eval_groups(stc, fmc, sets, fams))
    res = dict(n_test=len(T), n_cal=len(C), n_geom_test=int(len(ug)), margin_floor=bool(floor))
    res["ks"] = {g: dict(p=float(stats.ks_2samp(s[sel], sc[Gc[g]]).pvalue), n_test=int(sel.sum()), n_cal=int(Gc[g].sum())) for g, sel in G if g in Gc}
    res["bias"] = {g: dict(share_under=float(np.mean(Mh[sel] < M[sel])), bias_median=float(np.median(((Mh - M) / M)[sel]))) for g, sel in G}
    nboot_groups = 1 + len(sets)

    def margins(sch, al):
        kt, kc = key(sch, st, fm), key(sch, stc, fmc); q = {}; m = np.full(len(T), np.nan)
        for g in np.unique(kc):
            v, k, n = cq(sc[kc == g], al, floor); q[g] = dict(q=v, k=k, n_cal=n, at_max=bool(k == n)); m[kt == g] = v
        assert not np.isnan(m).any(), "test group without calibration group"
        return q, m

    out = {}
    for sch in SCHEMES:
        out[sch] = {}
        for al in ALPHAS:
            q, m = margins(sch, al); miss = s > m; d = dict(margins=q, realised={})
            for g, sel in G:
                k, n = int(miss[sel].sum()), int(sel.sum()); d["realised"][g] = dict(miss=k / n, k=k, n=n, ci95_binom=cp(k, n))
            for g, sel in G[:nboot_groups]:
                km = np.bincount(gi, weights=(miss & sel).astype(float), minlength=len(ug)); nm = np.bincount(gi, weights=sel.astype(float), minlength=len(ug))
                b = (W @ km) / np.maximum(W @ nm, 1); d["realised"][g]["ci95_cluster_boot"] = [float(np.quantile(b, .025)), float(np.quantile(b, .975))]
            La, Lr = 1.0 / ((1 + m) * rr), 1.0 / rr
            d["efficiency"] = {}
            for Lv in ACC_L + REJ_L:
                acc, rej = triage(La, Lr, Lv)
                d["efficiency"][str(Lv)] = {g: dict(accept=float(acc[sel].mean()), reject=float(rej[sel].mean()), to_FE=float((~acc & ~rej)[sel].mean())) for g, sel in G}
            w = np.maximum(Lr - La, 0)
            d["band"] = dict(L_accept_median=float(np.median(La)), L_reject_median=float(np.median(Lr)), width_median=float(np.median(w)), width_p90=float(np.quantile(w, .9)))
            d["risk_assumed_dists"] = scen(La, Lr)
            out[sch][str(al)] = d
    res["schemes"] = out
    curve = {}
    for sch in ("FS", "G"):
        curve[sch] = []
        for al in ALPHA_CURVE:
            _, m = margins(sch, al); La, Lr = 1.0 / ((1 + m) * rr), 1.0 / rr
            curve[sch].append(dict(alpha=al, realised_miss_all=float(np.mean(s > m)), accept_0p95=float(triage(La, Lr, 0.95)[0].mean()),
                                   accept_1p02=float(triage(La, Lr, 1.02)[0].mean()), scenario=scen(La, Lr)))
    res["curve_accept_vs_risk"] = curve
    return res


def leaves(d, p=()):
    if isinstance(d, dict):
        for k, v in d.items(): yield from leaves(v, p + (k,))
    else:
        yield p, d


def compare(mine, hist):
    """All numeric leaves of hist that exist in mine: max abs difference and the worst leaf."""
    n, worst, bad = 0, (0.0, None), []
    for p, v in leaves(hist):
        x = mine
        try:
            for k in p: x = x[k]
        except (KeyError, TypeError):
            continue
        if isinstance(v, list) and isinstance(x, list) and len(v) == len(x):
            pairs = list(zip(x, v))
        else:
            pairs = [(x, v)]
        for a, b in pairs:
            if isinstance(b, bool) or b is None or not isinstance(b, (int, float)): continue
            n += 1; dlt = abs(float(a) - float(b)) if np.isfinite(b) else (0.0 if a == b else np.inf)
            if dlt > worst[0]: worst = (dlt, "/".join(map(str, p)))
            if dlt > 1e-9: bad.append(("/".join(map(str, p)), a, b))
    return dict(n_leaves_compared=n, max_abs_diff=worst[0], worst_leaf=worst[1], n_diff_gt_1em9=len(bad), examples=bad[:10])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--floor", type=int, default=1); ap.add_argument("--boot_seed", type=int, default=20261113)
    ap.add_argument("--repro", default=""); ap.add_argument("--repro_map", nargs="*", default=[])
    A = ap.parse_args()
    import eaai_evalcore_L as C
    rr = C.RunRecord(__file__, A, seeds=dict(bootstrap=A.boot_seed), extra_code=("eaai_risk_L.py", "eaai_metrics_L.py"))

    def run():
        rng = np.random.default_rng(A.boot_seed); OUT = dict(definitions=__doc__, margin_floor=bool(A.floor), per_run={}, summary={})
        specs = []
        for s in A.run:
            lab, paths = s.split("=", 1); tp, cpth = paths.split(","); specs.append((lab, tp, cpth))
        rr.set_data([p for _, a, b in specs for p in (a, b)])
        for lab, tp, cpth in specs:
            PT, PC = EM.Pred(C.guard(tp)), EM.Pred(C.guard(cpth))
            T, Cc = rows_from(PT), rows_from(PC)
            sets = sorted({r["set"] for r in T + Cc}); fams = sorted({r["fam"] for r in T + Cc})
            o = dict(test=tp, cal=cpth, test_meta_ckpt=PT.meta["ckpt"], cal_meta_ckpt=PC.meta["ckpt"])
            assert PT.meta["ckpt_sha256"] == PC.meta["ckpt_sha256"], "test and calibration predictions from different checkpoints"
            assert not ({r["gh"] for r in T} & {r["gh"] for r in Cc}), "calibration and test share base geometries"
            if "uF" in T[0] and "uF" in Cc[0]: o["single"] = analyse(T, Cc, "uF", "uP", rng, A.floor, sets, fams)
            o["envelope"] = analyse(T, Cc, "uFe", "uPe", rng, A.floor, sets, fams)
            OUT["per_run"][lab] = o
            for what in ("single", "envelope"):
                if what not in o: continue
                d = o[what]["schemes"]
                print(f"{lab:6s} {what:8s} FS a=.05 miss all {d['FS']['0.05']['realised']['all']['miss']:.3f} "
                      + " ".join(f"{g}={v['miss']:.2f}" for g, v in d['FS']['0.05']['realised'].items() if g != 'all')
                      + f" | acc0.95 {d['FS']['0.05']['efficiency']['0.95']['all']['accept']:.3f} miss1.02 {d['FS']['0.05']['efficiency']['1.02']['all']['accept']:.3f}"
                      + f" | G miss all {d['G']['0.05']['realised']['all']['miss']:.3f}", flush=True)
        if A.repro:
            H = json.load(open(A.repro)); OUT["reproduction"] = {}
            for mp in A.repro_map:
                lab, hp = mp.split("="); hm, hr = hp.split("/")
                for what in ("single", "envelope"):
                    hist = H["per_seed"][hm][hr][what]; mine = OUT["per_run"][lab][what]
                    OUT["reproduction"][f"{lab} {what}"] = c = compare(mine, hist)
                    print(f"REPRO {lab} {what} vs {hm}/{hr}: {c['n_leaves_compared']} leaves, max |diff| {c['max_abs_diff']:.3g} "
                          f"({c['worst_leaf']}), {c['n_diff_gt_1em9']} > 1e-9", flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(A.out)), exist_ok=True); json.dump(OUT, open(A.out, "w"), indent=1, default=float)
        rr.rec["output"] = os.path.abspath(A.out); print("saved", A.out)
    C.run_guarded(rr, run)


if __name__ == "__main__":
    main()
