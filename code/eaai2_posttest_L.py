"""Tests of the v2 statistics and risk wrappers against the unchanged v1 code, on v2 development prediction files (new file).
  1. eaai2_stats_L.run_stats(members='all', metric env_sw_both) vs code/eaai_stats_L.py (v1 CLI, same files, same bootstrap
     seed): every per-file P90 / interval and every comparison number must be identical.
  2. eaai2_risk_L with members='all': its 'single' and 'envelope' analyses vs eaai_risk_L.analyse on v1 rows
     (eaai_risk_L.rows_from on eaai_metrics_L.Pred), same simulated split, same rng order -> identical.
  3. main-member mask active: members='main' differs from 'all' for at least some numbers (sanity), and the main-member
     envelope gn of eaai2_stats_L equals an independent recomputation for a sample of structures.
  python code/eaai2_posttest_L.py --pred L:0=a.npz N:0=b.npz [--split 0:10,10:20] --out eaai_v2/checks/posttest.json
"""
import argparse, json, os, subprocess, sys, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eaai_metrics_L as EM  # noqa: E402
import eaai_risk_L as R1  # noqa: E402
import eaai2_metrics_L as M2  # noqa: E402
import eaai2_stats_L as ST  # noqa: E402
import eaai2_risk_L as R2  # noqa: E402


def leaves(d, p=""):
    if isinstance(d, dict):
        for k, v in d.items(): yield from leaves(v, f"{p}/{k}")
    elif isinstance(d, list) and d and all(isinstance(x, (int, float)) for x in d):
        for i, x in enumerate(d): yield f"{p}[{i}]", x
    elif isinstance(d, (int, float)) and not isinstance(d, bool):
        yield p, d


def cmp(a, b):
    la, lb = dict(leaves(a)), dict(leaves(b)); common = set(la) & set(lb)
    diffs = [abs(la[k] - lb[k]) for k in common if np.isfinite(la[k]) and np.isfinite(lb[k])]
    return dict(n_compared=len(common), max_abs_diff=max(diffs) if diffs else None, n_only_v1=len(set(lb) - set(la)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pred", nargs="+", required=True); ap.add_argument("--split", default="0:10,10:20")
    ap.add_argument("--out", required=True); A = ap.parse_args(); rep = {}
    specs = [EM.parse_spec(s) for s in A.pred]; models = list(dict.fromkeys(m for m, _, _ in specs))
    comp = [f"{models[0]}-{m}" for m in models[1:]]
    # 1. stats
    v2 = ST.run_stats(specs, comp, ["env_sw_both"], ["het_all", "homog_all"], members="all", nboot=300)
    tmp = tempfile.mkdtemp(prefix="posttest_", dir=os.environ.get("EAAI2_TMP"))
    subprocess.run([sys.executable, f"{HERE}/eaai_stats_L.py", "--pred", *A.pred, "--compare", *comp, "--out", f"{tmp}/v1.json", "--nboot", "300"],
                   check=True, capture_output=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    v1 = json.load(open(f"{tmp}/v1.json"))
    rep["stats_vs_v1"] = {g: cmp({k: v for k, v in v2["metrics"]["env_sw_both"][g].items() if k in ("per_file", "compare")},
                                 {k: v for k, v in v1["groups"][g].items() if k in ("per_file", "compare")}) for g in ("het_all", "homog_all")}
    vm = ST.run_stats(specs, comp, ["env_sw_both"], ["het_all"], members="main", nboot=300)
    rep["stats_main_differs_from_all"] = any(abs(vm["metrics"]["env_sw_both"]["het_all"]["per_file"][k]["P90"] - v2["metrics"]["env_sw_both"]["het_all"]["per_file"][k]["P90"]) > 1e-12
                                             for k in vm["metrics"]["env_sw_both"]["het_all"]["per_file"])
    # 3. independent main-member recomputation (first file, first 30 edit blocks)
    P = M2.Pred2(specs[0][2], "all"); worst = 0.0; n = 0
    tab = ST.metric_table(M2.Pred2(specs[0][2], "main"), ["env_sw_both"], "edit")["env_sw_both"]
    for i in range(P.nb):
        if str(P.b["state"][i]) != "edit" or n >= 30: continue
        B = P.block(i); r, _ = P.roles(i); mn = r == 1; ii = np.flatnonzero(np.isin(B["kinds"], ("sw_patch", "sw_axle2")))
        EF, EP = B["uF"][ii].max(0)[mn], B["uP"][ii].max(0)[mn]; Mx = EF.max(); g = EF >= 0.5 * Mx
        worst = max(worst, abs(float(np.abs(EP - EF)[g].max() / Mx) - tab[i])); n += 1
    rep["main_envelope_independent"] = dict(blocks=n, max_abs_diff=worst)
    # 2. risk
    (t0, t1), (c0, c1) = [tuple(map(int, x.split(":"))) for x in A.split.split(",")]
    lab, _, path = specs[0]
    P2 = M2.Pred2(path, "all"); T2 = R2.rows_from(P2, sel=lambda i: t0 <= int(P2.b["gidx"][i]) < t1); C2 = R2.rows_from(P2, sel=lambda i: c0 <= int(P2.b["gidx"][i]) < c1)
    mine = R2.evaluate(T2, C2, np.random.default_rng(20261113), 1)
    P1 = EM.Pred(path); rows = R1.rows_from(P1); gi = [int(P1.b["gidx"][i]) for i in range(P1.nb) if str(P1.b["state"][i]) == "edit"]
    T1 = [r for r, g in zip(rows, gi) if t0 <= g < t1]; C1 = [r for r, g in zip(rows, gi) if c0 <= g < c1]
    sets = sorted({r["set"] for r in T1 + C1}); fams = sorted({r["fam"] for r in T1 + C1}); rng = np.random.default_rng(20261113)
    ref = dict(single=R1.analyse(T1, C1, "uF", "uP", rng, 1, sets, fams), envelope=R1.analyse(T1, C1, "uFe", "uPe", rng, 1, sets, fams))
    rep["risk_vs_v1"] = {k: cmp(mine[k], ref[k]) for k in ("single", "envelope")}
    rep["risk_scores_available"] = list(mine)
    rep["ok"] = (all(v["max_abs_diff"] == 0.0 for v in rep["stats_vs_v1"].values()) and all(v["max_abs_diff"] == 0.0 for v in rep["risk_vs_v1"].values())
                 and rep["stats_main_differs_from_all"] and rep["main_envelope_independent"]["max_abs_diff"] < 1e-12)
    os.makedirs(os.path.dirname(os.path.abspath(A.out)), exist_ok=True); json.dump(rep, open(A.out, "w"), indent=1); print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
