"""Package E tests (spec v1.1 sec. 4.3 sealing, sec. 5.8 self-check helpers).

  python code/eaai_test_E_L.py seal      sealing refusal test of eaai_predict_L.py (no sealed data is read)

seal:
 (1) real project root, FREEZE.json absent: eaai_predict_L.py with --data eaai_v1/data/sealed/<x>.pkl (also a glob and the
     directory) must exit non-zero with SealedAccessError BEFORE opening anything; the run record must say 'failed'.
 (2) temporary root (EAAI_ROOT=tmp) with tmp/eaai_v1/data/sealed/mini.pkl (2 DEVELOPMENT graphs copied from
     pilot_L/multiload/test_het_girder.pkl, not sealed data) and NO FREEZE.json: refused.
 (3) same temporary root after writing tmp/eaai_v1/protocol/FREEZE.json: accepted, prediction file written.
The real eaai_v1/protocol/FREEZE.json is never created; the test asserts it does not exist.
"""
import json, os, pickle, subprocess, sys, tempfile, glob
HERE = os.path.dirname(os.path.abspath(__file__)); Y2R = os.path.dirname(HERE)
PY = sys.executable
CK = f"{Y2R}/pilot_L/loadlin/model_LOADLIN_het_d256_aug3_e75_la1_seed0.pt"


def run(data, out, env=None):
    p = subprocess.run([PY, f"{HERE}/eaai_predict_L.py", "--kind", "L", "--ckpt", CK, "--data", data, "--out", out, "--threads", "2"],
                       capture_output=True, text=True, env=env)
    return p.returncode, p.stdout + p.stderr


def latest_record():
    fs = sorted(glob.glob(f"{Y2R}/eaai_v1/logs/runs/eaai_predict_L_*.json"), key=os.path.getmtime)
    return json.load(open(fs[-1]))


def seal():
    real_freeze = f"{Y2R}/eaai_v1/protocol/FREEZE.json"; assert not os.path.exists(real_freeze), "real FREEZE.json exists - test not applicable"
    res = {}
    for name, data in (("file", f"{Y2R}/eaai_v1/data/sealed/test_het_girder.pkl"), ("glob", f"{Y2R}/eaai_v1/data/sealed/*.pkl"),
                       ("dir", f"{Y2R}/eaai_v1/data/sealed")):
        rc, txt = run(data, f"{Y2R}/eaai_v1/predictions/dev/SHOULD_NOT_EXIST.npz")
        rec = latest_record()
        ok = rc != 0 and "SealedAccessError" in txt and rec["status"] == "failed" and not os.path.exists(f"{Y2R}/eaai_v1/predictions/dev/SHOULD_NOT_EXIST.npz")
        res[f"real_root_{name}"] = dict(refused=ok, returncode=rc, record_status=rec["status"], error=rec.get("error", "")[:200])
        print(name, "refused" if ok else "NOT REFUSED", rc, rec.get("error", "")[:160], flush=True)
    with tempfile.TemporaryDirectory() as td:
        sd = f"{td}/eaai_v1/data/sealed"; os.makedirs(sd); os.makedirs(f"{td}/eaai_v1/protocol")
        D = pickle.load(open(f"{Y2R}/pilot_L/multiload/test_het_girder.pkl", "rb")); D["graphs"] = D["graphs"][:2]
        pickle.dump(D, open(f"{sd}/mini_het_girder.pkl", "wb"))
        env = dict(os.environ, EAAI_ROOT=td)
        rc, txt = run(f"{sd}/mini_het_girder.pkl", f"{td}/out.npz", env)
        ok2 = rc != 0 and "SealedAccessError" in txt and not os.path.exists(f"{td}/out.npz")
        res["tmp_root_no_freeze"] = dict(refused=ok2, returncode=rc); print("tmp root, no FREEZE:", "refused" if ok2 else "NOT REFUSED", flush=True)
        open(f"{td}/eaai_v1/protocol/FREEZE.json", "w").write('{"test": "temporary, package E seal test"}')
        rc, txt = run(f"{sd}/mini_het_girder.pkl", f"{td}/out.npz", env)
        ok3 = rc == 0 and os.path.exists(f"{td}/out.npz")
        res["tmp_root_with_freeze"] = dict(accepted=ok3, returncode=rc, tail=txt[-300:]); print("tmp root, with FREEZE:", "accepted" if ok3 else "FAILED", flush=True)
    assert not os.path.exists(real_freeze)
    res["all_pass"] = all([res[k]["refused"] for k in res if k.startswith("real_root")] + [ok2, ok3])
    os.makedirs(f"{Y2R}/eaai_v1/results/smoke", exist_ok=True)
    json.dump(res, open(f"{Y2R}/eaai_v1/results/smoke/seal_test.json", "w"), indent=1); print("ALL PASS" if res["all_pass"] else "FAIL")


def selfcheck(argv):
    """selfcheck PRED.npz HIST_EVAL.json [direct|super] OUT.json: every numeric summary leaf of a historical
    eval_multiload_*_L.py json (per test set and homog_all / het_all, both states: case kinds, envelopes, single pattern) vs
    eaai_metrics_L on the prediction file, plus per-structure envelope gn from the historical raw values."""
    import numpy as np
    sys.path.insert(0, HERE); import eaai_metrics_L as EM
    pred, hist_p, mode, out = argv
    P = EM.Pred(pred); pb = EM.per_block(P); S = EM.summarise(P, pb); H = json.load(open(hist_p))
    HS = H["summary"][mode] if mode in H["summary"] else H["summary"]; HR = H["raw"]
    diffs = []; n = 0
    for k, hk in HS.items():
        for st, ho in hk.items():
            mo = S[st][k]
            for item, hv in ho.items():
                for leaf, v in hv.items():
                    if isinstance(v, bool) or not isinstance(v, (int, float)): continue
                    mine = mo[item][leaf] if leaf != "n" else (mo[item]["n"] if "n" in mo[item] else mo[item].get("n_structures"))
                    diffs.append((abs(float(mine) - float(v)), f"{k}/{st}/{item}/{leaf}", mine, v)); n += 1
    per = []
    for i in range(P.nb):
        src = str(P.b["src"][i]); ts = src[5:-4]; gi = int(P.b["gidx"][i]); st = str(P.b["state"][i])
        hr = HR[ts][mode][st] if mode in HR[ts] else HR[ts][st]
        for sw in EM.ENVELOPES:
            per.append(abs(pb["env"][sw][i]["gn"] - hr["env"][sw][gi]["gn"]))
    diffs.sort(key=lambda x: -x[0])
    res = dict(pred=pred, hist=hist_p, mode=mode, n_summary_leaves=n, max_abs_diff_summary=diffs[0][0], worst=diffs[0][1:],
               n_leaves_diff_gt_5em5=sum(d[0] > 5e-5 for d in diffs), n_per_structure_env=len(per), max_abs_diff_per_structure_env=float(max(per)),
               headline=dict(mine={g: S["edit"][g]["env_sw_both"]["P90"] for g in ("homog_all", "het_all")},
                             hist={g: HS[g]["edit"]["env_sw_both"]["P90"] for g in ("homog_all", "het_all")}))
    json.dump(res, open(out, "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "seal": seal()
    else: selfcheck(sys.argv[2:])
