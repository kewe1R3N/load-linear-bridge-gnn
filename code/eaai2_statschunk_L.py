"""Paired statistics for batch 1 + batch 2 from whole-model AND chunked prediction files (new file; nothing existing is edited).

Same idea as eaai2_statslean_L.py: every prediction file is loaded alone, its per-structure metric table is computed with the
unchanged eaai2_stats_L.metric_table, and the unchanged eaai2_stats_L.run_stats (bootstrap, quantiles, comparisons) then runs on
these light objects. Additions:
  * a model may be given by several chunk files (one per development pickle, written by eaai2_predictx_L.py --chunks 1); their
    tables and block arrays are concatenated in sorted file-name order = the order of a whole-model file;
  * only blocks of state 'edit' are kept (chunk files may store that state only), so files with and without the base state pair;
  * comparisons L-T, L-Snat, L-SD are added to the protocol list.
EXPLORATORY development evaluation only; no --sealed path exists here.

  python code/eaai2_statschunk_L.py --whole eaai_v2/results/posttrain_dev_batch1 --chunks eaai_v2/results/posttrain_dev_batch2
         --out eaai_v2/results/posttrain_dev_batch2/stats.json [--nboot 2000]
reads <whole>/selection.json + predictions/<label>_s<seed>.npz and <chunks>/selection_batch2.json +
predictions_chunks/<label>_s<seed>__*.npz (models whose 6 chunk files are not all present are skipped and listed).
"""
import argparse, gc, glob, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eaai2_stats_L as ST  # noqa: E402
import eaai2_posttrain_L as PT  # noqa: E402

_real_pred2, _real_table, _guard = ST.M2.Pred2, ST.metric_table, ST.EC.guard_v2
METRICS = list(ST.DEFAULT_METRICS); STATE = "edit"; FILES = {}; GIDX_MIN = 0


class Light:
    def __init__(self, key, members="all"):
        t0 = time.time(); bs, tabs, self.meta = [], [], None
        for path in FILES[key]:
            P = _real_pred2(_guard(path), members); keep = (P.b["state"].astype(str) == STATE) & (P.b["gidx"] >= GIDX_MIN); self.meta = self.meta or P.meta
            T = _real_table(P, METRICS, STATE); bs.append({k: v[keep].copy() for k, v in P.b.items()}); tabs.append({m: T[m][keep] for m in METRICS})
            del P, T; gc.collect()
        self.path = FILES[key][0] if len(FILES[key]) == 1 else f"{len(FILES[key])} chunk files: {os.path.dirname(FILES[key][0])}/{key}__*.npz"
        self.b = {k: np.concatenate([b[k] for b in bs]) for k in bs[0]}; self.tab = {m: np.concatenate([t[m] for t in tabs]) for m in METRICS}
        self.nb = len(self.b["src"]); print("table", key, self.nb, "blocks", f"{time.time() - t0:.0f}s", flush=True)

    def key(self, i):
        return (str(self.b["src"][i]), int(self.b["gidx"][i]), str(self.b["state"][i]))


def _table(P, metrics, state):
    assert state == STATE and set(metrics) <= set(METRICS)
    return {m: P.tab[m] for m in metrics}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--whole", default=""); ap.add_argument("--chunks", default=""); ap.add_argument("--out", required=True)
    ap.add_argument("--nboot", type=int, default=2000); ap.add_argument("--n_chunks", type=int, default=6)
    ap.add_argument("--gidx_min", type=int, default=0, help="keep structures with index >= this (100 = exclude the checkpoint-selection subset)"); A = ap.parse_args()
    global GIDX_MIN; GIDX_MIN = A.gidx_min
    specs, skipped = [], []
    if A.whole:
        for r in json.load(open(os.path.join(A.whole, "selection.json"))):
            k = f"{r['label']}_s{r['seed']}"; FILES[k] = [os.path.join(A.whole, "predictions", k + ".npz")]; specs.append((r["label"], str(r["seed"]), k))
    if A.chunks:
        for r in json.load(open(os.path.join(A.chunks, "selection_batch2.json"))):
            k = f"{r['label']}_s{r['seed']}"; fs = sorted(glob.glob(os.path.join(A.chunks, "predictions_chunks", k + "__*.npz")))
            fs = [f for f in fs if not f.endswith(".tmp.npz")]
            if len(fs) != A.n_chunks: skipped.append(k); continue
            assert all(json.loads(str(np.load(f)["meta_json"]))["ckpt_sha256"] == r["selected"]["sha256"] for f in fs), k
            assert k not in FILES, f"label {k} in both directories"; FILES[k] = fs; specs.append((r["label"], str(r["seed"]), k))
    print("models", [f"{l}:{s}" for l, s, _ in specs], "skipped (chunks incomplete)", skipped, flush=True)
    for c in ("L-T", "L-Snat", "L-SD"):
        if c not in PT.COMPARE: PT.COMPARE.append(c)
    present = {l for l, _, _ in specs}; comps = [c for c in PT.COMPARE if set(c.split("-")) <= present]
    comps += [f"{l}-{l[:-5]}" for l in present if l.endswith("_e150") and l[:-5] in present]
    ST.M2.Pred2 = Light; ST.metric_table = _table; ST.EC.guard_v2 = (lambda g: (lambda p, sealed=False: p if p in FILES else g(p, sealed)))(ST.EC.guard_v2)
    S = ST.run_stats(specs, comps, METRICS, PT.GROUPS, nboot=A.nboot)
    S["lean_driver"] = "eaai2_statschunk_L.py (one prediction file in memory at a time; edit-state blocks only; run_stats unchanged)"
    S["skipped_incomplete"] = skipped; S["gidx_min"] = A.gidx_min; S["files"] = {f"{l}:{s}": FILES[k] for l, s, k in specs}
    json.dump(S, open(A.out, "w"), indent=1); print("saved", A.out, comps, flush=True)
    for met in ("env_sw_both",):
        for g in ("homog_all", "het_all"):
            print(met, g, {m: round(v["mean"], 4) for m, v in S["metrics"][met][g]["per_model"].items()})


if __name__ == "__main__":
    main()
