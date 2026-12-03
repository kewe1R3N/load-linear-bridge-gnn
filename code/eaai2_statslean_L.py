"""Memory-lean driver for eaai2_stats_L.run_stats (new file; eaai2_stats_L.py and eaai2_posttrain_L.py are unchanged).

Why: run_stats keeps every prediction file in memory at once (21 files of ~5 GB on the full ds2 development set -> the process was
killed by the kernel at 30 GB, 2026-11-17).  Here each file is loaded alone, its per-structure metric table is computed with the
unchanged eaai2_stats_L.metric_table, and only that table plus the small per-block arrays are kept.  run_stats itself (bootstrap
weights, quantiles, comparisons) then runs unchanged on these light objects, so the numbers are those run_stats would give.

EXPLORATORY development evaluation only; no --sealed path exists here.

  python code/eaai2_statslean_L.py --dir eaai_v2/results/posttrain_dev_batch1 [--nboot 2000]
reads <dir>/selection.json and <dir>/predictions/<label>_s<seed>.npz, writes <dir>/stats.json.
"""
import argparse, gc, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eaai2_stats_L as ST  # noqa: E402
import eaai2_posttrain_L as PT  # noqa: E402

_real_pred2, _real_table = ST.M2.Pred2, ST.metric_table
METRICS = list(ST.DEFAULT_METRICS); STATE = "edit"


class Light:
    def __init__(self, path, members="all"):
        t0 = time.time(); P = _real_pred2(path, members)
        self.path, self.nb, self.meta = P.path, P.nb, P.meta
        self.b = {k: v.copy() for k, v in P.b.items()}
        self.tab = _real_table(P, METRICS, STATE)
        del P; gc.collect(); print("table", os.path.basename(path), f"{time.time() - t0:.0f}s", flush=True)

    def key(self, i):
        return (str(self.b["src"][i]), int(self.b["gidx"][i]), str(self.b["state"][i]))


def _table(P, metrics, state):
    assert state == STATE and set(metrics) <= set(METRICS)
    return {m: P.tab[m] for m in metrics}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--nboot", type=int, default=2000)
    A = ap.parse_args(); sel = json.load(open(os.path.join(A.dir, "selection.json")))
    specs = [(r["label"], str(r["seed"]), os.path.join(A.dir, "predictions", f"{r['label']}_s{r['seed']}.npz")) for r in sel]
    present = {l for l, _, _ in specs}; comps = [c for c in PT.COMPARE if set(c.split("-")) <= present]
    comps += [f"{l}-{l[:-5]}" for l in present if l.endswith("_e150") and l[:-5] in present]
    ST.M2.Pred2 = Light; ST.metric_table = _table
    S = ST.run_stats(specs, comps, METRICS, PT.GROUPS, nboot=A.nboot)
    S["lean_driver"] = "eaai2_statslean_L.py (one prediction file in memory at a time; run_stats unchanged)"
    json.dump(S, open(os.path.join(A.dir, "stats.json"), "w"), indent=1); print("saved stats.json", comps, flush=True)


if __name__ == "__main__":
    main()
