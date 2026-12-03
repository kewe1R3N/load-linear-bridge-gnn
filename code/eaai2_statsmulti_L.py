"""Paired statistics over several chunk directories with extra comparisons (new file; nothing existing is edited).

Same computation as eaai2_statschunk_L.py (its Light tables and the unchanged eaai2_stats_L.run_stats); differences only in
which files are collected: --chunks takes a comma-separated list of directories, each read through the first existing of
--selnames (default selection_batch2.json), --labels keeps only these labels, --comps adds comparisons "A-B", --dedup keeps the first
occurrence of a run listed in several directories (added 2026-11-22; default behaviour unchanged).
EXPLORATORY development evaluation only; no sealed path.

  python code/eaai2_statsmulti_L.py --whole eaai_v2/results/posttrain_dev_batch1 --chunks dirA,dirB --labels L,N,L_e150,N_e150
         --comps L_e150-N_e150 --out <file>.json
"""
import argparse, glob, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eaai2_statschunk_L as SC  # noqa: E402
ST, PT, FILES = SC.ST, SC.PT, SC.FILES


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--whole", default=""); ap.add_argument("--chunks", default=""); ap.add_argument("--out", required=True)
    ap.add_argument("--nboot", type=int, default=2000); ap.add_argument("--n_chunks", type=int, default=6); ap.add_argument("--gidx_min", type=int, default=0)
    ap.add_argument("--labels", default=""); ap.add_argument("--comps", default=""); ap.add_argument("--selnames", default="selection_batch2.json"); ap.add_argument("--dedup", action="store_true")
    A = ap.parse_args(); SC.GIDX_MIN = A.gidx_min; keep = set(x for x in A.labels.split(",") if x)
    specs, skipped = [], []
    if A.whole:
        for r in json.load(open(os.path.join(A.whole, "selection.json"))):
            if keep and r["label"] not in keep: continue
            k = f"{r['label']}_s{r['seed']}"; FILES[k] = [os.path.join(A.whole, "predictions", k + ".npz")]; specs.append((r["label"], str(r["seed"]), k))
    for d in [x for x in A.chunks.split(",") if x]:
        sel = [os.path.join(d, n) for n in A.selnames.split(",") if os.path.exists(os.path.join(d, n))][0]
        for r in json.load(open(sel)):
            if keep and r["label"] not in keep: continue
            k = f"{r['label']}_s{r['seed']}"; fs = sorted(f for f in glob.glob(os.path.join(d, "predictions_chunks", k + "__*.npz")) if not f.endswith(".tmp.npz"))
            if len(fs) != A.n_chunks: skipped.append(k); continue
            assert all(json.loads(str(np.load(f)["meta_json"]))["ckpt_sha256"] == r["selected"]["sha256"] for f in fs), k
            if k in FILES and A.dedup: continue                    # same run listed in two directories (e.g. symlinked parent chunks)
            assert k not in FILES, f"label {k} in two directories"; FILES[k] = fs; specs.append((r["label"], str(r["seed"]), k))
    print("models", [f"{l}:{s}" for l, s, _ in specs], "skipped (chunks incomplete)", skipped, flush=True)
    for c in ("L-T", "L-Snat", "L-SD"):
        if c not in PT.COMPARE: PT.COMPARE.append(c)
    present = {l for l, _, _ in specs}; comps = [c for c in PT.COMPARE if set(c.split("-")) <= present]
    comps += [f"{l}-{l[:-5]}" for l in sorted(present) if l.endswith("_e150") and l[:-5] in present]
    for c in [x for x in A.comps.split(",") if x]:
        assert set(c.split("-")) <= present, c
        if c not in comps: comps.append(c)
    ST.M2.Pred2 = SC.Light; ST.metric_table = SC._table; ST.EC.guard_v2 = (lambda g: (lambda p, sealed=False: p if p in FILES else g(p, sealed)))(ST.EC.guard_v2)
    S = ST.run_stats(specs, comps, SC.METRICS, PT.GROUPS, nboot=A.nboot)
    S["lean_driver"] = "eaai2_statsmulti_L.py (eaai2_statschunk_L tables; run_stats unchanged)"; S["skipped_incomplete"] = skipped; S["gidx_min"] = A.gidx_min
    S["files"] = {f"{l}:{s}": FILES[k] for l, s, k in specs}; json.dump(S, open(A.out, "w"), indent=1); print("saved", A.out, comps, flush=True)
    for g in ("homog_all", "het_all"):
        print("env_sw_both", g, {m: round(v["mean"], 4) for m, v in S["metrics"]["env_sw_both"][g]["per_model"].items()})


if __name__ == "__main__":
    main()
