"""Batch-3 paired statistics (new file; nothing existing is edited). Same procedure as code/eaai2_statschunk_L.py (its Light
loader, edit-state tables and the unchanged eaai2_stats_L.run_stats), with two additions:
  * --chunks accepts SEVERAL chunk directories (comma-separated; e.g. batch 2 for F / S / T s0 and batch 3), each with its
    selection_batch2.json + predictions_chunks/ written by eaai2_predictx_L / eaai2_predictx3_L; a (label, seed) may appear once;
  * the batch-3 comparisons (B3_COMPARE, labels of eaai2_predictx3_L.label_of3) and --extra_compare A-B,C-D are appended to
    eaai2_posttrain_L.COMPARE; a comparison is computed only when both labels are present.
Per-family groups (homog_arch, het_girder, ...) are in eaai2_posttrain_L.GROUPS, so a leave-one-family-out model is compared with
the all-family model on its held-out family in that family's groups. EXPLORATORY development evaluation only (no --sealed path).

  python code/eaai2_statschunk3_L.py --whole eaai_v2/results/posttrain_dev_batch1 \
         --chunks eaai_v2/results/posttrain_dev_batch2,eaai_v2/results/posttrain_dev_batch3 --out eaai_v2/results/posttrain_dev_batch3/stats.json
"""
import argparse, glob, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eaai2_posttrain_L as PT  # noqa: E402
import eaai2_statschunk_L as SC  # noqa: E402
ST = SC.ST

FAMS = ("vierendeel", "arch", "girder")
B3_COMPARE = ([f"L-L_lofo_{f}" for f in FAMS] + [f"N-N_lofo_{f}" for f in FAMS] + [f"L_lofo_{f}-N_lofo_{f}" for f in FAMS]
              + ["L-L_frac50", "L-L_frac25", "N-N_frac50", "N-N_frac25", "L_frac50-N_frac50", "L_frac25-N_frac25"]
              + ["L_torsw100-L", "L_torsw1000-L", "L_R3-L"]
              + ["S3_sioln-S", "S3_sioln_lr0.0001-S", "S3_ln-S", "S3_sio-S", "S3_sioln-S3_sioln_lr0.0001", "L-S3_sioln", "F-S3_sioln", "T-S3_sioln"]
              + ["L-T"] + [f"{m}_lr{lr}-{m}" for m in ("L", "N", "T") for lr in ("0.0001", "0.001")])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--whole", default=""); ap.add_argument("--chunks", default=""); ap.add_argument("--out", required=True)
    ap.add_argument("--nboot", type=int, default=2000); ap.add_argument("--n_chunks", type=int, default=6); ap.add_argument("--extra_compare", default="")
    A = ap.parse_args(); specs, skipped = [], []
    if A.whole:
        for r in json.load(open(os.path.join(A.whole, "selection.json"))):
            k = f"{r['label']}_s{r['seed']}"; SC.FILES[k] = [os.path.join(A.whole, "predictions", k + ".npz")]; specs.append((r["label"], str(r["seed"]), k))
    for cd in [c for c in A.chunks.split(",") if c]:
        for r in json.load(open(os.path.join(cd, "selection_batch2.json"))):
            k = f"{r['label']}_s{r['seed']}"; fs = sorted(glob.glob(os.path.join(cd, "predictions_chunks", k + "__*.npz")))
            fs = [f for f in fs if not f.endswith(".tmp.npz")]
            if len(fs) != A.n_chunks: skipped.append(f"{cd}:{k}"); continue
            assert all(json.loads(str(np.load(f)["meta_json"]))["ckpt_sha256"] == r["selected"]["sha256"] for f in fs), k
            assert k not in SC.FILES, f"label {k} in two directories"; SC.FILES[k] = fs; specs.append((r["label"], str(r["seed"]), k))
    print("models", [f"{l}:{s}" for l, s, _ in specs], "skipped (chunks incomplete)", skipped, flush=True)
    for c in ["L-T", "L-Snat", "L-SD"] + B3_COMPARE + [c for c in A.extra_compare.split(",") if c]:
        assert c.count("-") == 1, c
        if c not in PT.COMPARE: PT.COMPARE.append(c)
    present = {l for l, _, _ in specs}; comps = [c for c in PT.COMPARE if set(c.split("-")) <= present]
    comps += [f"{l}-{l[:-5]}" for l in present if l.endswith("_e150") and l[:-5] in present]
    ST.M2.Pred2 = SC.Light; ST.metric_table = SC._table
    ST.EC.guard_v2 = (lambda g: (lambda p, sealed=False: p if p in SC.FILES else g(p, sealed)))(ST.EC.guard_v2)
    S = ST.run_stats(specs, comps, SC.METRICS, PT.GROUPS, nboot=A.nboot)
    S["lean_driver"] = "eaai2_statschunk3_L.py (eaai2_statschunk_L loader; several chunk directories; run_stats unchanged)"
    S["skipped_incomplete"] = skipped; S["files"] = {f"{l}:{s}": SC.FILES[k] for l, s, k in specs}
    os.makedirs(os.path.dirname(os.path.abspath(A.out)), exist_ok=True); json.dump(S, open(A.out, "w"), indent=1); print("saved", A.out, comps, flush=True)
    for g in ("homog_all", "het_all"):
        print("env_sw_both", g, {m: round(v["mean"], 4) for m, v in S["metrics"]["env_sw_both"][g]["per_model"].items()})


if __name__ == "__main__":
    main()
