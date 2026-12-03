"""EAAI v2 validation of a batch-3 StructGNN tuning run "S3" (new file): eaai2_validate_L's Evaluator and validate_run unchanged
(same VAL, selection rule, validation.json schema, results/validation copies), with model "S3" registered as a direct-route model
built from <run>/s3_meta.json (eaai2_s3model_L.register_S3), as eaai2_gt_validate_L.py does for T.

  python code/eaai2_s3_validate_L.py --run eaai_v2/checkpoints/S3_R2_e75_lr0.0003_sio_s0 [--device cuda] [--n_graphs N] [--max_ckpts K]
         [--out x.json] [--outdir D]
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)


def s3_hp_of(run):
    p = os.path.join(run, "s3_meta.json")
    return json.load(open(p))["hp"] if os.path.exists(p) else None


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True); ap.add_argument("--device", default="cpu"); ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--n_graphs", type=int, default=None); ap.add_argument("--out", default=""); ap.add_argument("--outdir", default=None)
    ap.add_argument("--dir", default=None); ap.add_argument("--max_ckpts", type=int, default=0, help="smoke tests only")
    A = ap.parse_args()
    import eaai2_s3model_L as S3M
    hp = S3M.register_S3(s3_hp_of(A.run))
    import eaai2_validate_L as EV  # noqa: E402
    rec, at, st = EV.run_settings(A.run)
    assert at["model"] == "S3", f"not an S3 run: model {at['model']!r}"
    ev = EV.Evaluator(A.device, A.threads, A.dir or st["dir"], A.n_graphs if A.n_graphs is not None else st["n_graphs"], st["util"], st["members"])
    print(f"validation data loaded ({ev.load_s:.0f}s): {ev.data_dir}, util {st['util']}, members {st['members']}, S3 hp {hp}", flush=True)
    res = EV.validate_run(A.run, ev, A.device, A.out or None, A.outdir, A.max_ckpts)
    out = A.out or os.path.join(A.run, "validation.json")
    res.update(s3_hp=hp); json.dump(res, open(out, "w"), indent=1)
    print("selected:", json.dumps(res["selected"]), "| written", out, flush=True)
