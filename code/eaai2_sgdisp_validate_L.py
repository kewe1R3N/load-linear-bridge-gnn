"""EAAI v2 validation of a displacement-supervised StructGNN (SD) run (new file): eaai2_validate_L.validate_run unchanged (same
VAL, selection rule, validation.json schema) with model "SD" registered as a direct-route model whose forces come from its
predicted displacements (eaai2_sgdisp_L.register_SD, width from <run>/sd_meta.json).

  python code/eaai2_sgdisp_validate_L.py --run eaai_v2/checkpoints/SD_R2_e75_lr0.0003_s0 [--device cuda] [--n_graphs N] [--max_ckpts K]
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True); ap.add_argument("--device", default="cpu"); ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--n_graphs", type=int, default=None); ap.add_argument("--out", default=""); ap.add_argument("--outdir", default=None)
    ap.add_argument("--dir", default=None); ap.add_argument("--max_ckpts", type=int, default=0, help="smoke tests only")
    A = ap.parse_args()
    import eaai2_sgdisp_L as SD
    meta = json.load(open(os.path.join(A.run, "sd_meta.json"))); SD.register_SD(meta["hidden"])
    import eaai2_validate_L as EV
    rec, at, st = EV.run_settings(A.run)
    assert at["model"] == "SD", f"not an SD run: model {at['model']!r}"
    ev = EV.Evaluator(A.device, A.threads, A.dir or st["dir"], A.n_graphs if A.n_graphs is not None else st["n_graphs"], st["util"], st["members"])
    print(f"validation data loaded ({ev.load_s:.0f}s): {ev.data_dir}, util {st['util']}, members {st['members']}, SD hidden {meta['hidden']}", flush=True)
    res = EV.validate_run(A.run, ev, A.device, A.out or None, A.outdir, A.max_ckpts)
    out = A.out or os.path.join(A.run, "validation.json"); res.update(sd_hidden=meta["hidden"]); json.dump(res, open(out, "w"), indent=1)
    print("selected:", json.dumps(res["selected"]), "| written", out, flush=True)
