"""EAAI v2 validation of a Graph-Transformer (T) run (new file): all checkpoints of an eaai2_gt_train_L run with
eaai2_validate_L's Evaluator and validate_ckpts (same VAL, same selection rule, same validation.json schema and the same
results/validation/val_<run>.{json,csv} copies), with model "T" registered in the shared model table as a direct-route model
(superpose False) and eaai2_common_L.build_model("T") returning eaai2_gtmodel_L.GNNGraphTransformer with the hyper-parameters
recorded in <run>/t_meta.json (as eaai2_abl_validate_L.py does for the ablations).

  python code/eaai2_gt_validate_L.py --run eaai_v2/checkpoints/T_R2_e75_lr0.0003_s0 [--device cuda] [--threads 4]
         [--n_graphs N] [--max_ckpts K] [--out x.json] [--outdir D]
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)


def register_T(hp=None):
    """Make 'T' known to eaai_common_L / eaai2_common_L (MODELS table, build_model) in this process."""
    import eaai_common_L as EC1
    import eaai2_common_L as EC
    import eaai2_gtmodel_L as GT
    EC.MODELS.setdefault("T", dict(script="eaai2_gt_train_L.py", args=[], arm="F0", superpose=False))   # same dict object as EC1.MODELS
    hp = dict(GT.T_DEFAULT, **(hp or {}))
    prev = EC.build_model

    def build_model(model, g_moment="sqrt_rin", d=256):
        if model == "T":
            return GT.GNNGraphTransformer(**hp)
        return prev(model, g_moment, d)
    EC.build_model = build_model; EC1.build_model = build_model
    return hp


def t_hp_of(run):
    p = os.path.join(run, "t_meta.json")
    return json.load(open(p))["hp"] if os.path.exists(p) else None


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True); ap.add_argument("--device", default="cpu"); ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--n_graphs", type=int, default=None); ap.add_argument("--out", default=""); ap.add_argument("--outdir", default=None)
    ap.add_argument("--dir", default=None); ap.add_argument("--max_ckpts", type=int, default=0, help="smoke tests only")
    A = ap.parse_args()
    hp = register_T(t_hp_of(A.run))
    import eaai2_validate_L as EV  # noqa: E402
    rec, at, st = EV.run_settings(A.run)
    assert at["model"] == "T", f"not a T run: model {at['model']!r}"
    ev = EV.Evaluator(A.device, A.threads, A.dir or st["dir"], A.n_graphs if A.n_graphs is not None else st["n_graphs"], st["util"], st["members"])
    print(f"validation data loaded ({ev.load_s:.0f}s): {ev.data_dir}, util {st['util']}, members {st['members']}, T hp {hp}", flush=True)
    res = EV.validate_run(A.run, ev, A.device, A.out or None, A.outdir, A.max_ckpts)
    out = A.out or os.path.join(A.run, "validation.json")
    res.update(t_hp=hp); json.dump(res, open(out, "w"), indent=1)
    print("selected:", json.dumps(res["selected"]), "| written", out, flush=True)
