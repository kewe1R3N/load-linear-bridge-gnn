"""EAAI v2 ablation validation (new file): all checkpoints of an eaai2_abl_train_L run with eaai2_validate_L's Evaluator and
validate_ckpts (same VAL and selection rule), eaai2_common_L.build_model("L") rebound in-process to the ablated network
recorded in <run>/abl_meta.json (as abl14m_validate_L.py does for v1).

  python code/eaai2_abl_validate_L.py --run eaai_v2/checkpoints/ablm_<...> [--device cpu] [--threads 4] [--n_graphs N]
"""
import argparse, glob, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--run", required=True); ap.add_argument("--device", default="cpu"); ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--n_graphs", type=int, default=None); ap.add_argument("--out", default=""); ap.add_argument("--dir", default=None)
ap.add_argument("--max_ckpts", type=int, default=0)
A = ap.parse_args()
import eaai2_common_L as EC  # noqa: E402
import eaai2_validate_L as EV  # noqa: E402
import abl14_models_L as AB  # noqa: E402
import abl14m_models_L as ABM  # noqa: E402

meta = json.load(open(os.path.join(A.run, "abl_meta.json"))); ABLATE, MATCHED = meta["ablate"], meta["matched"]
_bm = EC.build_model


def build_model(model, g_moment="sqrt_rin", d=256):
    if model == "L":
        return ABM.GNNLoadLinAblM(d=d, ablate=ABLATE) if MATCHED else AB.GNNLoadLinAbl(d=d, ablate=ABLATE)
    return _bm(model, g_moment, d)


EC.build_model = build_model
rec, at, st = EV.run_settings(A.run)
assert at["model"] == "L" and at.get("abl_ablate", ABLATE) == ABLATE
cks = sorted(glob.glob(os.path.join(A.run, "ckpt_*_pct*_step*.pt")), key=lambda p: EV.step_of(p)[0])
cks = EV.thin(cks, A.max_ckpts)
dr = os.path.join(A.run, "data_record.json"); total = json.load(open(dr))["total_steps"] if os.path.exists(dr) else None
ev = EV.Evaluator(A.device, A.threads, A.dir or st["dir"], A.n_graphs if A.n_graphs is not None else st["n_graphs"], st["util"], st["members"])
res = EV.validate_ckpts("L", cks, "sqrt_rin", ev, A.device, total)
res.update(run=A.run, run_status=rec.get("status"), abl_ablate=ABLATE, abl_matched=MATCHED, abl_variant=meta["variant"])
out = A.out or os.path.join(A.run, "validation.json"); json.dump(res, open(out, "w"), indent=1)
print("selected:", json.dumps(res["selected"]), "| written", out, flush=True)
