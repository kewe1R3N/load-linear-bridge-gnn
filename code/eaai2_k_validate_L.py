"""Validation / checkpoint selection of the post-freeze exploratory models (GNNLoadLinK, GNNLoadLinP, GNNLoadLinA). New file.
Mechanism of eaai2_abl_validate_L.py (not edited): eaai2_validate_L's Evaluator and validate_ckpts (same VAL, same selection
rule as L), eaai2_common_L.build_model("L") rebound in-process to the class recorded in <run>/k_meta.json.

  python code/eaai2_k_validate_L.py --run eaai_v2/checkpoints_k/<run> [--device cuda]
"""
import argparse, glob, importlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--run", required=True); ap.add_argument("--device", default="cpu"); ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--n_graphs", type=int, default=None); ap.add_argument("--out", default=""); ap.add_argument("--max_ckpts", type=int, default=0)
A = ap.parse_args()
assert "checkpoints_k" in os.path.abspath(A.run)
import eaai2_common_L as EC  # noqa: E402
import eaai2_validate_L as EV  # noqa: E402

meta = json.load(open(os.path.join(A.run, "k_meta.json"))); mod, cls = meta["model_class"].rsplit(".", 1)
CLS = getattr(importlib.import_module(mod), cls); _bm = EC.build_model


def build_model(model, g_moment="sqrt_rin", d=256):
    return CLS(d=d) if model == "L" else _bm(model, g_moment, d)


EC.build_model = build_model
rec, at, st = EV.run_settings(A.run); assert at["model"] == "L"
cks = sorted(glob.glob(os.path.join(A.run, "ckpt_*_pct*_step*.pt")), key=lambda p: EV.step_of(p)[0]); cks = EV.thin(cks, A.max_ckpts)
total = json.load(open(os.path.join(A.run, "data_record.json")))["total_steps"]
ev = EV.Evaluator(A.device, A.threads, st["dir"], A.n_graphs if A.n_graphs is not None else st["n_graphs"], st["util"], st["members"])
print(f"validation data loaded ({ev.load_s:.0f}s): {st['dir']}, util {st['util']}, members {st['members']}, class {meta['model_class']}", flush=True)
res = EV.validate_ckpts("L", cks, "sqrt_rin", ev, A.device, total)
res.update(run=A.run, run_status=rec.get("status"), k_model_class=meta["model_class"], post_freeze=True)
out = A.out or os.path.join(A.run, "validation.json"); json.dump(res, open(out, "w"), indent=1)
print("selected:", json.dumps(res["selected"]), "| written", out, flush=True)
