"""split15 validation: all checkpoints of a split15 run, with eaai_validate_L.py's own Evaluator and validate_ckpts
(same development validation set, state edit, env_sw_both P90 homog_all / het_all, VAL = mean, per-set summaries,
same selection rule). New file; eaai_validate_L.py is not edited (pattern of abl14_validate_L.py).
Only difference: eaai_common_L.build_model("L") is rebound in-process to build GNNLoadLinSplit(mode from
<run>/split15_meta.json). Variant "none" (meta or --variant none) builds the plain models_loadlin_L.GNNLoadLin through the
same path (cross-check of the path against a formal L run). Output: <run>/validation.json + .csv (or --out).

  python code/split15_validate_L.py --run eaai_v1/checkpoints_dev/split15_<...> [--device cpu|cuda] [--threads 4]
         [--n_graphs N] [--variant split|2branch|none] [--only PATTERN] [--out FILE.json]
"""
import argparse, glob, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--run", required=True); ap.add_argument("--device", default="cpu"); ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--n_graphs", type=int, default=None); ap.add_argument("--out", default="")
ap.add_argument("--variant", default=""); ap.add_argument("--only", default="", help="glob fragment, e.g. pct100")
A = ap.parse_args()
argv0 = sys.argv; sys.argv = [sys.argv[0]]
import eaai_common_L as EC  # noqa: E402
import eaai_validate_L as EV  # noqa: E402
import split15_models_L as SP  # noqa: E402
import models_loadlin_L as LL  # noqa: E402
sys.argv = argv0

mp = os.path.join(A.run, "split15_meta.json")
VARIANT = A.variant or json.load(open(mp))["variant"]
assert VARIANT in ("split", "2branch", "none")
_bm = EC.build_model


def build_model(model, g_moment="sqrt_rin", d=256):
    if model == "L":
        return LL.GNNLoadLin(d=d) if VARIANT == "none" else SP.GNNLoadLinSplit(d=d, mode=VARIANT)
    return _bm(model, g_moment, d)


EC.build_model = build_model
rec = json.load(open(os.path.join(A.run, "run_record.json"))); at = rec["attempts"][-1]
assert at["model"] == "L" and at.get("split15_variant", VARIANT) == VARIANT, (at.get("split15_variant"), VARIANT)
cks = sorted(glob.glob(os.path.join(A.run, f"ckpt_*{A.only}*_step*.pt" if A.only else "ckpt_*_pct*_step*.pt")), key=lambda p: EV.step_of(p)[0])
dr = os.path.join(A.run, "data_record.json")
total = json.load(open(dr))["total_steps"] if os.path.exists(dr) else None
ev = EV.Evaluator(A.device, A.threads, None, A.n_graphs); print(f"validation data loaded ({ev.load_s:.0f}s), variant={VARIANT}, {len(cks)} checkpoints", flush=True)
res = EV.validate_ckpts("L", cks, "sqrt_rin", ev, A.device, total)
res.update(run=A.run, run_status=rec.get("status"), split15_variant=VARIANT,
           split15_code_sha256={f: EC.sha256_file(os.path.join(HERE, f)) for f in ("split15_models_L.py", "split15_validate_L.py")},
           n_graphs_option=A.n_graphs)
out = A.out or os.path.join(A.run, "validation.json")
json.dump(res, open(out, "w"), indent=1)
with open(out.replace(".json", ".csv"), "w") as f:
    f.write("ckpt,step,pct,homog_all,het_all,val\n")
    for c in res["curve"]: f.write(f"{os.path.basename(c['ckpt'])},{c['step']},{c['pct']},{c['homog_all']},{c['het_all']},{c['val']}\n")
print("selected:", json.dumps(res["selected"]), "| written", out, flush=True)
