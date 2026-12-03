"""abl14m validation: all checkpoints of an abl14m run, with eaai_validate_L.py's own Evaluator and validate_ckpts
(same development validation set, state edit, env_sw_both P90 homog_all / het_all, VAL = mean, per-set summaries and
case_<kind>_P90, same selection rule) -- identical to abl14_validate_L.py except that eaai_common_L.build_model("L")
is rebound in-process to GNNLoadLinAblM(ablate from <run>/abl14m_meta.json). New file; nothing existing is edited.
Output: <run>/validation.json and <run>/validation.csv only.

  python code/abl14m_validate_L.py --run eaai_v1/checkpoints_dev/abl14m_<...> [--device cpu|cuda] [--threads 4] [--n_graphs N]
"""
import argparse, glob, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--run", required=True); ap.add_argument("--device", default="cpu"); ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--n_graphs", type=int, default=None); ap.add_argument("--out", default="")
A = ap.parse_args()
argv0 = sys.argv; sys.argv = [sys.argv[0]]
import eaai_common_L as EC  # noqa: E402
import eaai_validate_L as EV  # noqa: E402
import abl14m_models_L as ABM  # noqa: E402
sys.argv = argv0

meta = json.load(open(os.path.join(A.run, "abl14m_meta.json"))); ABLATE = meta["ablate"]
assert meta["ranks"] == ABM.ranks(ABLATE), (meta["ranks"], ABM.ranks(ABLATE))
_bm = EC.build_model


def build_model(model, g_moment="sqrt_rin", d=256):
    if model == "L":
        return ABM.GNNLoadLinAblM(d=d, ablate=ABLATE)
    return _bm(model, g_moment, d)


EC.build_model = build_model
rec = json.load(open(os.path.join(A.run, "run_record.json"))); at = rec["attempts"][-1]
assert at["model"] == "L" and at.get("abl14m_ablate", ABLATE) == ABLATE
cks = sorted(glob.glob(os.path.join(A.run, "ckpt_*_pct*_step*.pt")), key=lambda p: EV.step_of(p)[0])
dr = os.path.join(A.run, "data_record.json")
total = json.load(open(dr))["total_steps"] if os.path.exists(dr) else None
ev = EV.Evaluator(A.device, A.threads, None, A.n_graphs); print(f"validation data loaded ({ev.load_s:.0f}s), ablate={ABLATE} (matched), {len(cks)} checkpoints", flush=True)
res = EV.validate_ckpts("L", cks, "sqrt_rin", ev, A.device, total)
res.update(run=A.run, run_status=rec.get("status"), abl14m_ablate=ABLATE, abl14m_variant=f"L-{ABLATE}-m", abl14m_ranks=ABM.ranks(ABLATE),
           abl14m_code_sha256={f: EC.sha256_file(os.path.join(HERE, f)) for f in ("abl14m_models_L.py", "abl14m_validate_L.py", "abl14_models_L.py")},
           n_graphs_option=A.n_graphs)
out = A.out or os.path.join(A.run, "validation.json")
json.dump(res, open(out, "w"), indent=1)
with open(out.replace(".json", ".csv"), "w") as f:
    f.write("ckpt,step,pct,homog_all,het_all,val\n")
    for c in res["curve"]: f.write(f"{os.path.basename(c['ckpt'])},{c['step']},{c['pct']},{c['homog_all']},{c['het_all']},{c['val']}\n")
print("selected:", json.dumps(res["selected"]), "| written", out, flush=True)
