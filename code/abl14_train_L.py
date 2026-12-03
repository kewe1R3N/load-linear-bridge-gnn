"""abl14 training entry: L-local / L-global propagation ablations of GNNLoadLin, trained from scratch through the
UNCHANGED formal entry code/eaai_train_L.py --model L (same data, sampler, seed streams, loss, optimiser, schedule,
checkpoints, records, resume). New file; no existing file is edited.

  python code/abl14_train_L.py --ablate {local,global,none} [all eaai_train_L.py options, e.g.
         --model L --sampler R1 --seed 0 --epochs 75 --lr 0.0003 --root /home/kewei/FEA --out eaai_v1/checkpoints_dev/abl14_local_... --resume]

Mechanism (in-process only): models_loadlin_L.GNNLoadLin is rebound to a factory returning
abl14_models_L.GNNLoadLinAbl(ablate=...) before eaai_train_L.main() runs; real_loadlin_L.py's patched model line
`LL.GNNLoadLin(d=a.d, c=.., K=.., R=.., d_t=..)` therefore builds the ablated network. Everything else is eaai_train_L.
The run record gets two extra fields per attempt (abl14_ablate, abl14_code_sha256); <out>/abl14_meta.json is written.
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
argv = sys.argv[1:]
assert "--ablate" in argv, "--ablate {local,global,none} required"
i = argv.index("--ablate"); ABLATE = argv[i + 1]; del argv[i:i + 2]
assert ABLATE in ("local", "global", "none")
assert argv[argv.index("--model") + 1] == "L", "abl14 wraps --model L only"

import models_loadlin_L as LL  # noqa: E402
import abl14_models_L as AB  # noqa: E402
import eaai_common_L as EC  # noqa: E402
import eaai_train_L as ET  # noqa: E402

_built = {}


def _factory(*a, **kw):
    m = AB.GNNLoadLinAbl(*a, ablate=ABLATE, **kw)
    _built["n_params"] = sum(p.numel() for p in m.parameters()); _built["kw"] = kw
    print(f"abl14: GNNLoadLinAbl(ablate={ABLATE!r}) {_built['n_params']} parameters, kw {kw}", flush=True)
    return m


LL.GNNLoadLin = _factory
ABL_HASH = {f: EC.sha256_file(os.path.join(HERE, f)) for f in ("abl14_models_L.py", "abl14_train_L.py")}
_upd = EC.update_record


def _update_record(path, attempt):
    attempt["abl14_ablate"] = ABLATE; attempt["abl14_code_sha256"] = ABL_HASH
    if "n_params" in _built: attempt["abl14_n_params"] = _built["n_params"]
    return _upd(path, attempt)


EC.update_record = _update_record
out = argv[argv.index("--out") + 1]; os.makedirs(out, exist_ok=True)
json.dump(dict(ablate=ABLATE, model_class="abl14_models_L.GNNLoadLinAbl", entry="code/eaai_train_L.py --model L (unchanged)",
               argv=argv, code_sha256=ABL_HASH), open(os.path.join(out, "abl14_meta.json"), "w"), indent=1)
sys.argv = [os.path.join(HERE, "eaai_train_L.py")] + argv
ET.main()
