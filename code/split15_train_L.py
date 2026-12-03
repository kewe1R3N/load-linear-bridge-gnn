"""split15 training entry: L-split / L-2branch (split15_models_L.GNNLoadLinSplit) trained from scratch through the
UNCHANGED formal entry code/eaai_train_L.py --model L (same data, sampler, seed streams, loss, optimiser, schedule,
checkpoints, records, resume). New file; no existing file is edited. Pattern of abl14_train_L.py.

  python code/split15_train_L.py --variant {split,2branch} [all eaai_train_L.py options, e.g.
         --model L --sampler R1 --seed 0 --epochs 75 --lr 0.0003 --root /home/kewei/FEA --out eaai_v1/checkpoints_dev/split15_... --resume]

Mechanism (in-process only): models_loadlin_L.GNNLoadLin is rebound to a factory returning
split15_models_L.GNNLoadLinSplit(mode=variant) before eaai_train_L.main() runs; real_loadlin_L.py's patched model line
`LL.GNNLoadLin(d=a.d, c=.., K=.., R=.., d_t=..)` therefore builds the split network. Everything else is eaai_train_L.
The run record gets extra fields per attempt (split15_variant, split15_code_sha256, split15_n_params);
<out>/split15_meta.json is written.
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
argv = sys.argv[1:]
assert "--variant" in argv, "--variant {split,2branch} required"
i = argv.index("--variant"); VARIANT = argv[i + 1]; del argv[i:i + 2]
assert VARIANT in ("split", "2branch")
assert argv[argv.index("--model") + 1] == "L", "split15 wraps --model L only"

import models_loadlin_L as LL  # noqa: E402
import split15_models_L as SP  # noqa: E402
import eaai_common_L as EC  # noqa: E402
import eaai_train_L as ET  # noqa: E402

_built = {}


def _factory(*a, **kw):
    m = SP.GNNLoadLinSplit(*a, mode=VARIANT, **kw)
    _built["n_params"] = sum(p.numel() for p in m.parameters()); _built["kw"] = kw
    print(f"split15: GNNLoadLinSplit(mode={VARIANT!r}) {_built['n_params']} parameters, kw {kw}", flush=True)
    return m


LL.GNNLoadLin = _factory
SP_HASH = {f: EC.sha256_file(os.path.join(HERE, f)) for f in ("split15_models_L.py", "split15_train_L.py")}
_upd = EC.update_record


def _update_record(path, attempt):
    attempt["split15_variant"] = VARIANT; attempt["split15_code_sha256"] = SP_HASH
    if "n_params" in _built: attempt["split15_n_params"] = _built["n_params"]
    return _upd(path, attempt)


EC.update_record = _update_record
out = argv[argv.index("--out") + 1]; os.makedirs(out, exist_ok=True)
json.dump(dict(variant=VARIANT, model_class="split15_models_L.GNNLoadLinSplit", entry="code/eaai_train_L.py --model L (unchanged)",
               argv=argv, code_sha256=SP_HASH), open(os.path.join(out, "split15_meta.json"), "w"), indent=1)
sys.argv = [os.path.join(HERE, "eaai_train_L.py")] + argv
ET.main()
