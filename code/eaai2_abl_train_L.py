"""EAAI v2 ablation training entry (new file): the abl14 / abl14m propagation ablations of GNNLoadLin through the v2 entry
code/eaai2_train_L.py --model L (same mechanism as abl14_train_L.py / abl14m_train_L.py, which are NOT edited):
models_loadlin_L.GNNLoadLin is rebound in-process to a factory returning
  --matched 1 (default, = abl14m): abl14m_models_L.GNNLoadLinAblM(ablate)   capacity-matched (3,682,784 parameters = L)
  --matched 0 (= abl14)          : abl14_models_L.GNNLoadLinAbl(ablate)     path removed, fewer parameters
so that real_loadlin_L.py's model line builds the ablated network; everything else is eaai2_train_L (data, sampler, v2
switches, loss, optimiser, schedule, checkpoints, records, resume, --hashcheck / --datahash_only).

  python code/eaai2_abl_train_L.py --ablate {local,global} [--matched 1] --model L --sampler R2 --profile ds2 --seed 0 --epochs 75
         --lr 0.0003 --root /home/kewei/FEA_ds2 --out eaai_v2/checkpoints/ablm_local_R2_e75_lr0.0003_s0 --tag _eaai --resume
Writes <out>/abl_meta.json (ablate, matched, ranks, model class); run-record attempts get abl_ablate / abl_matched / abl_n_params.
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
argv = sys.argv[1:]
assert "--ablate" in argv, "--ablate {local,global} required"
i = argv.index("--ablate"); ABLATE = argv[i + 1]; del argv[i:i + 2]
MATCHED = 1
if "--matched" in argv:
    i = argv.index("--matched"); MATCHED = int(argv[i + 1]); del argv[i:i + 2]
assert ABLATE in ("local", "global") and MATCHED in (0, 1)
assert argv[argv.index("--model") + 1] == "L", "the ablations wrap --model L only"

import models_loadlin_L as LL  # noqa: E402
import abl14_models_L as AB  # noqa: E402
import abl14m_models_L as ABM  # noqa: E402
import eaai2_common_L as EC  # noqa: E402
import eaai2_train_L as ET  # noqa: E402

_built = {}


def _factory(*a, **kw):
    m = ABM.GNNLoadLinAblM(*a, ablate=ABLATE, **kw) if MATCHED else AB.GNNLoadLinAbl(*a, ablate=ABLATE, **kw)
    _built["n_params"] = sum(p.numel() for p in m.parameters()); _built["ranks"] = getattr(m, "ranks", None)
    print(f"eaai2 ablation: {type(m).__name__}(ablate={ABLATE!r}) ranks {_built['ranks']} {_built['n_params']} parameters, kw {kw}", flush=True)
    return m


LL.GNNLoadLin = _factory
CODE = ("abl14m_models_L.py", "abl14_models_L.py", "models_loadlin_L.py", "eaai2_abl_train_L.py")
ABL_HASH = {f: EC.sha256_file(os.path.join(HERE, f)) for f in CODE}
_upd = EC.update_record


def _update_record(path, attempt):
    attempt.update(abl_ablate=ABLATE, abl_matched=MATCHED, abl_code_sha256=ABL_HASH)
    if "n_params" in _built: attempt.update(abl_n_params=_built["n_params"], abl_ranks=_built["ranks"])
    return _upd(path, attempt)


EC.update_record = _update_record
out = argv[argv.index("--out") + 1]; os.makedirs(out, exist_ok=True)
json.dump(dict(ablate=ABLATE, matched=MATCHED, variant=f"L-{ABLATE}" + ("-m" if MATCHED else ""), ranks=ABM.ranks(ABLATE) if MATCHED else None,
               model_class="abl14m_models_L.GNNLoadLinAblM" if MATCHED else "abl14_models_L.GNNLoadLinAbl",
               entry="code/eaai2_train_L.py --model L", argv=argv, code_sha256=ABL_HASH), open(os.path.join(out, "abl_meta.json"), "w"), indent=1)
sys.argv = [os.path.join(HERE, "eaai2_train_L.py")] + argv
ET.main()
