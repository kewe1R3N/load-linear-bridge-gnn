"""abl14m training entry: capacity-matched L-local-m / L-global-m (abl14m_models_L.GNNLoadLinAblM) trained from scratch
through the UNCHANGED formal entry code/eaai_train_L.py --model L (same data, sampler, seed streams, loss, optimiser,
schedule, checkpoints, records, resume). New file; no existing file is edited. Same mechanism as abl14_train_L.py.

  python code/abl14m_train_L.py --ablate {local,global} --model L --sampler R1 --seed 0 --epochs 75 --lr 0.0003
         --root /home/kewei/FEA --out eaai_v1/checkpoints_dev/abl14m_L<ab>_R1_e75_lr0.0003_s0 --tag _eaai --resume

models_loadlin_L.GNNLoadLin is rebound in-process to a factory returning GNNLoadLinAblM(ablate=...), so that
real_loadlin_L.py's model line builds the matched network. Run record gets abl14m_ablate / abl14m_ranks /
abl14m_code_sha256 / abl14m_n_params per attempt; <out>/abl14m_meta.json is written.
Check mode --datahash_only: the exact training path (model built, cuda data preparation, data_record.json with the
training-data SHA-256) and stop before the optimiser (the attempt is recorded as failed with error _DataOnly; use a
throw-away --out). eaai_train_L's own --hashcheck runs on CPU and gives a different (CPU) hash, so it cannot be
compared with the training-data SHA of the reference run.
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
argv = sys.argv[1:]
assert "--ablate" in argv, "--ablate {local,global} required"
i = argv.index("--ablate"); ABLATE = argv[i + 1]; del argv[i:i + 2]
assert ABLATE in ("local", "global")
DATAHASH_ONLY = "--datahash_only" in argv           # check mode: training (cuda) data path up to data_record.json, then stop
if DATAHASH_ONLY: argv.remove("--datahash_only")
assert argv[argv.index("--model") + 1] == "L", "abl14m wraps --model L only"

import models_loadlin_L as LL  # noqa: E402
import abl14m_models_L as ABM  # noqa: E402
import eaai_common_L as EC  # noqa: E402
import eaai_train_L as ET  # noqa: E402

_built = {}


def _factory(*a, **kw):
    m = ABM.GNNLoadLinAblM(*a, ablate=ABLATE, **kw)
    _built["n_params"] = sum(p.numel() for p in m.parameters()); _built["kw"] = kw; _built["ranks"] = m.ranks
    print(f"abl14m: GNNLoadLinAblM(ablate={ABLATE!r}) ranks {m.ranks} {_built['n_params']} parameters, kw {kw}", flush=True)
    return m


LL.GNNLoadLin = _factory
CODE = ("abl14m_models_L.py", "abl14m_train_L.py", "abl14_models_L.py", "models_loadlin_L.py")
ABL_HASH = {f: EC.sha256_file(os.path.join(HERE, f)) for f in CODE}
_upd = EC.update_record


def _update_record(path, attempt):
    attempt["abl14m_ablate"] = ABLATE; attempt["abl14m_code_sha256"] = ABL_HASH
    if "n_params" in _built: attempt["abl14m_n_params"] = _built["n_params"]; attempt["abl14m_ranks"] = _built["ranks"]
    return _upd(path, attempt)


EC.update_record = _update_record
out = argv[argv.index("--out") + 1]; os.makedirs(out, exist_ok=True)
json.dump(dict(ablate=ABLATE, variant=f"L-{ABLATE}-m", ranks=ABM.ranks(ABLATE), model_class="abl14m_models_L.GNNLoadLinAblM",
               entry="code/eaai_train_L.py --model L (unchanged)", argv=argv, code_sha256=ABL_HASH),
          open(os.path.join(out, "abl14m_meta.json"), "w"), indent=1)
sys.argv = [os.path.join(HERE, "eaai_train_L.py")] + argv
if not DATAHASH_ONLY:
    ET.main()
else:
    _ad = ET.Ctx.after_data

    class _DataOnly(Exception):
        pass

    def _after_data(self, g):
        _ad(self, g)
        raise _DataOnly(self.data["train_tensor_sha256"])
    ET.Ctx.after_data = _after_data
    try:
        ET.main()
    except _DataOnly as ex:
        print(f"abl14m datahash_only: stopped after data preparation (no optimiser step), data sha256 {ex}", flush=True)
