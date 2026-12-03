"""Training entry of the stiffness-gated load-linear model GNNLoadLinK (new file, written after the v2 freeze; exploratory).
Same mechanism as eaai2_abl_train_L.py (not edited): models_loadlin_L.GNNLoadLin is rebound in-process to a factory returning
models_loadlin_K_L.GNNLoadLinK, so that eaai2_train_L.py --model L builds the new network; data, sampler, v2 switches, loss,
optimiser, schedule, checkpoints, records and resume are those of eaai2_train_L. Output directories must be outside
eaai_v2/checkpoints/ (frozen run list): use eaai_v2/checkpoints_k/.

  python code/eaai2_k_train_L.py --model L --sampler R2 --profile ds2 --seed 0 --epochs 75 --lr 0.0003 --root /home/kewei/FEA_ds2
         --out eaai_v2/checkpoints_k/LK_R2_e75_lr0.0003_s0 --tag _eaai --resume
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
argv = sys.argv[1:]
assert argv[argv.index("--model") + 1] == "L", "wraps --model L only"
out = argv[argv.index("--out") + 1]
assert "checkpoints_k" in os.path.abspath(out), "GNNLoadLinK runs go to eaai_v2/checkpoints_k/"

import models_loadlin_L as LL  # noqa: E402
import models_loadlin_K_L as LK  # noqa: E402
import eaai2_common_L as EC  # noqa: E402
import eaai2_train_L as ET  # noqa: E402

_built = {}


def _factory(*a, **kw):
    m = LK.GNNLoadLinK(*a, **kw); _built["n_params"] = sum(p.numel() for p in m.parameters())
    print(f"GNNLoadLinK: {_built['n_params']} parameters, c_dof {m.c}, kw {kw}", flush=True)
    return m


LL.GNNLoadLin = _factory
CODE = ("models_loadlin_K_L.py", "models_loadlin_L.py", "eaai2_k_train_L.py")
K_HASH = {f: EC.sha256_file(os.path.join(HERE, f)) for f in CODE}
_upd = EC.update_record


def _update_record(path, attempt):
    attempt.update(k_model="GNNLoadLinK", k_code_sha256=K_HASH)
    if "n_params" in _built: attempt.update(k_n_params=_built["n_params"])
    return _upd(path, attempt)


EC.update_record = _update_record
os.makedirs(out, exist_ok=True)
json.dump(dict(model_class="models_loadlin_K_L.GNNLoadLinK", entry="code/eaai2_train_L.py --model L", argv=argv, code_sha256=K_HASH, post_freeze=True),
          open(os.path.join(out, "k_meta.json"), "w"), indent=1)
sys.argv = [os.path.join(HERE, "eaai2_train_L.py")] + argv
ET.main()
