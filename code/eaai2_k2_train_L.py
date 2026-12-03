"""Training entry of the two controls GNNLoadLinP ("L + mechanics filter") and GNNLoadLinA ("L + coupling feature + augmentation").
New file, written after the v2 freeze; exploratory. Mechanism of eaai2_abl_train_L.py / eaai2_k_train_L.py (neither edited):
models_loadlin_L.GNNLoadLin is rebound in-process to a factory, eaai2_train_L.py --model L does the rest unchanged.

  python code/eaai2_k2_train_L.py --variant {P,A} --model L --sampler R2 --profile ds2 --seed 0 --epochs 75 --lr 0.0003
         --root /home/kewei/FEA_ds2 --out eaai_v2/checkpoints_k/L{P,A}_R2_e75_lr0.0003_s0 --tag _eaai --resume
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
argv = sys.argv[1:]
i = argv.index("--variant"); VAR = argv[i + 1]; del argv[i:i + 2]
assert VAR in ("P", "A") and argv[argv.index("--model") + 1] == "L"
out = argv[argv.index("--out") + 1]
assert "checkpoints_k" in os.path.abspath(out), "runs go to eaai_v2/checkpoints_k/"

import models_loadlin_L as LL  # noqa: E402
import models_loadlin_PA_L as PA  # noqa: E402
import eaai2_common_L as EC  # noqa: E402
import eaai2_train_L as ET  # noqa: E402

CLS = {"P": PA.GNNLoadLinP, "A": PA.GNNLoadLinA}[VAR]; _built = {}


def _factory(*a, **kw):
    m = CLS(*a, **kw); _built["n_params"] = sum(p.numel() for p in m.parameters())
    print(f"{CLS.__name__}: {_built['n_params']} parameters, kw {kw}", flush=True)
    return m


LL.GNNLoadLin = _factory
CODE = ("models_loadlin_PA_L.py", "models_loadlin_K_L.py", "models_loadlin_L.py", "eaai2_k2_train_L.py")
K_HASH = {f: EC.sha256_file(os.path.join(HERE, f)) for f in CODE}
_upd = EC.update_record


def _update_record(path, attempt):
    attempt.update(k_model=CLS.__name__, k_code_sha256=K_HASH)
    if "n_params" in _built: attempt.update(k_n_params=_built["n_params"])
    return _upd(path, attempt)


EC.update_record = _update_record
os.makedirs(out, exist_ok=True)
json.dump(dict(model_class=f"models_loadlin_PA_L.{CLS.__name__}", variant=VAR, entry="code/eaai2_train_L.py --model L", argv=argv, code_sha256=K_HASH, post_freeze=True),
          open(os.path.join(out, "k_meta.json"), "w"), indent=1)
sys.argv = [os.path.join(HERE, "eaai2_train_L.py")] + argv
ET.main()
