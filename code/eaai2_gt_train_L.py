"""EAAI v2 Graph-Transformer baseline "T" training entry (new file; no existing file is edited).

Model T = eaai2_gtmodel_L.GNNGraphTransformer (GraphGPS-style: local MPNN + global per-graph multi-head self-attention per
layer; d 216, 5 layers, 8 heads, FFN 2d; 3,682,969 parameters vs L 3,682,784). It is trained through the UNCHANGED v2 entry
code/eaai2_train_L.py --model F (real_force2_L.py --arm F0: same data, sampler R2, --aug 3 / --loadaug 1, loss B, AdamW wd 1e-4,
clip 1.0, cosine, batch 16, 10 %-step checkpoints, epochs.jsonl, resume, end-of-training evaluation) with models_L.GNNForceL
rebound in-process to a factory returning model T, exactly as eaai2_abl_train_L.py rebinds GNNLoadLin. Only the network differs
from model F.

Records: <out>/t_meta.json (hyper-parameters, parameter count, code hashes); run_record.json attempts carry model "T"
(t_underlying_model "F", t_hp, t_n_params, t_code_sha256), so eaai2_gt_validate_L.py / eaai2_posttrainx_L.py rebuild T.

  python code/eaai2_gt_train_L.py --model T --sampler R2 --profile ds2 --seed 0 --epochs 75 --lr 0.0003 \
         --root /home/kewei/FEA_ds2 --out eaai_v2/checkpoints/T_R2_e75_lr0.0003_s0 --tag _eaai --resume
Options of this wrapper (removed before eaai2_train_L parses): --t_d --t_layers --t_heads --t_ffn (defaults = T_DEFAULT);
--device cpu (SMOKE TESTS ONLY: replaces the hard-coded dev = "cuda" of the training source by "cpu").
'--model T' is accepted and mapped to '--model F'; any other --model is refused.
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
argv = sys.argv[1:]


def _pop(name, typ, default):
    if name in argv:
        i = argv.index(name); v = typ(argv[i + 1]); del argv[i:i + 2]; return v
    return default


import eaai2_gtmodel_L as GT  # noqa: E402
HP = dict(GT.T_DEFAULT)
HP["d"] = _pop("--t_d", int, HP["d"]); HP["n_layers"] = _pop("--t_layers", int, HP["n_layers"])
HP["heads"] = _pop("--t_heads", int, HP["heads"]); HP["ffn_mult"] = _pop("--t_ffn", int, HP["ffn_mult"])
DEVICE = _pop("--device", str, "cuda"); assert DEVICE in ("cuda", "cpu")
if "--model" in argv:
    i = argv.index("--model"); assert argv[i + 1] in ("T", "F"), "eaai2_gt_train_L trains model T only"; argv[i + 1] = "F"
else:
    argv = ["--model", "F"] + argv

import models_L as ML  # noqa: E402
import eaai2_common_L as EC  # noqa: E402
import eaai2_train_L as ET  # noqa: E402

_built = {}
_orig_cls = ML.GNNForceL


def _factory(*a, **kw):
    m = GT.GNNGraphTransformer(**HP)
    _built["n_params"] = GT.n_params(m)
    print(f"eaai2 T: GNNGraphTransformer {HP} {_built['n_params']} parameters (call kw {kw} ignored)", flush=True)
    return m


ML.GNNForceL = _factory
CODE = ("eaai2_gtmodel_L.py", "eaai2_gt_train_L.py", "models_L.py")
T_HASH = {f: EC.sha256_file(os.path.join(HERE, f)) for f in CODE}
_upd = EC.update_record


def _update_record(path, attempt):
    if attempt.get("model") in ("F", "T"):
        attempt.update(model="T", t_underlying_model="F", t_hp=HP, t_code_sha256=T_HASH, t_device=DEVICE)
        if "n_params" in _built: attempt.update(t_n_params=_built["n_params"])
    return _upd(path, attempt)


EC.update_record = _update_record

if DEVICE == "cpu":                                     # smoke tests only
    _tf = ET.Ctx.tf_force

    def _tf_cpu(self, src):
        out = _tf(self, src)
        assert out.count('dev = "cuda"') == 1
        return out.replace('dev = "cuda"', 'dev = "cpu"')
    ET.Ctx.tf_force = _tf_cpu

out = argv[argv.index("--out") + 1]; os.makedirs(out, exist_ok=True)
json.dump(dict(model="T", underlying_entry="code/eaai2_train_L.py --model F (real_force2_L.py --arm F0)",
               model_class="eaai2_gtmodel_L.GNNGraphTransformer", hp=HP, n_params=GT.n_params(GT.GNNGraphTransformer(**HP)),
               device=DEVICE, argv=argv, code_sha256=T_HASH), open(os.path.join(out, "t_meta.json"), "w"), indent=1)
sys.argv = [os.path.join(HERE, "eaai2_train_L.py")] + argv
ET.main()
