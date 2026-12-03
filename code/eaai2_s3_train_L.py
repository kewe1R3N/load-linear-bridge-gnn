"""EAAI v2 batch-3 StructGNN tuning entry "S3" (new file; no existing file is edited).

Runs the UNCHANGED code/eaai2_train_L.py --model S (aligned variant: real_pub_L --model SG --variant aligned --sg_hidden 900, loss B,
AdamW wd 1e-4, cosine, clip 1.0, batch 16, same data / sampler / checkpoints / records) with baselines_pub_L.StructGNNPub rebound
in-process to eaai2_s3model_L.StructGNNS3 (as eaai2_gt_train_L.py rebinds GNNForceL). Options of this wrapper (removed before
eaai2_train_L parses):
  --s3_scale_io 0|1   per-graph load scaling of inputs and outputs (default 1; see eaai2_s3model_L)
  --s3_resid_ln 0|1   residual + LayerNorm around the shared layer (default 0)
  --device cpu        SMOKE TESTS ONLY (dev = "cuda" -> "cpu" in the training source)
'--model S3' is mapped to '--model S'; the run record gets model "S3" and s3_hp, so eaai2_s3_validate_L.py and the batch-3
post-training wrappers rebuild the variant. Writes <out>/s3_meta.json.

  python code/eaai2_s3_train_L.py --model S3 --sampler R2 --profile ds2 --seed 0 --epochs 75 --lr 0.0003 --root /home/kewei/FEA_ds2 \
         --out eaai_v2/checkpoints/S3_R2_e75_lr0.0003_sio_s0 --tag _eaai --resume --s3_scale_io 1 --s3_resid_ln 0
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
argv = sys.argv[1:]


def _pop(name, typ, default):
    if name in argv:
        i = argv.index(name); v = typ(argv[i + 1]); del argv[i:i + 2]; return v
    return default


import eaai2_s3model_L as S3M  # noqa: E402
HP = dict(S3M.S3_DEFAULT)
HP["scale_io"] = bool(_pop("--s3_scale_io", int, int(HP["scale_io"]))); HP["resid_ln"] = bool(_pop("--s3_resid_ln", int, int(HP["resid_ln"])))
DEVICE = _pop("--device", str, "cuda"); assert DEVICE in ("cuda", "cpu")
assert "--s_variant" not in argv, "S3 is the aligned variant only"
if "--model" in argv:
    i = argv.index("--model"); assert argv[i + 1] in ("S3", "S"), "eaai2_s3_train_L trains model S3 only"; argv[i + 1] = "S"
else:
    argv = ["--model", "S"] + argv

import baselines_pub_L as PUB  # noqa: E402
import eaai2_common_L as EC  # noqa: E402
import eaai2_train_L as ET  # noqa: E402

_built = {}


def _factory(hidden=900, **kw):
    assert hidden == HP["hidden"], (hidden, HP)
    m = S3M.StructGNNS3(**HP, **kw); _built["n_params"] = S3M.n_params(m)
    print(f"eaai2 S3: StructGNNS3 {HP} {_built['n_params']} parameters", flush=True)
    return m


PUB.StructGNNPub = _factory
CODE = ("eaai2_s3model_L.py", "eaai2_s3_train_L.py", "baselines_pub_L.py", "real_pub_L.py")
H = {f: EC.sha256_file(os.path.join(HERE, f)) for f in CODE}
_upd = EC.update_record


def _update_record(path, attempt):
    if attempt.get("model") in ("S", "S3"):
        attempt.update(model="S3", s3_underlying_model="S (aligned)", s3_hp=HP, s3_code_sha256=H, s3_device=DEVICE)
        if "n_params" in _built: attempt.update(s3_n_params=_built["n_params"])
    return _upd(path, attempt)


EC.update_record = _update_record
if DEVICE == "cpu":                                     # smoke tests only
    _tf = ET.Ctx.tf_force

    def _tf_cpu(self, src):
        out = _tf(self, src); assert out.count('dev = "cuda"') == 1
        return out.replace('dev = "cuda"', 'dev = "cpu"')
    ET.Ctx.tf_force = _tf_cpu

out = argv[argv.index("--out") + 1]; os.makedirs(out, exist_ok=True)
json.dump(dict(model="S3", underlying_entry="code/eaai2_train_L.py --model S (real_pub_L --model SG --variant aligned --sg_hidden 900)",
               model_class="eaai2_s3model_L.StructGNNS3", hp=HP, n_params=S3M.n_params(S3M.StructGNNS3(**HP)), device=DEVICE, argv=argv,
               code_sha256=H), open(os.path.join(out, "s3_meta.json"), "w"), indent=1)
sys.argv = [os.path.join(HERE, "eaai2_train_L.py")] + argv
ET.main()
