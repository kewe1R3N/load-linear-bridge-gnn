"""EAAI v2 displacement-supervised StructGNN control "SD" training entry (new file; no existing file is edited).

Runs the UNCHANGED v2 entry code/eaai2_train_L.py --model S --s_variant native (real_pub_L.py --model SG --variant native: same
data, sampler R2, --aug 3 / --loadaug 1, displacement labels of every sampled load, 10 %-step checkpoints, epochs.jsonl, resume,
end-of-training evaluation) with three in-process rebindings (as eaai2_abl_train_L.py rebinds GNNLoadLin):
  baselines_pub_L.StructGNNPub  -> eaai2_sgdisp_L.StructGNNDisp(hidden --sd_hidden, default 948; 3,680,590 parameters)
  baselines_pub_L.sg_native_loss -> eaai2_sgdisp_L.sd_loss (L1 on normalised 6-DOF nodal displacements only)
  eaai_sg_L.remove_zrot          -> skipped when the rigid z-rotation is not admissible (all ds2 structures; K non-singular)
Optimiser = real_pub_L's native one (Adam, constant lr, no clipping): lr = --pub_lr (default 5e-5, published); NOTE that the
--lr of eaai2_train_L is recorded but NOT used by the native optimiser.
Records: <out>/sd_meta.json; run_record attempts carry model "SD" (sd_underlying "S native", sd_hidden, sd_pub_lr).

  python code/eaai2_sgdisp_train_L.py --sampler R2 --profile ds2 --seed 0 --epochs 75 --lr 0.0003 --root /home/kewei/FEA_ds2 \
         --out eaai_v2/checkpoints/SD_R2_e75_lr0.0003_s0 --tag _eaai --resume [--pub_lr 5e-5] [--sd_hidden 948] [--device cpu]
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
argv = sys.argv[1:]


def _pop(name, typ, default):
    if name in argv:
        i = argv.index(name); v = typ(argv[i + 1]); del argv[i:i + 2]; return v
    return default


import eaai2_sgdisp_L as SD  # noqa: E402
HID = _pop("--sd_hidden", int, SD.SD_HIDDEN); PUB_LR = _pop("--pub_lr", float, 5e-5); DEVICE = _pop("--device", str, "cuda")
assert DEVICE in ("cuda", "cpu")
for flag in ("--model", "--s_variant"):
    if flag in argv:
        i = argv.index(flag); del argv[i:i + 2]
argv = ["--model", "S", "--s_variant", "native"] + argv

import baselines_pub_L as PUB  # noqa: E402
import eaai_sg_L as SGZ  # noqa: E402
import eaai2_common_L as EC  # noqa: E402
import eaai2_train_L as ET  # noqa: E402

_built = {}


def _factory(*a, **kw):
    m = SD.StructGNNDisp(hidden=HID); _built["n_params"] = PUB.n_params(m)
    print(f"eaai2 SD: StructGNNDisp(hidden={HID}) {_built['n_params']} parameters (call kw {kw} ignored); pub_lr {PUB_LR}", flush=True)
    return m


PUB.StructGNNPub = _factory
PUB.sg_native_loss = SD.sd_loss
SGZ.remove_zrot = SD.remove_zrot_safe(SGZ.remove_zrot)
_sa = ET.script_argv


def _script_argv(A):
    sp, av = _sa(A)
    return sp, av + ["--pub_lr", repr(PUB_LR)]


ET.script_argv = _script_argv
CODE = ("eaai2_sgdisp_L.py", "eaai2_sgdisp_train_L.py", "baselines_pub_L.py", "real_pub_L.py", "eaai_sg_L.py")
SD_HASH = {f: EC.sha256_file(os.path.join(HERE, f)) for f in CODE}
_upd = EC.update_record


def _update_record(path, attempt):
    if attempt.get("model") in ("S", "SD"):
        attempt.update(model="SD", sd_underlying="S native (real_pub_L --model SG --variant native)", sd_hidden=HID, sd_pub_lr=PUB_LR,
                       sd_code_sha256=SD_HASH, sd_device=DEVICE, lr_note="--lr not used by the native optimiser; Adam lr = sd_pub_lr")
        if "n_params" in _built: attempt.update(sd_n_params=_built["n_params"])
    return _upd(path, attempt)


EC.update_record = _update_record
if DEVICE == "cpu":                                     # smoke tests only
    _tf = ET.Ctx.tf_force

    def _tf_cpu(self, src):
        out = _tf(self, src); assert out.count('dev = "cuda"') == 1
        return out.replace('dev = "cuda"', 'dev = "cpu"')
    ET.Ctx.tf_force = _tf_cpu

out = argv[argv.index("--out") + 1]; os.makedirs(out, exist_ok=True)
json.dump(dict(model="SD", underlying_entry="code/eaai2_train_L.py --model S --s_variant native", model_class="eaai2_sgdisp_L.StructGNNDisp",
               hidden=HID, n_params=PUB.n_params(SD.StructGNNDisp(hidden=HID)), pub_lr=PUB_LR, device=DEVICE, argv=argv, code_sha256=SD_HASH),
          open(os.path.join(out, "sd_meta.json"), "w"), indent=1)
sys.argv = [os.path.join(HERE, "eaai2_train_L.py")] + argv
ET.main()
