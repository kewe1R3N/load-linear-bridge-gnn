"""EAAI v2 StructGNN-native (S native) training entry that runs on ds2 (new file; no existing file is edited).

code/eaai2_train_L.py --model S --s_variant native fails on every ds2 structure: the native path removes the rigid rotation
about the vertical axis from each displacement label (eaai_sg_L.remove_zrot), and eaai_sg_L.zrot_mode ASSERTS that this mode
is admissible; ds2 supports restrain it (K non-singular, null-space dimension 0), so the assertion fires at the first
displacement solve. This wrapper rebinds eaai_sg_L.remove_zrot in-process to skip the projection when the mode is not admissible
(eaai2_sgdisp_L.remove_zrot_safe; then u is already unique) and otherwise runs eaai2_train_L.py --model S --s_variant native
unchanged (StructGNNPub h 900, published L1 end-force + translation loss, Adam lr 5e-5 constant, no clipping, batch 16;
the --lr argument is recorded but NOT used by the native optimiser). On v1 data (admissible mode) nothing changes.
Run records: model "S", s_variant "native" (in underlying argv), s_native_zrot "skip if not admissible".
Validation: code/eaai2_validate_L.py --run <out> (build_model('S') = StructGNNPub(hidden 900), same as aligned).

  python code/eaai2_snative_train_L.py --sampler R2 --profile ds2 --seed 0 --epochs 75 --lr 0.0003 --root /home/kewei/FEA_ds2 \
         --out eaai_v2/checkpoints/S_R2_e75_lr0.0003_native_s0 --tag _eaai --resume [--device cpu (smoke only)]
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
argv = sys.argv[1:]
DEVICE = "cuda"
if "--device" in argv:
    i = argv.index("--device"); DEVICE = argv[i + 1]; del argv[i:i + 2]
for flag in ("--model", "--s_variant"):
    if flag in argv:
        i = argv.index(flag); del argv[i:i + 2]
argv = ["--model", "S", "--s_variant", "native"] + argv

import eaai_sg_L as SGZ  # noqa: E402
import eaai2_sgdisp_L as SD  # noqa: E402
import eaai2_common_L as EC  # noqa: E402
import eaai2_train_L as ET  # noqa: E402

SGZ.remove_zrot = SD.remove_zrot_safe(SGZ.remove_zrot)
_upd = EC.update_record
H = {f: EC.sha256_file(os.path.join(HERE, f)) for f in ("eaai2_snative_train_L.py", "eaai2_sgdisp_L.py", "eaai_sg_L.py")}


def _update_record(path, attempt):
    attempt.update(s_native_zrot="eaai_sg_L.remove_zrot skipped where the z-rotation is not admissible (ds2)", s_native_code_sha256=H,
                   lr_note="--lr not used by the native optimiser (Adam 5e-5, real_pub_L)", s_native_device=DEVICE)
    return _upd(path, attempt)


EC.update_record = _update_record
if DEVICE == "cpu":                                     # smoke tests only
    _tf = ET.Ctx.tf_force

    def _tf_cpu(self, src):
        out = _tf(self, src); assert out.count('dev = "cuda"') == 1
        return out.replace('dev = "cuda"', 'dev = "cpu"')
    ET.Ctx.tf_force = _tf_cpu
sys.argv = [os.path.join(HERE, "eaai2_train_L.py")] + argv
ET.main()
