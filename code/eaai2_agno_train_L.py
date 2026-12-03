"""Training entry of the AGNO-derived baseline (models_agno_L; new file, written after the v2 freeze, 2026-11-26; exploratory).
Same mechanism as eaai2_k_train_L.py (not edited): models_loadlin_L.GNNLoadLin is rebound in-process to a factory returning
the AGNO-derived network, so that eaai2_train_L.py --model L builds it; data, sampler, v2 switches, loss B, optimiser (AdamW,
lr as given, cosine), batch 16, checkpoints, records and resume are those of eaai2_train_L ("protocol-aligned"). File names
keep the arm name LOADLIN of the wrapped entry; the network is NOT load-linear. Runs go to eaai_v2/checkpoints_k/ (so that
eaai2_k_validate_L.py and eaai2_k_compare_L.py, which read k_meta.json, apply unchanged).

  python code/eaai2_agno_train_L.py --agno_variant aligned|pub --model L --sampler R2 --profile ds2 --seed 0 --epochs 150 --lr 0.0003
         --root /home/kewei/FEA_ds2 --out eaai_v2/checkpoints_k/A_R2_e150_lr0.0003_s0 --tag _eaai --resume
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
argv = sys.argv[1:]
assert argv[argv.index("--model") + 1] == "L", "wraps --model L only"
i = argv.index("--agno_variant"); VAR = argv[i + 1]; del argv[i:i + 2]
out = argv[argv.index("--out") + 1]
assert "checkpoints_k" in os.path.abspath(out), "post-freeze runs read by eaai2_k_validate_L go to eaai_v2/checkpoints_k/"

import models_loadlin_L as LL  # noqa: E402
import models_agno_L as AG  # noqa: E402
import eaai2_common_L as EC  # noqa: E402
import eaai2_train_L as ET  # noqa: E402

CLS = {"aligned": AG.GNNAgno, "pub": AG.GNNAgnoPub}[VAR]; _built = {}


def _factory(*a, **kw):
    m = CLS(d=kw.get("d", 256)); _built["n_params"] = sum(p.numel() for p in m.parameters())
    print(f"{CLS.__name__}: {_built['n_params']} parameters, width {m.C}", flush=True)
    return m


LL.GNNLoadLin = _factory
CODE = ("models_agno_L.py", "models_L.py", "eaai2_agno_train_L.py")
K_HASH = {f: EC.sha256_file(os.path.join(HERE, f)) for f in CODE}
_upd = EC.update_record


def _update_record(path, attempt):
    attempt.update(k_model=CLS.__name__, k_code_sha256=K_HASH)
    if "n_params" in _built: attempt.update(k_n_params=_built["n_params"])
    return _upd(path, attempt)


EC.update_record = _update_record
os.makedirs(out, exist_ok=True)
json.dump(dict(model_class=f"models_agno_L.{CLS.__name__}", entry="code/eaai2_train_L.py --model L", argv=argv, code_sha256=K_HASH, post_freeze=True,
               source="Vo and Lee 2026, github.com/duytrungvo/AGNO commit 04d9fb1 (MIT), lib/model_graph.py class AGNO"),
          open(os.path.join(out, "k_meta.json"), "w"), indent=1)
sys.argv = [os.path.join(HERE, "eaai2_train_L.py")] + argv
ET.main()
