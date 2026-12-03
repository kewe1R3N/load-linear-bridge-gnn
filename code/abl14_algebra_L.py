"""abl14: run the EXISTING algebraic audit code/eaai_algebra_L.py (scale incl. sign reversal, additivity, zero load,
single-node homogeneity, node/member permutation equivariance) on an ablated checkpoint, unchanged, with
models_loadlin_L.GNNLoadLin rebound in-process to GNNLoadLinAbl(ablate=...) so that its build("L", ckpt) constructs the
ablated network (strict state_dict load).
  python code/abl14_algebra_L.py --ablate local --L CKPT --n 5 --fe_n 1 --out pilot_L/abl14/algebra_local.csv
"""
import os, runpy, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
argv = sys.argv[1:]; i = argv.index("--ablate"); ABLATE = argv[i + 1]; del argv[i:i + 2]
import models_loadlin_L as LL  # noqa: E402
import abl14_models_L as AB  # noqa: E402
LL.GNNLoadLin = lambda *a, **kw: AB.GNNLoadLinAbl(*a, ablate=ABLATE, **kw)
sys.argv = [os.path.join(HERE, "eaai_algebra_L.py"), "--models", "L"] + argv
runpy.run_path(os.path.join(HERE, "eaai_algebra_L.py"), run_name="__main__")
