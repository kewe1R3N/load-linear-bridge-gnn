"""split15: run the EXISTING algebraic audit code/eaai_algebra_L.py (scale incl. sign reversal, additivity, zero load,
single-node homogeneity, node/member permutation equivariance) on a split15 model, unchanged, with
models_loadlin_L.GNNLoadLin rebound in-process to GNNLoadLinSplit(mode=...) so that its build("L", ckpt) constructs the
split network (strict state_dict load). Pattern of abl14_algebra_L.py.
  python code/split15_algebra_L.py --variant split --L CKPT --n 5 --fe_n 1 --out pilot_L/split15/algebra_split.csv
"""
import os, runpy, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
argv = sys.argv[1:]; i = argv.index("--variant"); VARIANT = argv[i + 1]; del argv[i:i + 2]
import models_loadlin_L as LL  # noqa: E402
import split15_models_L as SP  # noqa: E402
LL.GNNLoadLin = lambda *a, **kw: SP.GNNLoadLinSplit(*a, mode=VARIANT, **kw)
sys.argv = [os.path.join(HERE, "eaai_algebra_L.py"), "--models", "L"] + argv
runpy.run_path(os.path.join(HERE, "eaai_algebra_L.py"), run_name="__main__")
