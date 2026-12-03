"""Multi-load evaluation of an NGO checkpoint (models_ngo_L.GNNGreenNGO, trained by real_ngo_L.py) on
pilot_L/multiload/test_*.pkl. Executes eval_multiload_loadlin_L.py VERBATIM except for the model construction line
(fixed anchor), so metrics, test sets and output format are identical to the LOADLIN evaluation. CPU by default.
  python code/eval_multiload_ngo_L.py MODEL.pt --out results.json [--states edit,base] [--d 256]
         [--ngo_r 64 --ngo_dt 128 --ngo_ahid 32 --ngo_psi learned --ngo_A mlp --ngo_out direct]   (as in training)
"""
import argparse, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
pp = argparse.ArgumentParser(add_help=False)
pp.add_argument("--ngo_r", type=int, default=64); pp.add_argument("--ngo_dt", type=int, default=128); pp.add_argument("--ngo_ahid", type=int, default=32)
pp.add_argument("--ngo_psi", default="learned"); pp.add_argument("--ngo_A", default="mlp"); pp.add_argument("--ngo_out", default="direct")
P, rest = pp.parse_known_args()
sys.argv = [sys.argv[0]] + rest
SRC_PATH = os.path.join(HERE, "eval_multiload_loadlin_L.py")
src = open(SRC_PATH).read()
A1 = ('import models_loadlin_L as LL; m = LL.GNNLoadLin(d=A.d, **(dict(nonlin=True, nl_norm=A.nl_norm) if A.nonlin else {})); '
      'm.load_state_dict(torch.load(A.model, map_location="cpu")); m.eval()')
assert src.count(A1) == 1, "anchor changed in eval_multiload_loadlin_L.py"
NEW = ('import models_ngo_L as NG; m = NG.GNNGreenNGO(d=A.d, r=P.ngo_r, d_t=P.ngo_dt, a_hid=P.ngo_ahid, psi=P.ngo_psi, A_mode=P.ngo_A, out=P.ngo_out); '
       'm.load_state_dict(torch.load(A.model, map_location="cpu")); m.eval()')
exec(compile(src.replace(A1, NEW), SRC_PATH, "exec"))
