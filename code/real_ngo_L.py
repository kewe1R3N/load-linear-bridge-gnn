"""Arm NGO (Neural Green's Operator baseline): real_force_L.py's pipeline (data, --aug / --loadaug, loss B, optimiser,
schedule, evaluation, output format) executed VERBATIM with one textual change at a fixed anchor, exactly as
real_loadlin_L.py does: the model line
    m = L.GNNForceL(d=a.d, global_mode="vnode").to(dev)
is replaced by models_ngo_L.GNNGreenNGO (prediction exactly linear in the nodal loads, global finite-rank Green's
operator q = Phi(G) A(G) Psi(G)^T f). real_force_L.py is not edited. parse_args -> parse_known_args for the --ngo_* options.
The shared part runs as --arm F0 (no projection, FE labels); a.arm is then set to "NGO" (model_NGO*.pt / real_NGO*.json).

  python code/real_ngo_L.py --arm NGO --out DIR [all real_force_L options]
         [--ngo_r 64 --ngo_dt 128 --ngo_ahid 32 --ngo_psi learned|spline --ngo_A mlp|none --ngo_out direct|disp]
"""
import argparse, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

pp = argparse.ArgumentParser(add_help=False)
pp.add_argument("--ngo_r", type=int, default=64, help="operator rank (trial / test functions per graph)")
pp.add_argument("--ngo_dt", type=int, default=128, help="trunk width feeding the basis heads")
pp.add_argument("--ngo_ahid", type=int, default=32, help="bottleneck width of the system net producing A(G)")
pp.add_argument("--ngo_psi", default="learned", choices=("learned", "spline"))
pp.add_argument("--ngo_A", default="mlp", choices=("mlp", "none"))
pp.add_argument("--ngo_out", default="direct", choices=("direct", "disp"))
P, _ = pp.parse_known_args()
ARM = "NGO"
argv = sys.argv[1:]
if "--arm" in argv:
    i = argv.index("--arm")
    if argv[i + 1] != ARM:
        sys.exit("real_ngo_L.py: --arm must be NGO")
    del argv[i:i + 2]
sys.argv = [sys.argv[0]] + argv + ["--arm", "F0"]

SRC_PATH = os.path.join(HERE, "real_force_L.py")
src = open(SRC_PATH).read()
A1 = 'm = L.GNNForceL(d=a.d, global_mode="vnode").to(dev)'
AP = "a = ap.parse_args()"
assert src.count(A1) == 1 and src.count(AP) == 1, "anchors changed in real_force_L.py"
NEW = ("import models_ngo_L as NG\n"
       "m = NG.GNNGreenNGO(d=a.d, r=P.ngo_r, d_t=P.ngo_dt, a_hid=P.ngo_ahid, psi=P.ngo_psi, A_mode=P.ngo_A, out=P.ngo_out).to(dev); a.arm = 'NGO'\n"
       "print(f'NGO: {sum(p.numel() for p in m.parameters())} parameters (r {P.ngo_r}, d_t {P.ngo_dt}, a_hid {P.ngo_ahid}, psi {P.ngo_psi}, A {P.ngo_A}, out {P.ngo_out})', flush=True)")
src = src.replace(AP, "a, _unknown = ap.parse_known_args()").replace(A1, NEW)
exec(compile(src, SRC_PATH, "exec"))
