"""Arm LOADLIN: real_force_L.py's pipeline (data, --aug / --loadaug, loss B, optimiser, schedule, evaluation, output
format) executed VERBATIM with one textual change at a fixed anchor: the model line
    m = L.GNNForceL(d=a.d, global_mode="vnode").to(dev)
is replaced by models_loadlin_L.GNNLoadLin (prediction exactly linear in the nodal loads). real_force_L.py is not edited.
Also parse_args -> parse_known_args so that the --ll_* options below pass. The shared part runs as --arm F0 (no
projection, FE labels); a.arm is then set to "LOADLIN" (file names model_LOADLIN*.pt / real_LOADLIN*.json, output lines).

  python code/real_loadlin_L.py --arm LOADLIN --out DIR [all real_force_L options] [--ll_c 32 --ll_K 8 --ll_R 8 --ll_dt 128]
         [--ll_init_struct F0_CKPT]   (optional: copy the structure-stream weights of a trained F0 model, strict=False)
         [--ll_nonlin 1 [--ll_nl_norm rms]]  ablation "nonlinear twin" (GNNLoadLin(nonlin=True)): gelu + biases on the load
                                      state after the lift and every round; arm name LOADNL (model_LOADNL*.pt, real_LOADNL*.json).
                                      --arm LOADLIN or --arm LOADNL are both accepted with --ll_nonlin 1.
"""
import argparse, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

pp = argparse.ArgumentParser(add_help=False)
pp.add_argument("--ll_c", type=int, default=32, help="load-stream channels")
pp.add_argument("--ll_K", type=int, default=8, help="linear message-passing rounds")
pp.add_argument("--ll_R", type=int, default=8, help="basis matrices per mixing map")
pp.add_argument("--ll_dt", type=int, default=128, help="structure trunk width feeding the hypernetworks")
pp.add_argument("--ll_init_struct", default="", help="F0 checkpoint: load node_enc/edge_enc/layers/vnodes/g0 (strict=False)")
pp.add_argument("--ll_nonlin", type=int, default=0, help="1: nonlinear twin (ablation), arm LOADNL")
pp.add_argument("--ll_nl_norm", default="none", choices=("none", "rms"), help="twin only: state normalisation after each gelu")
P, _ = pp.parse_known_args()
ARM = "LOADNL" if P.ll_nonlin else "LOADLIN"
argv = sys.argv[1:]
if "--arm" in argv:
    i = argv.index("--arm")
    if argv[i + 1] != "LOADLIN" and not (P.ll_nonlin and argv[i + 1] == "LOADNL"):
        sys.exit("real_loadlin_L.py: --arm must be LOADLIN (or LOADNL with --ll_nonlin 1)")
    del argv[i:i + 2]
sys.argv = [sys.argv[0]] + argv + ["--arm", "F0"]     # shared part: EN = False (no projection), LAB = True (FE labels)

SRC_PATH = os.path.join(HERE, "real_force_L.py")
src = open(SRC_PATH).read()
A1 = 'm = L.GNNForceL(d=a.d, global_mode="vnode").to(dev)'
AP = "a = ap.parse_args()"
assert src.count(A1) == 1 and src.count(AP) == 1, "anchors changed in real_force_L.py"
_NL = f", nonlin=True, nl_norm={P.ll_nl_norm!r}" if P.ll_nonlin else ""
NEW = ("import models_loadlin_L as LL\n"
       f"m = LL.GNNLoadLin(d=a.d, c=P.ll_c, K=P.ll_K, R=P.ll_R, d_t=P.ll_dt{_NL}).to(dev); a.arm = '{ARM}'\n"
       "if P.ll_init_struct and not a.init:\n"
       "    _sd = {k: v for k, v in torch.load(P.ll_init_struct, map_location=dev).items() if k.split('.')[0] in ('node_enc', 'edge_enc', 'layers', 'vnodes', 'g0')}\n"
       "    _r = m.load_state_dict(_sd, strict=False); assert not _r.unexpected_keys; print('structure stream from', P.ll_init_struct, len(_sd), 'tensors', flush=True)\n"
       f"print(f'{ARM}: {{sum(p.numel() for p in m.parameters())}} parameters (c {{P.ll_c}}, K {{P.ll_K}}, R {{P.ll_R}}, d_t {{P.ll_dt}}){', nonlin gelu, norm ' + P.ll_nl_norm if P.ll_nonlin else ''}', flush=True)")
src = src.replace(AP, "a, _unknown = ap.parse_known_args()").replace(A1, NEW)
exec(compile(src, SRC_PATH, "exec"))
