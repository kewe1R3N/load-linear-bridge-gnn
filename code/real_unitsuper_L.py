"""Arm UNITSUPER: plain F0 (L.GNNForceL d 256 vnode) used through superposition of unit responses,
    q_phi(G, f) = sum_j (-f_j) U_phi(G, -e_j)   (j over loaded nodes; code/unitsuper_core_L.py),
TRAINED on the load mixture with real_force_L.py's pipeline executed VERBATIM (data incl. --aug / --loadaug / --loadmix,
RNG streams, mini-batch order, loss B = label_loss, scaling sc from s_F of the combined case, AdamW, grad clipping 1.0,
cosine schedule, end-of-training evaluation, output format), as real_loadlin_L.py does for LOADLIN. Textual changes at
fixed anchors (real_force_L.py is not edited):
  * parse_args -> parse_known_args (for the --us_* options below);
  * model line: m = L.GNNForceL(...) is kept, then `predict` is rebound to the superposed prediction (the training loop
    and the end-of-training evaluation call predict(m, items) -> both use superposition); a.arm = "UNITSUPER";
  * per-epoch log line (wall time, loss, GPU peak memory, unit forward passes per item) and a checkpoint every
    --us_ckpt_every epochs: <out>/ckpt_UNITSUPER<train><tag>_seed<s>_ep<E>.pt (plain GNNForceL state dict).
The shared part runs as --arm F0 (EN False: no projection; LAB True: FE labels).

  python code/real_unitsuper_L.py --out DIR [real_force_L options, e.g. --train _het --d 256 --aug 3 --loadaug 1
         --init F0.pt --lr 1e-4 --epochs E --seed s --tag T] [--us_chunk 0] [--us_ckpt_every 2] [--us_max_steps 0]
  --us_max_steps > 0: timing only — stop each epoch after that many mini-batches (do not use for real runs).
Final model: <out>/model_UNITSUPER<train><tag>_seed<s>.pt, a plain GNNForceL state dict (eval_multiload_super_L.py reads it).
"""
import argparse, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

pp = argparse.ArgumentParser(add_help=False)
pp.add_argument("--us_chunk", type=int, default=0, help="max unit graphs per forward (gradient checkpointing per chunk); 0 = one forward per mini-batch")
pp.add_argument("--us_ckpt_every", type=int, default=2, help="save an intermediate checkpoint every this many epochs (0 = off)")
pp.add_argument("--us_max_steps", type=int, default=0, help="timing only: mini-batches per epoch (0 = all)")
P, _ = pp.parse_known_args()
argv = sys.argv[1:]
if "--arm" in argv:
    i = argv.index("--arm")
    if argv[i + 1] != "UNITSUPER": sys.exit("real_unitsuper_L.py: --arm must be UNITSUPER")
    del argv[i:i + 2]
sys.argv = [sys.argv[0]] + argv + ["--arm", "F0"]

SRC_PATH = os.path.join(HERE, "real_force_L.py")
src = open(SRC_PATH).read()
AP = "a = ap.parse_args()"
A1 = 'm = L.GNNForceL(d=a.d, global_mode="vnode").to(dev)'
A2 = "    m.train(); rs = np.random.default_rng(ep + 1000 * a.seed + 7); perm = rs.permutation(len(train)); tot = 0.0\n"
A3 = "        items = [train[j] for j in perm[k:k + 16]]; preds = predict(m, items)\n"
A4 = "    sched.step()\n"
for x in (AP, A1, A2, A3, A4): assert src.count(x) == 1, ("anchor changed in real_force_L.py", x)

NEW1 = (A1 + "\n"
        "import unitsuper_core_L as USC\n"
        "US = USC.UnitSuper(KEYS, dev, chunk=P.us_chunk); predict_direct = predict; a.arm = 'UNITSUPER'\n"
        "def predict(m, items):\n"
        "    return US.predict(m, items)\n"
        "print(f'UNITSUPER: F0 {sum(p.numel() for p in m.parameters())} parameters, superposed unit responses, chunk {P.us_chunk}, '\n"
        "      f'train items {len(train)}, mean loaded nodes per item {np.mean([int((it.load_vec[:, 2] != 0).sum()) for it in train]):.2f}', flush=True)\n")
NEW2 = ("    _te = time.time(); US.reset(); torch.cuda.reset_peak_memory_stats(); _nst = 0\n" + A2)
NEW3 = ("        if P.us_max_steps and _nst >= P.us_max_steps: break\n"
        "        _nst += 1\n" + A3)
NEW4 = (A4 +
        "    torch.cuda.synchronize(); _nb = _nst if P.us_max_steps else len(train) / 16\n"
        "    print(f'epoch {ep + 1} loss {tot / _nb:.6f} | wall {time.time() - _te:.1f}s ({_nst} steps, {(time.time() - _te) / max(_nst, 1) * 1e3:.1f} ms/step) | '\n"
        "          f'GPU peak alloc {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB reserved {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB | '\n"
        "          f'unit passes/item {US.n_graphs / max(US.n_items, 1):.2f} nodes/step {US.n_nodes / max(_nst, 1):.0f} | lr {sched.get_last_lr()[0]:.3e}', flush=True)\n"
        "    if P.us_ckpt_every and (ep + 1) % P.us_ckpt_every == 0 and ep + 1 < a.epochs:\n"
        "        torch.save(m.state_dict(), os.path.join(a.out, f'ckpt_{a.arm}{a.train}{a.tag}_seed{a.seed}_ep{ep + 1}.pt'))\n")
src = (src.replace(AP, "a, _unknown = ap.parse_known_args()").replace(A1, NEW1).replace(A2, NEW2).replace(A3, NEW3).replace(A4, NEW4))
exec(compile(src, SRC_PATH, "exec"))
