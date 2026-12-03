"""EAAI v1.1 unified training entry (work package T, spec 3.2). New file; no existing file is edited.

  python code/eaai_train_L.py --model {L,N,F,U,J,G,S} --sampler {R0,R1} --seed S --epochs 75 --lr 3e-4 [--init CKPT]
         --root /home/kewei/FEA --out eaai_v1/checkpoints/<run> [--tag T] [--smoke] [--resume] [--hashcheck]
         [--g_moment sqrt_rin|lumped] [--load_seed K] [--init_seed K] [--n_train N --n_test N]

What it does: runs the EXISTING training script of the model (eaai_common_L.MODELS) through exec, with textual changes
at asserted anchors only (the pattern of real_loadlin_L.py / real_dataeff_L.py):
  * sampler: R0 = the existing `dk.draw_mix` line is left untouched (bit-identical data); R1 = that single line is
    replaced by eaai_loads_L.sample_train(..., "R1"). U ignores the sampler (its --loadmix unit path never calls draw_mix).
  * seeds: torch.manual_seed and the --loadaug / unit-load streams take --init_seed / --load_seed, both default --seed
    (with the defaults the source is behaviourally unchanged).
  * after data preparation (before the optimiser): SHA-256 of the training/test tensors exactly as
    pilot_L/multiload/verify_flag.py hashes them, item / load-kind counts, steps per epoch = ceil(items / 16),
    total steps = steps per epoch x epochs; written to <out>/data_record.json.
  * checkpoint after the optimiser step that completes k x 10 % of the total steps (k = 1..10; step = floor(k T / 10 + 0.5)):
    <out>/ckpt_<arm>_pct<NNN>_step<n>.pt (plain state dicts). The script's own final model_*.pt is still written.
  * per epoch: mean training loss, optimiser steps, wall time, GPU peak memory (allocated / reserved), lr ->
    <out>/epochs.jsonl and the run record; plus a resume state <out>/resume_state.pt (model, optimiser, scheduler, RNG
    states, step counter) overwritten after every epoch and deleted on completion.
  * --resume: continue from resume_state.pt if present (from the next epoch; the data are rebuilt deterministically).
  * <out>/run_record.json: one entry per attempt (never deleted): code SHA-256s, command lines, data hashes, seeds,
    steps, start/end, status running -> completed | failed (an attempt started from a resume state carries status
    "resumed" while running and resumed=true afterwards).
  * --hashcheck: CPU, stops after data preparation; compares the data hash of this (patched) path with the unpatched
    real_force_L.py prefix (verify_flag protocol) for the same options. Writes <out>/hashcheck.json.
  * --smoke: --n_train 20 --n_test 3 --epochs 2 unless given (a few minutes).
Everything else (data, --aug copies, loss B, AdamW, clipping, cosine schedule, batch 16 and its order, end-of-training
evaluation, output json) is the existing script's.
"""
import argparse, glob, hashlib, json, math, os, signal, sys, time, traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eaai_common_L as EC  # noqa: E402

# ---------------------------------------------------------------- anchors in real_force_L.py
F_DEV = 'dev = "cuda"; torch.manual_seed(a.seed)'
F_RSL = "rs_l = np.random.default_rng([n_s, FAMS.index(fam), 4243, a.seed])"
F_RSU = "rs_u = np.random.default_rng([n_s, FAMS.index(fam), 4244, a.seed])"
F_MIX = "fz, meta = dk.draw_mix(rs_l, LC.P_RANGE[fam])"
F_OPT = ("opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-4); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs); "
         "t1 = time.time()\n")
F_LOOP = "for ep in range(a.epochs):\n"
F_EP0 = "    m.train(); rs = np.random.default_rng(ep + 1000 * a.seed + 7); perm = rs.permutation(len(train)); tot = 0.0\n"
F_STEP = "        opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); tot += float(l)\n"
F_EP1 = "    sched.step()\n"
F_SAVE = 'm.eval(); torch.save(m.state_dict(), os.path.join(a.out, f"model_{a.arm}{a.train}{a.tag}_seed{a.seed}.pt"))'
F_MODEL = 'm = L.GNNForceL(d=a.d, global_mode="vnode").to(dev)'
# ---------------------------------------------------------------- anchors in real_pub_L.py (model S)
P_SRC = "src = open(SRC_PATH).read()"
P_MODEL = "# ------------------------------------------------------------------ model\n"
P_T1 = "    t1 = time.time(); Bsz = P.batch\n"
P_LOOP = "    for ep in range(a.epochs):\n"
P_EP0 = "        m.train(); rs = np.random.default_rng(ep + 1000 * a.seed + 7); perm = rs.permutation(len(train)); tot = 0.0; nb_ = 0\n"
P_STEP = "            opt.step(); tot += float(l); nb_ += 1\n"
P_EP1 = "        if sched: sched.step()\n"
P_SAVE = '    m.eval(); torch.save(m.state_dict(), os.path.join(a.out, f"model_{NAME}{a.train}{a.tag}_seed{a.seed}.pt"))'
P_UF = "        b.uF = torch.tensor(u.reshape(-1, 6))\n"
W_EXEC = 'exec(compile(src, SRC_PATH, "exec"))'


class _Stop(Exception):
    pass


def data_hash(train, tests, np):
    """verify_flag.py protocol (pilot_L/multiload/verify_flag.py), byte for byte."""
    h = hashlib.sha256()
    def add(t): h.update(np.ascontiguousarray(t.detach().cpu().numpy()).tobytes())
    for it in train:
        for k in ("pos", "load_vec", "beam_Iy", "beam_Iz", "beam_J", "beam_A", "member_A", "tN", "qb", "sc"): add(getattr(it, k))
    for key in sorted(tests):
        for b, be, e in tests[key]:
            for x in (b, be):
                for k in ("load_vec", "beam_Iy", "tN", "qb"): add(getattr(x, k))
            h.update(str(e).encode())
    return h.hexdigest()


class Ctx:
    """Hooks called from the patched training source (as _EA)."""
    def __init__(self, A, out, rec_path, attempt):
        self.A, self.out, self.rec_path, self.attempt = A, out, rec_path, attempt
        self.start_ep = 0; self.nstep = 0; self.ck = {}; self.epochs = []; self.t_ep = None
        self.load_seed = A.load_seed if A.load_seed is not None else A.seed
        self.init_seed = A.init_seed if A.init_seed is not None else A.seed
        import eaai_loads_L as EL; self.EL = EL
        if A.model == "S":
            import eaai_sg_L as SG; self.SG = SG
        self.data = None; self.resume_path = os.path.join(out, "resume_state.pt")

    # ---- source transformation of real_force_L.py
    def tf_force(self, src):
        A = self.A
        for x in (F_DEV, F_RSL, F_RSU, F_MIX, F_OPT, F_LOOP, F_EP0, F_STEP, F_EP1, F_SAVE):
            assert src.count(x) == 1, ("anchor changed in real_force_L.py (or wrapper)", x)
        src = src.replace(F_DEV, ('dev = "cpu"' if A.hashcheck else 'dev = "cuda"') + "; torch.manual_seed(_EA.init_seed)")
        src = src.replace(F_RSL, F_RSL.replace("a.seed", "_EA.load_seed")).replace(F_RSU, F_RSU.replace("a.seed", "_EA.load_seed"))
        if A.sampler == "R1":
            src = src.replace(F_MIX, "fz, meta = _EA.EL.sample_train(dk, rs_l, LC.P_RANGE[fam], 'R1')")
        src = src.replace(F_OPT, "_EA.after_data(globals())\n" + F_OPT + "_EA.after_opt(globals())\n")
        src = src.replace(F_LOOP, "for ep in range(_EA.start_ep, a.epochs):\n")
        src = src.replace(F_EP0, "    _EA.epoch_start(ep)\n" + F_EP0)
        src = src.replace(F_STEP, F_STEP + "        _EA.step(globals(), ep)\n")
        src = src.replace(F_EP1, F_EP1 + "    _EA.epoch_end(globals(), ep, tot)\n")
        src = src.replace(F_SAVE, "_EA.train_done(globals())\n" + F_SAVE)
        return src

    def tf_pub(self, src):
        for x in (P_SRC, P_MODEL, P_T1, P_LOOP, P_EP0, P_STEP, P_EP1, P_SAVE, P_UF):
            assert src.count(x) == 1, ("anchor changed in real_pub_L.py", x)
        src = src.replace(P_SRC, "src = _EA.tf_force(open(SRC_PATH).read())")
        src = src.replace(P_MODEL, "_EA.after_data(globals())\n" + P_MODEL)
        src = src.replace(P_T1, P_T1 + "    _EA.after_opt(globals())\n")
        src = src.replace(P_LOOP, "    for ep in range(_EA.start_ep, a.epochs):\n")
        src = src.replace(P_EP0, "        _EA.epoch_start(ep)\n" + P_EP0)
        src = src.replace(P_STEP, P_STEP + "            _EA.step(globals(), ep)\n")
        src = src.replace(P_EP1, P_EP1 + "        _EA.epoch_end(globals(), ep, tot)\n")
        src = src.replace(P_SAVE, "    _EA.train_done(globals())\n" + P_SAVE)
        # displacement targets (native variant only; the aligned S does not use displacements): rigid z-rotation removed
        return src.replace(P_UF, "        b.uF = torch.tensor(_EA.SG.remove_zrot(b, u).reshape(-1, 6))\n")

    # ---- hooks
    def after_data(self, g):
        import numpy as np
        from collections import Counter
        train, tests, a = g["train"], g["tests"], g["a"]
        spe = -(-len(train) // (g["P"].batch if self.A.model == "S" else 16)); total = spe * a.epochs
        self.spe, self.total = spe, total
        self.ck = {int(math.floor(k * total / 10 + 0.5)): 10 * k for k in range(1, 11)}
        kinds = dict(Counter(getattr(it, "load_kind", "stored") for it in train))
        flh, nfiles = EC.train_file_list_hash(a.root, a.train, a.n_train)
        t0 = time.time(); dh = data_hash(train, tests, np)
        self.data = dict(train_tensor_sha256=dh, hash_protocol="pilot_L/multiload/verify_flag.py (train pos,load_vec,sections,tN,qb,sc + tests)",
                         train_file_list_sha256=flh, n_train_files=nfiles, n_items=len(train), load_kinds=kinds,
                         steps_per_epoch=spe, epochs=a.epochs, total_steps=total, ckpt_steps=sorted(self.ck),
                         data_prep_s=time.time() - g["t0"], hash_s=time.time() - t0)
        json.dump(self.data, open(os.path.join(self.out, "data_record.json"), "w"), indent=1)
        print(f"EAAI data: {len(train)} items, kinds {kinds}, {spe} steps/epoch x {a.epochs} = {total} steps, data sha256 {dh}", flush=True)
        self.attempt["data"] = self.data; EC.update_record(self.rec_path, self.attempt)
        if self.A.hashcheck: raise _Stop()

    def after_opt(self, g):
        torch = g["torch"]
        self.g_arm = lambda: g["NAME"] if self.A.model == "S" else g["a"].arm
        if self.A.resume and os.path.exists(self.resume_path):
            st = torch.load(self.resume_path, map_location="cpu", weights_only=False)
            g["m"].load_state_dict(st["model"]); g["opt"].load_state_dict(st["opt"])
            if g.get("sched") is not None and st["sched"] is not None: g["sched"].load_state_dict(st["sched"])
            torch.set_rng_state(st["rng_cpu"])
            if st.get("rng_cuda") is not None and torch.cuda.is_available(): torch.cuda.set_rng_state_all(st["rng_cuda"])
            self.start_ep, self.nstep, self.epochs = st["next_ep"], st["nstep"], st["epochs"]
            self.attempt.update(status="resumed", resumed=True, resumed_from_epoch=self.start_ep, resumed_from_step=self.nstep)
            EC.update_record(self.rec_path, self.attempt)
            print(f"EAAI resume: from epoch {self.start_ep + 1}, step {self.nstep}", flush=True)
        self.t_train = time.time()

    def epoch_start(self, ep):
        import torch
        self.t_ep = time.time(); self.n_ep = 0
        if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()

    def step(self, g, ep):
        self.nstep += 1; self.n_ep += 1
        if self.nstep in self.ck:
            p = os.path.join(self.out, f"ckpt_{self.g_arm()}_pct{self.ck[self.nstep]:03d}_step{self.nstep}.pt")
            g["torch"].save(g["m"].state_dict(), p)
            print(f"EAAI checkpoint {self.ck[self.nstep]} % at step {self.nstep} (epoch {ep + 1})", flush=True)

    def epoch_end(self, g, ep, tot):
        torch = g["torch"]; cu = torch.cuda.is_available()
        if cu: torch.cuda.synchronize()
        sched = g.get("sched")
        rec = dict(epoch=ep + 1, loss_mean=tot / max(self.n_ep, 1), loss_script=tot / (len(g["train"]) / 16), steps_epoch=self.n_ep,
                   steps_total=self.nstep, wall_s=time.time() - self.t_ep,
                   gpu_peak_alloc_GiB=torch.cuda.max_memory_allocated() / 2**30 if cu else None,
                   gpu_peak_reserved_GiB=torch.cuda.max_memory_reserved() / 2**30 if cu else None,
                   lr_next=sched.get_last_lr()[0] if sched is not None else None, time=EC.now())
        self.epochs.append(rec)
        with open(os.path.join(self.out, "epochs.jsonl"), "a") as f: f.write(json.dumps(rec) + "\n")
        print("EAAI epoch " + json.dumps(rec), flush=True)
        tmp = self.resume_path + ".tmp"
        torch.save(dict(model=g["m"].state_dict(), opt=g["opt"].state_dict(), sched=sched.state_dict() if sched is not None else None,
                        rng_cpu=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state_all() if cu else None,
                        next_ep=ep + 1, nstep=self.nstep, epochs=self.epochs), tmp)
        os.replace(tmp, self.resume_path)
        self.attempt.update(steps_done=self.nstep, epochs_done=ep + 1, last_epoch=rec); EC.update_record(self.rec_path, self.attempt)

    def train_done(self, g):
        self.attempt.update(train_wall_s=time.time() - self.t_train, steps_done=self.nstep,
                            checkpoints=sorted(os.path.basename(p) for p in glob.glob(os.path.join(self.out, "ckpt_*.pt"))))
        EC.update_record(self.rec_path, self.attempt)


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=list(EC.MODELS)); ap.add_argument("--sampler", default="R0", choices=["R0", "R1"])
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--epochs", type=int, default=None); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--init", default=""); ap.add_argument("--root", default="/home/kewei/FEA"); ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default=""); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--resume", action="store_true")
    ap.add_argument("--hashcheck", action="store_true"); ap.add_argument("--g_moment", default="sqrt_rin", choices=["sqrt_rin", "lumped"])
    ap.add_argument("--load_seed", type=int, default=None); ap.add_argument("--init_seed", type=int, default=None)
    ap.add_argument("--n_train", type=int, default=None); ap.add_argument("--n_test", type=int, default=None)
    ap.add_argument("--s_variant", default="aligned", choices=["aligned", "native"], help="S only; the formal baseline is aligned")
    A = ap.parse_args()
    if A.smoke:
        A.n_train = A.n_train or 20; A.n_test = A.n_test or 3; A.epochs = A.epochs or 2
    A.epochs = A.epochs or 75
    return A


def script_argv(A):
    spec = EC.MODELS[A.model]; args = list(spec["args"])
    if A.model == "S" and A.s_variant == "native": args[args.index("aligned")] = "native"
    argv = args + EC.COMMON + ["--epochs", str(A.epochs), "--lr", repr(A.lr), "--seed", str(A.seed), "--out", A.out, "--root", A.root,
                               "--tag", A.tag or "_eaai"]
    if A.init: argv += ["--init", A.init]
    if A.n_train: argv += ["--n_train", str(A.n_train)]
    if A.n_test: argv += ["--n_test", str(A.n_test)]
    return os.path.join(HERE, spec["script"]), argv


def run_patched(A, ctx):
    sp, argv = script_argv(A)
    if A.model == "G": EC.install_ngo(A.g_moment)
    src = open(sp).read()
    if A.model in ("F", "U"):
        src = ctx.tf_force(src)
    elif A.model == "S":
        src = ctx.tf_pub(src)
    else:
        assert src.count(W_EXEC) == 1, ("anchor changed in", sp)
        src = src.replace(W_EXEC, 'exec(compile(_EA.tf_force(src), SRC_PATH, "exec"))')
    sys.argv = [sp] + argv
    g = {"__file__": sp, "__name__": "__main__", "_EA": ctx}
    exec(compile(src, sp, "exec"), g)
    return g


def reference_hash(A):
    """Unpatched real_force_L.py prefix (up to the model line) on CPU with the same data options (verify_flag protocol)."""
    import numpy as np
    sp = os.path.join(HERE, "real_force_L.py"); src = open(sp).read().replace('dev = "cuda"', 'dev = "cpu"')
    src = src[:src.index(F_MODEL)]
    argv = (["--loadmix", "unit"] if A.model == "U" else []) + EC.COMMON + ["--arm", "F0", "--epochs", str(A.epochs), "--seed", str(A.seed),
                                                                           "--out", A.out, "--root", A.root]
    if A.n_train: argv += ["--n_train", str(A.n_train)]
    if A.n_test: argv += ["--n_test", str(A.n_test)]
    sys.argv = [sp] + argv; g = {"__file__": sp, "__name__": "rfl"}
    exec(compile(src, sp, "exec"), g)
    return data_hash(g["train"], g["tests"], np), len(g["train"])


def main():
    A = parse(); os.makedirs(A.out, exist_ok=True)
    rec_path = os.path.join(A.out, "hashcheck_record.json" if A.hashcheck else "run_record.json")
    sp, argv = script_argv(A)
    attempt = dict(attempt_id=f"{EC.now()}_{os.getpid()}", status="running", model=A.model, sampler=A.sampler if A.model != "U" else "unit (sampler ignored)",
                   seed=A.seed, seeds=dict(init_torch=A.init_seed if A.init_seed is not None else A.seed,
                                           load_stream=A.load_seed if A.load_seed is not None else A.seed,
                                           aug_sections="default_rng(len(train) + 77777 * seed)", batch_order="default_rng(ep + 1000 * seed + 7)",
                                           split="none (sorted file lists; dev-test edit draw default_rng(1))"),
                   epochs=A.epochs, lr=A.lr, init=A.init, g_moment=A.g_moment if A.model == "G" else None, smoke=A.smoke,
                   command=[sys.executable] + sys.argv, underlying=[sp] + argv, cwd=os.getcwd(), code_sha256=EC.code_hashes(),
                   start=EC.now(), gpu=EC.gpu_name(), env=EC.git_free_env(), resumed=False)
    EC.update_record(rec_path, attempt)
    ctx = Ctx(A, A.out, rec_path, attempt)

    def _term(signum, frame):
        raise SystemExit(f"signal {signum}")
    signal.signal(signal.SIGTERM, _term)
    try:
        run_patched(A, ctx)
        if A.hashcheck: raise RuntimeError("hashcheck: stop hook not reached")
        attempt.update(status="completed", end=EC.now())
        if os.path.exists(ctx.resume_path): os.remove(ctx.resume_path)
        mp = sorted(glob.glob(os.path.join(A.out, "model_*.pt")))
        attempt["final_model"] = mp[-1] if mp else None
        attempt["checkpoints"] = sorted(os.path.basename(p) for p in glob.glob(os.path.join(A.out, "ckpt_*.pt")))
        EC.update_record(rec_path, attempt); print("EAAI run completed", flush=True)
    except _Stop:
        h_ref, n_ref = reference_hash(A)
        res = dict(model=A.model, sampler=A.sampler, patched_sha256=ctx.data["train_tensor_sha256"], reference_sha256=h_ref,
                   identical=ctx.data["train_tensor_sha256"] == h_ref, n_items=ctx.data["n_items"], n_items_reference=n_ref,
                   load_kinds=ctx.data["load_kinds"], options=argv)
        json.dump(res, open(os.path.join(A.out, "hashcheck.json"), "w"), indent=1)
        attempt.update(status="completed", end=EC.now(), hashcheck=res); EC.update_record(rec_path, attempt)
        print("EAAI hashcheck " + json.dumps(res), flush=True)
    except BaseException as ex:
        attempt.update(status="failed", end=EC.now(), error=repr(ex), traceback=traceback.format_exc()[-4000:])
        EC.update_record(rec_path, attempt); raise


if __name__ == "__main__":
    main()
