"""EAAI v2 unified training entry (new file; eaai_train_L.py is NOT edited). Identical to eaai_train_L.py (v1.1) except:

  * the shared pipeline is code/real_force2_L.py (a copy of real_force_L.py with v2 switches whose defaults are the v1
    behaviour); the wrappers real_loadlin_L / real_unitsuper_L / real_ngo_L / real_pub_L are executed with their SRC_PATH
    re-pointed to real_force2_L.py (asserted anchor, wrappers unchanged on disk);
  * the sampler is native in real_force2_L (--sampler R0 | R1 | R2; R0 / R1 identical to v1's patched line);
  * v2 switches (see eaai2_common_L.V2_SWITCHES and pilot_L/code2/CODE2_NOTES.md), set by --profile v1 | ds2 and overridable:
      --util --mag --dead --p_dead --dead_supports --unit_nodes --p_lines --loss_members --loss_nonmain_w --loss_weight
      --metric_members --edit_w --aug_w ; --aug N (default 3 = v1 COMMON)
  * records: run_record.json attempts carry v2_switches / profile / data root; code hashes include the v2 files;
  * --datahash_only: the exact training (cuda) data path up to data_record.json, then stop (as abl14m_train_L);
  * --hashcheck (CPU): data hash of this path vs the UNPATCHED v1 real_force_L.py prefix when every switch has its v1 value
    (regression check), otherwise vs the unpatched real_force2_L.py prefix with the same switches (hook self-consistency).
Everything else (model table, architectures, parameter counts, data order, --aug copies, loss B (by default), AdamW,
clipping, cosine schedule, batch 16, checkpoints after k x 10 % of the steps, per-epoch records, resume, end-of-training
evaluation) is v1's code path.

  python code/eaai2_train_L.py --model {L,N,F,U,J,G,S} --sampler {R0,R1,R2} --profile {v1,ds2} --seed S --epochs 75 --lr 3e-4
         --root /home/kewei/FEA_ds2 --out eaai_v2/checkpoints/<run> [--tag T] [--smoke] [--resume] [--hashcheck | --datahash_only]
"""
import argparse, glob, hashlib, json, math, os, signal, sys, time, traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eaai2_common_L as EC  # noqa: E402

# ---------------------------------------------------------------- anchors in real_force_L.py
F_DEV = 'dev = "cuda"; torch.manual_seed(a.seed)'
F_RSL = "rs_l = np.random.default_rng([n_s, FAMS.index(fam), 4243, a.seed])"
F_RSU = "rs_u = np.random.default_rng([n_s, FAMS.index(fam), 4244, a.seed])"
F_MIX = "fz, meta = V2.draw_train(dk, rs_l, b, fam, a)"            # v2: sampler native in real_force2_L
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


def data_hash_v2ext(train, tests, np):
    """ADDITIONAL v2 hash (the v1-compatible data_hash is kept unchanged): every field of data_hash plus, per item, the
    section moduli beam_Wy / beam_Wz, the (zeroed) dead-load vector, ds2_P_des and the main / transverse masks; per test
    pair also W of base and edited state. Absent fields hash as the marker b'none' (old files)."""
    h = hashlib.sha256()
    def add(t):
        if t is None: h.update(b"none"); return
        a = t.detach().cpu().numpy() if hasattr(t, "detach") else np.asarray(t)
        h.update(np.ascontiguousarray(np.asarray(a, dtype=np.float64)).tobytes())
    for it in train:
        for k in ("pos", "load_vec", "beam_Iy", "beam_Iz", "beam_J", "beam_A", "member_A", "tN", "qb", "sc"): add(getattr(it, k))
        for k in ("beam_Wy", "beam_Wz", "dead", "main", "trans"): add(getattr(it, k, None))
        add(None if getattr(it, "P_des", None) is None else np.array([it.P_des]))
    for key in sorted(tests):
        for b, be, e in tests[key]:
            for x in (b, be):
                for k in ("load_vec", "beam_Iy", "tN", "qb", "beam_Wy", "beam_Wz"): add(getattr(x, k, None))
            add(getattr(b, "main", None)); h.update(str(e).encode())
    return h.hexdigest()


class _TimingStop(Exception):
    pass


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
        t0 = time.time(); dh = data_hash(train, tests, np); dh2 = data_hash_v2ext(train, tests, np)
        nloaded = [int((it.load_vec[:, 2] != 0).sum()) for it in train]
        self.data = dict(train_tensor_sha256=dh, train_tensor_sha256_v2ext=dh2, mean_loaded_nodes_per_item=float(np.mean(nloaded)),
                         max_loaded_nodes_per_item=int(np.max(nloaded)), hash_protocol="pilot_L/multiload/verify_flag.py (train pos,load_vec,sections,tN,qb,sc + tests)",
                         train_file_list_sha256=flh, n_train_files=nfiles, n_items=len(train), load_kinds=kinds,
                         steps_per_epoch=spe, epochs=a.epochs, total_steps=total, ckpt_steps=sorted(self.ck),
                         data_prep_s=time.time() - g["t0"], hash_s=time.time() - t0)
        json.dump(self.data, open(os.path.join(self.out, "data_record.json"), "w"), indent=1)
        print(f"EAAI data: {len(train)} items, kinds {kinds}, {spe} steps/epoch x {a.epochs} = {total} steps, data sha256 {dh}, v2ext {dh2}", flush=True)
        self.attempt["data"] = self.data; EC.update_record(self.rec_path, self.attempt)
        if self.A.hashcheck or self.A.datahash_only: raise _Stop()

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
        if self.A.timing_steps:                                        # timing benchmark: no checkpoints, stop after warmup + N steps
            torch = g["torch"]
            if self.nstep == self.A.timing_warmup:
                torch.cuda.synchronize(); self.t_w = time.time(); torch.cuda.reset_peak_memory_stats()
            if self.nstep == self.A.timing_warmup + self.A.timing_steps:
                torch.cuda.synchronize(); dt = time.time() - self.t_w
                self.timing = dict(steps=self.A.timing_steps, warmup=self.A.timing_warmup, wall_s=dt, steps_per_s=self.A.timing_steps / dt,
                                   s_per_step=dt / self.A.timing_steps, steps_per_epoch=self.spe, proj_epoch_min=self.spe * dt / self.A.timing_steps / 60,
                                   gpu_peak_alloc_GiB=torch.cuda.max_memory_allocated() / 2**30, gpu_peak_reserved_GiB=torch.cuda.max_memory_reserved() / 2**30,
                                   n_items=len(g["train"]), t_start=self.t_w, t_end=time.time(), time=EC.now())
                json.dump(self.timing, open(os.path.join(self.out, "timing.json"), "w"), indent=1)
                print("EAAI2 timing " + json.dumps(self.timing), flush=True); raise _TimingStop()
            return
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
    ap.add_argument("--model", required=True, choices=list(EC.MODELS)); ap.add_argument("--sampler", default=None, choices=["R0", "R1", "R2"], help="default: R0 (profile v1), R2 (profile ds2)")
    ap.add_argument("--profile", default="v1", choices=["v1", "ds2"], help="switch defaults: v1 = old behaviour, ds2 = dataset-v2 conventions")
    for k, (v1, v2) in EC.V2_SWITCHES.items():
        ap.add_argument(f"--{k}", type=type(v1), default=None, help=f"v1 {v1!r}, ds2 profile {v2!r}")
    ap.add_argument("--aug", type=int, default=3, help="section-resampled copies per structure (v1 COMMON: 3)")
    ap.add_argument("--datahash_only", action="store_true", help="training (cuda) data path up to data_record.json, then stop")
    ap.add_argument("--timing_steps", type=int, default=0, help="benchmark: measure this many optimiser steps after --timing_warmup, then stop (no checkpoints)")
    ap.add_argument("--timing_warmup", type=int, default=20)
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
    A.sw = EC.resolve_switches(A)
    if A.sampler is None: A.sampler = "R0" if A.profile == "v1" else "R2"
    return A


def script_argv(A):
    spec = EC.MODELS[A.model]; args = list(spec["args"])     # same model table as v1
    if A.model == "S" and A.s_variant == "native": args[args.index("aligned")] = "native"
    com = list(EC.COMMON); com[com.index("--aug") + 1] = str(A.aug)
    argv = args + com + ["--sampler", A.sampler] + EC.switch_argv(A.sw) + ["--epochs", str(A.epochs), "--lr", repr(A.lr), "--seed", str(A.seed), "--out", A.out, "--root", A.root,
                               "--tag", A.tag or "_eaai"]
    if A.init: argv += ["--init", A.init]
    if A.n_train: argv += ["--n_train", str(A.n_train)]
    if A.n_test: argv += ["--n_test", str(A.n_test)]
    return os.path.join(HERE, spec["script"]), argv


SRC_LINE = 'SRC_PATH = os.path.join(HERE, "real_force_L.py")'


def run_patched(A, ctx):
    sp, argv = script_argv(A)
    if A.model == "G": EC.install_ngo(A.g_moment)
    if A.model in ("F", "U"): sp = os.path.join(HERE, "real_force2_L.py")
    src = open(sp).read()
    if A.model not in ("F", "U"):                                   # wrapper: shared pipeline re-pointed to real_force2_L.py
        assert src.count(SRC_LINE) == 1, ("anchor changed in", sp)
        src = src.replace(SRC_LINE, SRC_LINE.replace("real_force_L.py", "real_force2_L.py"))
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
    """Unpatched prefix (up to the model line) on CPU with the same data options (verify_flag protocol): v1 real_force_L.py
    (+ the v1 R1 line patch, exactly as eaai_train_L) when every switch has its v1 value, else real_force2_L.py."""
    import numpy as np
    v1 = EC.is_v1(A.sw) and A.sampler in ("R0", "R1")
    sp = os.path.join(HERE, "real_force_L.py" if v1 else "real_force2_L.py"); src = open(sp).read().replace('dev = "cuda"', 'dev = "cpu"')
    src = src[:src.index(F_MODEL)]
    if v1 and A.sampler == "R1" and A.model != "U":
        old = "fz, meta = dk.draw_mix(rs_l, LC.P_RANGE[fam])"; assert src.count(old) == 1
        src = src.replace(old, "import eaai_loads_L as _EL; fz, meta = _EL.sample_train(dk, rs_l, LC.P_RANGE[fam], 'R1')")
    com = list(EC.COMMON); com[com.index("--aug") + 1] = str(A.aug)
    argv = (["--loadmix", "unit"] if A.model == "U" else []) + com + ["--arm", "F0", "--epochs", str(A.epochs), "--seed", str(A.seed),
                                                                     "--out", A.out, "--root", A.root]
    if not v1: argv += ["--sampler", A.sampler] + EC.switch_argv(A.sw)
    if A.n_train: argv += ["--n_train", str(A.n_train)]
    if A.n_test: argv += ["--n_test", str(A.n_test)]
    sys.argv = [sp] + argv; g = {"__file__": sp, "__name__": "rfl"}
    exec(compile(src, sp, "exec"), g)
    return data_hash(g["train"], g["tests"], np), len(g["train"]), os.path.basename(sp)


def main():
    A = parse(); os.makedirs(A.out, exist_ok=True)
    rec_path = os.path.join(A.out, "hashcheck_record.json" if A.hashcheck else ("datahash_record.json" if A.datahash_only else ("timing_record.json" if A.timing_steps else "run_record.json")))
    sp, argv = script_argv(A)
    attempt = dict(attempt_id=f"{EC.now()}_{os.getpid()}", status="running", model=A.model, sampler=A.sampler if A.model != "U" else "unit (sampler ignored)",
                   code_path="v2", profile=A.profile, v2_switches=A.sw, v2_is_v1=EC.is_v1(A.sw), root=A.root, aug=A.aug,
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
        if A.hashcheck or A.datahash_only: raise RuntimeError("hashcheck / datahash_only: stop hook not reached")
        attempt.update(status="completed", end=EC.now())
        if os.path.exists(ctx.resume_path): os.remove(ctx.resume_path)
        mp = sorted(glob.glob(os.path.join(A.out, "model_*.pt")))
        attempt["final_model"] = mp[-1] if mp else None
        attempt["checkpoints"] = sorted(os.path.basename(p) for p in glob.glob(os.path.join(A.out, "ckpt_*.pt")))
        EC.update_record(rec_path, attempt); print("EAAI run completed", flush=True)
    except _TimingStop:
        attempt.update(status="completed", end=EC.now(), timing=ctx.timing); EC.update_record(rec_path, attempt); return
    except _Stop:
        if A.datahash_only:
            attempt.update(status="completed", end=EC.now(), datahash_only=ctx.data); EC.update_record(rec_path, attempt)
            print("EAAI2 datahash_only " + ctx.data["train_tensor_sha256"], flush=True); return
        h_ref, n_ref, ref_src = reference_hash(A)
        res = dict(model=A.model, sampler=A.sampler, patched_sha256=ctx.data["train_tensor_sha256"], reference_sha256=h_ref,
                   identical=ctx.data["train_tensor_sha256"] == h_ref, n_items=ctx.data["n_items"], n_items_reference=n_ref,
                   load_kinds=ctx.data["load_kinds"], options=argv, reference_source=ref_src, v2_switches=A.sw, v2_is_v1=EC.is_v1(A.sw))
        json.dump(res, open(os.path.join(A.out, "hashcheck.json"), "w"), indent=1)
        attempt.update(status="completed", end=EC.now(), hashcheck=res); EC.update_record(rec_path, attempt)
        print("EAAI hashcheck " + json.dumps(res), flush=True)
    except BaseException as ex:
        attempt.update(status="failed", end=EC.now(), error=repr(ex), traceback=traceback.format_exc()[-4000:])
        EC.update_record(rec_path, attempt); raise


if __name__ == "__main__":
    main()
