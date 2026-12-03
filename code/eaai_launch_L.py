"""Local queue launcher for eaai_v1/protocol/RUN_MATRIX.csv (single machine, one GPU). Started by the author only.

  python code/eaai_launch_L.py [--max_conc 4] [--max_val 2] [--groups 1,2,3,4,5,6,7] [--only id,id] [--skip id,id]
         [--root /home/kewei/FEA] [--val_device cpu] [--poll 30] [--dry_run] [--retry_failed] [--ext_last]
         [--matrix eaai_v1/protocol/RUN_MATRIX.csv] [--ckroot DIR] [--train_args "..."] [--val_args "..."]   (last three: testing)

Behaviour
  * order = matrix order = spec priority (groups 1..7; inside a group base runs, then rule-dependent ones).
    A free GPU slot (at most --max_conc trainings) takes the FIRST row that is ready.
  * ready: enabled; selected by --groups/--only/--skip; not completed; its dependencies validated;
    kind ext -> the parent is validated and says extension_eligible (else the row is 'skipped_by_rule');
    kind gsel / G ext -> the four G candidates are validated (choice written to eaai_v1/protocol/G_SELECTION.json).
  * resumable: a row whose run_record.json says completed is never restarted. A row with a live process (pid file
    <out>/launcher.pid, cmdline checked) is waited for, also across launcher restarts (children run in their own
    session and survive the launcher). A run interrupted by a signal or by a crash of the machine (record 'running' /
    'resumed' without a live process, or error 'signal ...') is restarted with --resume from its last epoch state; a run
    that failed with an exception stays failed (not replaced; --retry_failed resumes it).
  * after every completed training (and for every 'validate' row) eaai_validate_L.py --run <out> is started (CPU pool of
    --max_val) on all checkpoints; its validation.json drives the rules above.
  * state / log: eaai_v1/logs/launcher/state.json, launcher.log; per run <out>/train.log, <out>/validate.log.
"""
import argparse, csv, json, os, shlex, signal, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eaai_common_L as EC  # noqa: E402

Y2R = EC.Y2R
PY = sys.executable
ENV = dict(os.environ, LD_LIBRARY_PATH=os.environ.get("LD_LIBRARY_PATH", "/home/kewei/miniforge3/envs/y2r/lib"), OMP_NUM_THREADS="4",
           MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
HIST_TOTAL = 84375


def log(msg):
    line = f"[{EC.now()}] {msg}"; print(line, flush=True)
    with open(os.path.join(LOGDIR, "launcher.log"), "a") as f: f.write(line + "\n")


def jload(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def alive(out, tag):
    p = os.path.join(out, f"launcher_{tag}.pid")
    if not os.path.exists(p): return None
    try:
        pid = int(open(p).read().split()[0]); os.kill(pid, 0)
        cmd = open(f"/proc/{pid}/cmdline", "rb").read().decode(errors="ignore")
        return pid if os.path.basename(os.path.normpath(out)) in cmd else None
    except Exception:
        return None


def start(cmd, out, tag, logname):
    os.makedirs(out, exist_ok=True)
    lf = open(os.path.join(out, logname), "a"); lf.write(f"\n# {EC.now()} {' '.join(map(shlex.quote, cmd))}\n"); lf.flush()
    p = subprocess.Popen(cmd, cwd=Y2R, env=ENV, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
    open(os.path.join(out, f"launcher_{tag}.pid"), "w").write(f"{p.pid} {' '.join(cmd)}\n")
    return p


class Launcher:
    def __init__(self, A):
        self.A = A; self.procs = {}; self.vprocs = {}
        rows = list(csv.DictReader(open(A.matrix)))
        sel = lambda r: (int(r["enabled"]) and str(r["group"]) in A.groups and (not A.only or r["run_id"] in A.only) and r["run_id"] not in A.skip)
        self.rows = [r for r in rows if sel(r)]
        if A.ext_last: self.rows = [r for r in self.rows if r["kind"] != "ext"] + [r for r in self.rows if r["kind"] == "ext"]
        for r in self.rows:
            if A.ckroot: r["out_dir"] = os.path.join(A.ckroot, r["run_id"])
            r["out"] = os.path.join(Y2R, r["out_dir"])
        self.byid = {r["run_id"]: r for r in rows}
        for r in rows:
            if A.ckroot: r["out_dir"] = os.path.join(A.ckroot, r["run_id"])
            r["out"] = os.path.join(Y2R, r["out_dir"])
        self.state = {}

    # ---------------------------------------------------------------- status
    def rec(self, r): return jload(os.path.join(r["out"], "run_record.json"))
    def val(self, r): return jload(os.path.join(r["out"], "validation.json"))

    def trained(self, r):
        rc = self.rec(r); return bool(rc and rc.get("status") == "completed")

    def validated(self, r): return self.trained(r) and self.val(r) is not None

    def gsel(self):
        c = [x for x in self.byid.values() if x["group"] == "6" and x["kind"] == "train" and x["model"] == "G"]
        vs = [self.val(x) if self.validated(x) else None for x in c]
        if any(v is None or v.get("selected") is None for v in vs): return None
        best = min(range(len(c)), key=lambda i: (vs[i]["selected"]["val"], i)); b = c[best]
        out = dict(chosen=b["run_id"], lr=b["lr"], g_moment=b["g_moment"],
                   candidates=[dict(run_id=x["run_id"], lr=x["lr"], g_moment=x["g_moment"], val=v["selected"]["val"], ckpt=v["selected"]["ckpt"]) for x, v in zip(c, vs)])
        p = os.path.join(LOGDIR, "G_SELECTION.json") if self.A.ckroot else os.path.join(EC.EAAI, "protocol", "G_SELECTION.json")
        if jload(p) != out: json.dump(out, open(p, "w"), indent=1); log(f"G selection: {out['chosen']} (lr {out['lr']}, {out['g_moment']})")
        return out

    def parent(self, r):
        if r["parent"] == "@GSEL0":
            g = self.gsel(); return self.byid[g["chosen"]] if g else None
        return self.byid.get(r["parent"])

    def status(self, r):
        rid = r["run_id"]
        if r["kind"] == "validate":
            if self.val(r) is not None and self.trained(r): return "done"
            return "running_val" if rid in self.vprocs or alive(r["out"], "val") else "to_validate"
        if self.validated(r): return "done"
        if self.trained(r): return "running_val" if rid in self.vprocs or alive(r["out"], "val") else "to_validate"
        if rid in self.procs or alive(r["out"], "train"): return "running"
        rc = self.rec(r)
        if rc and rc.get("status") == "failed":
            err = rc["attempts"][-1].get("error", "")
            if not ("signal" in err or "interrupted" in err or "KeyboardInterrupt" in err) and not self.A.retry_failed: return "failed"
        if r["kind"] == "ext":
            p = self.parent(r)
            if p is None or not self.validated(p): return "blocked"
            if not self.val(p).get("extension_eligible"): return "skipped_by_rule"
        if r["kind"] == "gsel" or (r["kind"] == "ext" and r["model"] == "G"):
            if self.gsel() is None: return "blocked"
        deps = [d for d in r["depends_on"].split(";") if d]
        if any(not self.validated(self.byid[d]) for d in deps if d in self.byid): return "blocked"
        return "ready"

    # ---------------------------------------------------------------- actions
    def register(self, r):
        """kind validate: run directory for an existing final model (symlink, historical record)."""
        os.makedirs(r["out"], exist_ok=True); src = os.path.join(Y2R, r["init"]); dst = os.path.join(r["out"], "model_hist.pt")
        if not os.path.exists(dst): os.symlink(src, dst)
        if not self.trained(r):
            EC.update_record(os.path.join(r["out"], "run_record.json"), dict(
                attempt_id="historical", status="completed", historical=True, model=r["model"], sampler=r["sampler"], seed=int(r["seed"]),
                epochs=int(r["epochs"]), lr=float(r["lr"]), source=r["init"], source_sha256=EC.sha256_file(src), g_moment=None,
                note="existing final model, trained before EAAI v1.1 (no intermediate checkpoints)", registered=EC.now()))
            json.dump(dict(total_steps=HIST_TOTAL, note="1125 steps/epoch x 75 epochs (from the historical logs)"), open(os.path.join(r["out"], "data_record.json"), "w"))

    def start_val(self, r):
        dv = "cuda" if r["model"] in self.A.val_gpu_models.split(",") else self.A.val_device   # S on CPU: ~30 min per checkpoint
        cmd = [PY, "code/eaai_validate_L.py", "--run", r["out"], "--device", dv] + shlex.split(self.A.val_args)
        self.vprocs[r["run_id"]] = start(cmd, r["out"], "val", "validate.log"); log(f"validate {r['run_id']}")

    def start_train(self, r):
        lr, gm = r["lr"], r["g_moment"]
        if lr == "auto" or gm == "auto":
            g = self.gsel(); lr, gm = g["lr"], g["g_moment"]
        rc = self.rec(r)
        if rc and rc.get("status") in ("running", "resumed"):
            at = rc["attempts"][-1]; at.update(status="failed", error="interrupted (no live process found by the launcher)", end=EC.now())
            EC.update_record(os.path.join(r["out"], "run_record.json"), at)
        cmd = [PY, "code/eaai_train_L.py", "--model", r["model"], "--sampler", "R0" if r["sampler"] == "unit" else r["sampler"], "--seed", r["seed"],
               "--epochs", r["epochs"], "--lr", str(lr), "--root", self.A.root, "--out", r["out_dir"], "--tag", "_eaai", "--resume"]
        if r["init"]: cmd += ["--init", r["init"]]
        if r["model"] == "G": cmd += ["--g_moment", gm]
        cmd += shlex.split(self.A.train_args)
        self.procs[r["run_id"]] = start(cmd, r["out"], "train", "train.log"); log(f"train {r['run_id']} (group {r['group']}): {' '.join(cmd[1:])}")

    def reap(self):
        for d, kind in ((self.procs, "train"), (self.vprocs, "validate")):
            for k, p in list(d.items()):
                if p.poll() is not None:
                    log(f"{kind} {k} exited with code {p.returncode}"); del d[k]

    def loop(self):
        while True:
            self.reap(); st = {r["run_id"]: self.status(r) for r in self.rows}
            n_run = sum(1 for r in self.rows if st[r["run_id"]] == "running")
            n_val = sum(1 for r in self.rows if st[r["run_id"]] == "running_val")
            for r in self.rows:
                if st[r["run_id"]] == "to_validate" and n_val < self.A.max_val and not self.A.dry_run:
                    if r["kind"] == "validate": self.register(r)
                    self.start_val(r); n_val += 1; st[r["run_id"]] = "running_val"
            for r in self.rows:
                if st[r["run_id"]] == "ready" and n_run < self.A.max_conc:
                    if self.A.dry_run: log(f"[dry] would start {r['run_id']}"); st[r["run_id"]] = "running"; n_run += 1; continue
                    self.start_train(r); n_run += 1; st[r["run_id"]] = "running"
            json.dump(dict(time=EC.now(), status=st), open(os.path.join(LOGDIR, "state.json"), "w"), indent=1)
            active = [k for k, v in st.items() if v in ("running", "running_val", "ready", "to_validate")]
            if self.A.dry_run or not active:
                cnt = {}
                for v in st.values(): cnt[v] = cnt.get(v, 0) + 1
                log(f"launcher stops: {cnt}"); return st
            time.sleep(self.A.poll)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matrix", default=os.path.join(EC.EAAI, "protocol", "RUN_MATRIX.csv")); ap.add_argument("--max_conc", type=int, default=4)
    ap.add_argument("--max_val", type=int, default=2); ap.add_argument("--groups", default="1,2,3,4,5,6,7"); ap.add_argument("--only", default="")
    ap.add_argument("--skip", default=""); ap.add_argument("--root", default="/home/kewei/FEA"); ap.add_argument("--val_device", default="cpu")
    ap.add_argument("--poll", type=float, default=30); ap.add_argument("--dry_run", action="store_true"); ap.add_argument("--retry_failed", action="store_true")
    ap.add_argument("--ext_last", action="store_true", help="schedule all 150-epoch extensions after every base run (default: strict matrix order)")
    ap.add_argument("--val_gpu_models", default="S", help="models validated on the GPU (comma list); others use --val_device")
    ap.add_argument("--ckroot", default=""); ap.add_argument("--train_args", default=""); ap.add_argument("--val_args", default="")
    ap.add_argument("--logdir", default=os.path.join(EC.EAAI, "logs", "launcher"))
    A = ap.parse_args(); A.groups = A.groups.split(","); A.only = [x for x in A.only.split(",") if x]; A.skip = [x for x in A.skip.split(",") if x]
    LOGDIR = A.logdir; os.makedirs(LOGDIR, exist_ok=True)
    signal.signal(signal.SIGTERM, lambda *a: (log("launcher terminated by signal; child runs keep running"), sys.exit(0)))
    Launcher(A).loop()
