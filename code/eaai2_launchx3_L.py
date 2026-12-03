"""EAAI v2 queue launcher for batch 3 (new file; eaai2_launch_L.py and eaai2_launchx_L.py are NOT edited and are imported
unchanged). Same Launcher behaviour (order = matrix row order, readiness, extension rule, resume, validation after training,
--max_conc --max_val --groups --only --skip --ext_last --dry_run --retry_failed) as eaai2_launchx_L.LauncherX, plus one optional
matrix column 'entry':
  entry b3   training code/eaai2_b3_train_L.py --model <model> ... <extra_args>   (--holdout / --tors_w / --sampler R3)
             validation code/eaai2_b3_validate_L.py --run <out>                   (training-family VAL for --holdout runs)
  entry s3   training code/eaai2_s3_train_L.py --model S3 ... <extra_args>        (StructGNN tuning variants)
             validation code/eaai2_s3_validate_L.py --run <out>
  empty      unchanged LauncherX / Launcher path: model T -> eaai2_gt_train_L / eaai2_gt_validate_L; L, N, F, J, S ... ->
             eaai2_train_L / eaai2_validate_L (e.g. --n_train rows, lr rows, J seeds, T seeds and T 'ext' rows).
Validation device: cuda for models in --val_gpu_models (default adds S3), else --val_device.

Own state: default --logdir eaai_v2/logs/launcher3 (state.json, launcher.log); never the batch-2 launcherx directory.
--show_cmds (implies --dry_run): prints, for every selected row, the exact training and validation commands the launcher would
start, by calling the real start_train / start_val with the process start replaced by a recorder (no process is started, no pid
file is written; the row's run directory is replaced by a non-existent path for the duration, so no run record is read or written).

  python code/eaai2_launchx3_L.py --matrix eaai_v2/protocol/<approved batch-3 matrix>.csv --groups 1,2,3,4,5,6,7,8,9 --ext_last --max_conc 4
  python code/eaai2_launchx3_L.py --matrix pilot_L/code3/RUN_MATRIX_batch3_PROPOSED.csv --groups ... --show_cmds --logdir <scratch dir>
"""
import argparse, json, os, shlex, signal, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eaai2_common_L as EC  # noqa: E402
import eaai2_launch_L as LA  # noqa: E402
import eaai2_launchx_L as LX  # noqa: E402

ENTRIES = {"b3": ("code/eaai2_b3_train_L.py", "code/eaai2_b3_validate_L.py"),
           "s3": ("code/eaai2_s3_train_L.py", "code/eaai2_s3_validate_L.py")}


class Launcher3(LX.LauncherX):
    def entry(self, r):
        e = (r.get("entry") or "").strip()
        assert e in ("",) + tuple(ENTRIES), f"{r['run_id']}: unknown entry {e!r}"
        return e

    def start_val(self, r):
        e = self.entry(r)
        if not e: return super().start_val(r)
        dv = "cuda" if r["model"] in self.A.val_gpu_models.split(",") else self.A.val_device
        cmd = [LA.PY, ENTRIES[e][1], "--run", r["out"], "--device", dv] + shlex.split(self.A.val_args)
        self.vprocs[r["run_id"]] = LA.start(cmd, r["out"], "val", "validate.log"); LA.log(f"validate {r['run_id']} ({e}, {r['model']})")

    def start_train(self, r):
        e = self.entry(r)
        if not e: return super().start_train(r)
        assert not (r.get("ablate") or "").strip() and r["lr"] != "auto" and not r["init"]
        rc = self.rec(r)
        if rc and rc.get("status") in ("running", "resumed"):
            at = rc["attempts"][-1]; at.update(status="failed", error="interrupted (no live process found by the launcher)", end=EC.now())
            EC.update_record(os.path.join(r["out"], "run_record.json"), at)
        cmd = [LA.PY, ENTRIES[e][0], "--model", r["model"], "--sampler", r["sampler"], "--seed", r["seed"], "--profile", r.get("profile") or "ds2",
               "--epochs", r["epochs"], "--lr", str(r["lr"]), "--root", self.A.root, "--out", r["out_dir"], "--tag", "_eaai", "--resume"]
        cmd += shlex.split(r.get("extra_args") or "") + shlex.split(self.A.train_args)
        self.procs[r["run_id"]] = LA.start(cmd, r["out"], "train", "train.log"); LA.log(f"train {r['run_id']} (group {r['group']}, {e}, {r['model']}): {' '.join(cmd[1:])}")

    def show_cmds(self):
        """Exact commands of every selected row, via the real start_* methods with LA.start replaced by a recorder."""
        rec, real = [], LA.start

        class _P:
            def poll(self): return 0
        LA.start = lambda cmd, out, tag, logname: (rec.append((tag, cmd)), _P())[1]
        try:
            rows = []
            for r in self.rows:
                rr = dict(r); rr["out"] = os.path.join(self.A.logdir, "_no_such_run_dir_", r["run_id"])
                assert not os.path.exists(rr["out"])
                del rec[:]; self.start_train(rr); self.start_val(rr)
                tr = [c for t, c in rec if t == "train"][0]; va = [c for t, c in rec if t == "val"][0]
                va = [r["out"] if x == rr["out"] else x for x in va]          # show the real run directory
                rows.append(dict(run_id=r["run_id"], group=r["group"], kind=r["kind"], parent=r["parent"], train=" ".join(tr[1:]), validate=" ".join(va[1:])))
                print(f"{r['run_id']}\n  train:    {' '.join(tr[1:])}\n  validate: {' '.join(va[1:])}", flush=True)
            self.procs.clear(); self.vprocs.clear()
        finally:
            LA.start = real
        json.dump(rows, open(os.path.join(self.A.logdir, "show_cmds.json"), "w"), indent=1)
        return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matrix", required=True, help="no default on purpose: pass the approved matrix explicitly"); ap.add_argument("--max_conc", type=int, default=4)
    ap.add_argument("--max_val", type=int, default=2); ap.add_argument("--groups", default="1,2,3,4,5,6,7,8,9"); ap.add_argument("--only", default="")
    ap.add_argument("--skip", default=""); ap.add_argument("--root", default=EC.DS2_ROOT); ap.add_argument("--val_device", default="cpu")
    ap.add_argument("--poll", type=float, default=30); ap.add_argument("--dry_run", action="store_true"); ap.add_argument("--retry_failed", action="store_true")
    ap.add_argument("--ext_last", action="store_true"); ap.add_argument("--show_cmds", action="store_true")
    ap.add_argument("--val_gpu_models", default="S,L,N,F,G,T,SD,SN,S3")
    ap.add_argument("--ckroot", default=""); ap.add_argument("--train_args", default=""); ap.add_argument("--val_args", default="")
    ap.add_argument("--logdir", default=os.path.join(EC.EAAI2, "logs", "launcher3"))
    A = ap.parse_args(); A.groups = A.groups.split(","); A.only = [x for x in A.only.split(",") if x]; A.skip = [x for x in A.skip.split(",") if x]
    if A.show_cmds: A.dry_run = True
    assert os.path.normpath(A.logdir) not in {os.path.normpath(os.path.join(EC.EAAI2, "logs", d)) for d in ("launcher", "launcherx")}, \
        "refused: the batch-1 / batch-2 launcher state directories are not batch 3's"
    LA.LOGDIR = A.logdir; os.makedirs(A.logdir, exist_ok=True)
    signal.signal(signal.SIGTERM, lambda *a: (LA.log("launcher3 terminated by signal; child runs keep running"), sys.exit(0)))
    L3 = Launcher3(A)
    if A.show_cmds: L3.show_cmds()
    L3.loop()
