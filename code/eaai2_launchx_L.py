"""EAAI v2 queue launcher with the batch-2 additions (new file; eaai2_launch_L.py is NOT edited and is imported unchanged).

Identical behaviour to eaai2_launch_L.py (same Launcher class: order, readiness, extension rule, resume, validation after
training, options) except that rows with model "T" (Graph Transformer) or "SD" (displacement-supervised StructGNN) go to
  T   training code/eaai2_gt_train_L.py --model T ...        validation code/eaai2_gt_validate_L.py --run <out>
  SD  training code/eaai2_sgdisp_train_L.py ...              validation code/eaai2_sgdisp_validate_L.py --run <out>
  SN  training code/eaai2_snative_train_L.py ...  (S native, ds2-capable)  validation code/eaai2_validate_L.py --run <out>
(same argument list as eaai2_train_L rows; validation device cuda if the model is in --val_gpu_models).
Every other row (incl. 'ablate' rows and S rows with extra_args "--s_variant native") is handled by the unchanged parent code.

Defaults differ from eaai2_launch_L so that the two launchers never share state: matrix
pilot_L/code2/RUN_MATRIX_batch2x_PROPOSED.csv (copy it into eaai_v2/protocol/ once approved and pass --matrix), log / state
directory eaai_v2/logs/launcherx. Do NOT run it while the batch-1 launcher is running unless --max_conc accounts for both.

  python code/eaai2_launchx_L.py --matrix eaai_v2/protocol/<approved matrix>.csv --groups 9 [--max_conc 4] [--dry_run]
"""
import argparse, os, shlex, signal, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eaai2_common_L as EC  # noqa: E402
import eaai2_launch_L as LA  # noqa: E402


XMODELS = {"T": ("code/eaai2_gt_train_L.py", ["--model", "T"], "code/eaai2_gt_validate_L.py"),
           "SD": ("code/eaai2_sgdisp_train_L.py", [], "code/eaai2_sgdisp_validate_L.py"),
           "SN": ("code/eaai2_snative_train_L.py", [], "code/eaai2_validate_L.py")}      # S native (records model "S")


class LauncherX(LA.Launcher):
    def start_val(self, r):
        if r["model"] not in XMODELS: return super().start_val(r)
        dv = "cuda" if r["model"] in self.A.val_gpu_models.split(",") else self.A.val_device
        cmd = [LA.PY, XMODELS[r["model"]][2], "--run", r["out"], "--device", dv] + shlex.split(self.A.val_args)
        self.vprocs[r["run_id"]] = LA.start(cmd, r["out"], "val", "validate.log"); LA.log(f"validate {r['run_id']} ({r['model']})")

    def start_train(self, r):
        if r["model"] not in XMODELS: return super().start_train(r)
        assert not (r.get("ablate") or "").strip() and r["lr"] != "auto"
        rc = self.rec(r)
        if rc and rc.get("status") in ("running", "resumed"):
            at = rc["attempts"][-1]; at.update(status="failed", error="interrupted (no live process found by the launcher)", end=EC.now())
            EC.update_record(os.path.join(r["out"], "run_record.json"), at)
        cmd = [LA.PY, XMODELS[r["model"]][0]] + XMODELS[r["model"]][1] + ["--sampler", r["sampler"], "--seed", r["seed"], "--profile", r.get("profile") or "ds2",
               "--epochs", r["epochs"], "--lr", str(r["lr"]), "--root", self.A.root, "--out", r["out_dir"], "--tag", "_eaai", "--resume"]
        cmd += shlex.split(r.get("extra_args") or "")
        if r["init"]: cmd += ["--init", r["init"]]
        cmd += shlex.split(self.A.train_args)
        self.procs[r["run_id"]] = LA.start(cmd, r["out"], "train", "train.log"); LA.log(f"train {r['run_id']} (group {r['group']}, {r['model']}): {' '.join(cmd[1:])}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matrix", default=os.path.join(EC.Y2R, "pilot_L", "code2", "RUN_MATRIX_batch2x_PROPOSED.csv")); ap.add_argument("--max_conc", type=int, default=4)
    ap.add_argument("--max_val", type=int, default=2); ap.add_argument("--groups", default="9"); ap.add_argument("--only", default="")
    ap.add_argument("--skip", default=""); ap.add_argument("--root", default=EC.DS2_ROOT); ap.add_argument("--val_device", default="cpu")
    ap.add_argument("--poll", type=float, default=30); ap.add_argument("--dry_run", action="store_true"); ap.add_argument("--retry_failed", action="store_true")
    ap.add_argument("--ext_last", action="store_true")
    ap.add_argument("--val_gpu_models", default="S,L,N,F,G,T,SD,SN")
    ap.add_argument("--ckroot", default=""); ap.add_argument("--train_args", default=""); ap.add_argument("--val_args", default="")
    ap.add_argument("--logdir", default=os.path.join(EC.EAAI2, "logs", "launcherx"))
    A = ap.parse_args(); A.groups = A.groups.split(","); A.only = [x for x in A.only.split(",") if x]; A.skip = [x for x in A.skip.split(",") if x]
    LA.LOGDIR = A.logdir; os.makedirs(A.logdir, exist_ok=True)
    signal.signal(signal.SIGTERM, lambda *a: (LA.log("launcherx terminated by signal; child runs keep running"), sys.exit(0)))
    LauncherX(A).loop()
