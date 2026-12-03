"""Resumable GPU queue for the Y2R manifest (IMPLEMENTATION_NOTES C1, D1).

  python run_queue.py --concurrency 5                       # all 153 runs, skips runs with DONE
  python run_queue.py --manifest manifest_K.json --concurrency 6     # addendum K (45 runs, same runs dir)
  python run_queue.py --manifest smoke_manifest.json --runs_dir ../runs_smoke --concurrency 7 --extra --stop_after 1

Per run: <runs_dir>/<id>/train.log, best.pth, history.json, DONE (written only after exit code 0 with best.pth and
history.json present) or FAILED (exit code / traceback in train.log). A run without DONE is cleaned and restarted
from scratch on the next invocation (deterministic mode makes the restart identical). FAILED runs are retried only
with --retry_failed. Order: by decreasing relative cost (longest first). Status: <runs_dir>/queue_status.json.
Stop safely with Ctrl-C / kill: children are terminated and their runs stay unfinished (restarted next time).
"""
from __future__ import annotations
import argparse, json, os, shutil, signal, subprocess, sys, time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = "/home/kewei/miniconda3/envs/ptv3/bin/python"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(HERE / "manifest.json"))
    ap.add_argument("--runs_dir", default=str(HERE.parent / "runs"))
    ap.add_argument("--concurrency", type=int, default=5)
    ap.add_argument("--only", nargs="*", default=None, help="run ids (subset)")
    ap.add_argument("--retry_failed", action="store_true")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="extra args for train_y2r.py (smoke)")
    a = ap.parse_args()
    mpath = Path(a.manifest)
    if not mpath.exists() and (HERE / a.manifest).exists():      # e.g. --manifest manifest_K.json (addendum K)
        mpath = HERE / a.manifest
    man = json.load(open(mpath))["runs"]
    if a.only:
        man = [r for r in man if r["id"] in set(a.only)]
    runs_dir = Path(a.runs_dir); runs_dir.mkdir(parents=True, exist_ok=True)
    todo = []
    for r in sorted(man, key=lambda r: -r["rel_cost"]):
        d = runs_dir / r["id"]
        if (d / "DONE").exists():
            continue
        if (d / "FAILED").exists() and not a.retry_failed:
            continue
        todo.append(r)
    print(f"[queue] {len(man)} in manifest, {len(todo)} to run, concurrency {a.concurrency}", flush=True)
    if a.dry_run:
        for r in todo:
            print(r["id"], " ".join(r["args"]))
        return
    running = {}; done = failed = 0; t0 = time.time()

    def stop(*_):
        for rid, (p, _d, _t, _f) in running.items():
            p.terminate()
        print("[queue] interrupted; unfinished runs restart next time", flush=True); sys.exit(1)
    signal.signal(signal.SIGINT, stop); signal.signal(signal.SIGTERM, stop)

    def status():
        json.dump({"updated": datetime.now().isoformat(timespec="seconds"), "running": sorted(running),
                   "done_this_session": done, "failed_this_session": failed, "remaining": len(todo),
                   "elapsed_min": round((time.time() - t0) / 60, 1)}, open(runs_dir / "queue_status.json", "w"), indent=1)

    while todo or running:
        while todo and len(running) < a.concurrency:
            r = todo.pop(0); d = runs_dir / r["id"]
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True)
            json.dump(r, open(d / "run.json", "w"), indent=1)
            cmd = [PY, str(HERE / "train_y2r.py"), *r["args"], "--save_dir", str(d), *a.extra]
            f = open(d / "train.log", "w")
            f.write(" ".join(cmd) + "\n"); f.flush()
            p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(HERE))
            running[r["id"]] = (p, d, time.time(), f)
            print(f"[queue] start {r['id']} ({len(running)} running, {len(todo)} waiting)", flush=True)
            status()
        time.sleep(5)
        for rid in list(running):
            p, d, ts, f = running[rid]
            rc = p.poll()
            if rc is None:
                continue
            f.close(); del running[rid]
            ok = rc == 0 and (d / "best.pth").exists() and (d / "history.json").exists()
            marker = d / ("DONE" if ok else "FAILED")
            marker.write_text(json.dumps({"rc": rc, "wall_min": round((time.time() - ts) / 60, 2),
                                          "finished": datetime.now().isoformat(timespec="seconds")}) + "\n")
            done += ok; failed += (not ok)
            print(f"[queue] {'done' if ok else 'FAILED'} {rid} rc={rc} {(time.time()-ts)/60:.1f} min", flush=True)
            status()
    print(f"[queue] finished: {done} done, {failed} failed, {(time.time()-t0)/60:.1f} min", flush=True)
    status()


if __name__ == "__main__":
    main()
