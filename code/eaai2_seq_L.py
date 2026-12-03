"""Run several seeds of ONE training entry one after another inside ONE process (new file, written 2026-11-27 after the v2
freeze; requested by the author to keep the GPU memory at the level of a single job). No frozen file is edited and no
training code is changed: for every seed the unchanged entry script is executed with runpy exactly as `python <entry> ...`
would execute it, with its own sys.argv.

Why the result of a seed is the same as in a separate process:
  - every project module (anything imported from this code directory) is removed from sys.modules before each seed, so
    the entry and the trainer are imported and wrapped afresh (the post-freeze entries patch classes at import time);
  - the trainer seeds torch (CPU and CUDA) itself at the start of a run and uses explicit numpy generators
    (init_torch, load_stream, aug_sections, batch_order: see run_record.json), so no random state is carried over;
  - between seeds the Python objects of the finished run are collected and the CUDA cache is emptied; the CUDA context
    (the fixed per-process overhead) is kept, which is the only thing shared.
Not shared-state-free in one respect: process-wide torch settings made by the trainer (number of threads) persist, and
they are the same for every seed. Seeds are NOT run in parallel.

Stop / resume: Ctrl-C or SIGTERM stops the current seed (the trainer keeps its per-epoch resume state) and the remaining
seeds are not started. Start the same command again with --resume among the entry arguments to continue; a seed whose
run_record.json says "completed" is skipped. If a seed fails, the driver stops (later seeds are not started) and exits 1.

  python code/eaai2_seq_L.py --entry code/eaai2_sp_train_L.py --seeds 0,1,2 --out_tpl eaai_v2/checkpoints_x/Ns0.1_R2_e150_lr0.0003_s{seed}
         -- --sp_lambda 0.1 --model N --sampler R2 --profile ds2 --epochs 150 --lr 0.0003 --root /home/kewei/FEA_ds2 --tag _eaai --resume
(everything after "--" is passed to the entry; --seed and --out are added per seed by the driver and must not be given.)
"""
import gc, json, os, runpy, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))


def parse(argv):
    assert "--" in argv, 'entry arguments must follow "--"'
    k = argv.index("--"); own, rest = argv[:k], argv[k + 1:]
    o = dict(zip(own[::2], own[1::2])); assert set(o) == {"--entry", "--seeds", "--out_tpl"} and len(own) == 6, "need --entry --seeds --out_tpl"
    assert "--seed" not in rest and "--out" not in rest, "--seed / --out are set by the driver"
    assert "{seed}" in o["--out_tpl"], "--out_tpl must contain {seed}"
    return os.path.abspath(o["--entry"]), [int(s) for s in o["--seeds"].split(",")], o["--out_tpl"], rest


def completed(out):
    p = os.path.join(out, "run_record.json")
    try: return json.load(open(p)).get("status") == "completed"
    except Exception: return False


def purge():
    """Forget every module that comes from the code directory, then free what the finished run held."""
    for n, m in list(sys.modules.items()):
        f = getattr(m, "__file__", None)
        if n != "__main__" and f and os.path.dirname(os.path.abspath(f)) == HERE: del sys.modules[n]
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    except Exception:
        pass


def main():
    entry, seeds, tpl, rest = parse(sys.argv[1:]); assert os.path.dirname(entry) == HERE and os.path.exists(entry), entry
    path0 = list(sys.path)
    for s in seeds:
        out = tpl.format(seed=s)
        if completed(out): print(f"SEQ seed {s}: already completed, skipped ({out})", flush=True); continue
        purge(); sys.path[:] = [HERE] + [p for p in path0 if p != HERE]
        sys.argv = [entry] + rest + ["--seed", str(s), "--out", out]
        print(f"SEQ seed {s}: start {time.strftime('%Y-%m-%dT%H:%M:%S%z')} | {' '.join(sys.argv)}", flush=True); t0 = time.time()
        try:
            runpy.run_path(entry, run_name="__main__")
        except KeyboardInterrupt:
            print(f"SEQ seed {s}: interrupted after {time.time() - t0:.0f} s; remaining seeds not started", flush=True); sys.exit(130)
        except SystemExit as ex:
            if ex.code not in (None, 0): print(f"SEQ seed {s}: exit {ex.code!r}; remaining seeds not started", flush=True); sys.exit(1)
        if not completed(out): print(f"SEQ seed {s}: run_record.json is not 'completed'; remaining seeds not started", flush=True); sys.exit(1)
        print(f"SEQ seed {s}: completed in {time.time() - t0:.0f} s", flush=True)
    purge(); print("SEQ all seeds done", flush=True)


if __name__ == "__main__":
    main()
