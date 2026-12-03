"""Parallel-friendly prediction step of the batch-2 post-training pipeline (new file; nothing existing is edited).

Does exactly step 1 (selection) and step 2 (predictions) of eaai2_posttrainx_L / eaai2_posttrain_L for the slice --part K/N of the
run list (rows K, K + N, K + 2N, ...), with the same in-process registrations (T, SD, label Snat) and the unchanged
eaai2_posttrain_L.predict_all, so the files are the ones the full pipeline would write and are reused by it
(same name, checkpoint SHA-256 checked). Several parts can run at the same time on the CPU. DEVELOPMENT data only.

  python code/eaai2_predictx_L.py --runs eaai_v2/batch2_runs.txt --out eaai_v2/results/posttrain_dev_batch2 --part 0/4

--chunks 1 (memory-lean mode, added because a whole-model file needs > 20 GB of RAM while it is written): one prediction file per
model AND development pickle, <out>/predictions_chunks/<label>_s<seed>__<pickle name>.npz, written by the unchanged
eaai2_predict_L.main with --data <that pickle>; existing chunk files with the same checkpoint SHA-256 are reused. These files
are read by eaai2_statschunk_L.py (not by the full pipeline). Use --states edit to store only the state of the endpoints.
"""
import argparse, glob, json, os, sys, time, types
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eaai2_gt_validate_L as GV  # noqa: E402
import eaai2_posttrain_L as PT  # noqa: E402
import eaai2_posttrainx_L as PX  # noqa: E402
import eaai2_freeze_L as FR  # noqa: E402
import eaai2_common_L as EC  # noqa: E402


def register(runs):
    t_runs = [r for r in runs if os.path.exists(os.path.join(r, "t_meta.json"))]
    hps = [json.dumps(GV.t_hp_of(r), sort_keys=True) for r in t_runs]; assert len(set(hps)) <= 1
    GV.register_T(GV.t_hp_of(t_runs[0]) if t_runs else None)
    sd = [json.load(open(os.path.join(r, "sd_meta.json")))["hidden"] for r in runs if os.path.exists(os.path.join(r, "sd_meta.json"))]
    assert len(set(sd)) <= 1
    import eaai2_sgdisp_L as SDM
    SDM.register_SD(sd[0] if sd else SDM.SD_HIDDEN)
    PT.BASE_LABEL.setdefault("T_R2", "T"); PT.BASE_LABEL.setdefault("SD_R2", "SD"); PT.label_of = PX.label_of
    for c in ("L-T", "L-Snat", "L-SD"):
        if c not in PT.COMPARE: PT.COMPARE.append(c)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--runs", required=True); ap.add_argument("--out", required=True); ap.add_argument("--part", default="0/1")
    ap.add_argument("--dev", default=EC.V2_DEV); ap.add_argument("--device", default="cpu"); ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--states", default="edit,base"); ap.add_argument("--max_graphs", type=int, default=0); ap.add_argument("--chunks", type=int, default=0)
    A = ap.parse_args(); runs = FR.read_runs(A.runs); register(runs); k, n = map(int, A.part.split("/"))
    sel = PT.selection(runs); bad = [r["run"] for r in sel if not r["sha_ok"]]; assert not bad, bad
    labs = [(r["label"], r["seed"]) for r in sel]; assert len(set(labs)) == len(labs), labs
    os.makedirs(A.out, exist_ok=True)
    if k == 0: json.dump(sel, open(os.path.join(A.out, "selection_batch2.json"), "w"), indent=1)
    print("part", A.part, [(r["label"], r["seed"]) for r in sel[k::n]], flush=True)
    if A.chunks:
        import eaai2_predict_L as PR, eaai2_evalcore_L as C
        d = os.path.join(A.out, "predictions_chunks"); os.makedirs(d, exist_ok=True)
        for r in sel[k::n]:
            for pk in sorted(glob.glob(os.path.join(A.dev, "test_*.pkl"))):
                p = os.path.join(d, f"{r['label']}_s{r['seed']}__{os.path.basename(pk)[:-4]}.npz")
                if os.path.exists(p) and json.loads(str(np.load(p)["meta_json"]))["ckpt_sha256"] == r["selected"]["sha256"]:
                    print("reuse", p, flush=True); continue
                a = types.SimpleNamespace(kind=r["model"], ckpt=r["selected"]["ckpt"], data=[pk], out=p + ".tmp.npz", root=None, states=A.states, single=1,
                                          route="", util=r["util"], g_moment=r["g_moment"], threads=A.threads, device=A.device, sealed=False, smoke=False,
                                          max_graphs=A.max_graphs or 0)
                rr = C.RunRecord(PR.__file__, a); t0 = time.time(); C.run_guarded(rr, lambda: PR.main(a, C, rr, model=PT.build(r)))
                os.replace(p + ".tmp.npz", p); print(f"predicted {r['label']} s{r['seed']} {os.path.basename(pk)} ({time.time() - t0:.0f}s)", flush=True)
        print("part done", A.part, flush=True); return
    PT.predict_all(sel[k::n], A.out, A.dev, A.device, A.states, A.max_graphs, A.threads)
    print("part done", A.part, flush=True)


if __name__ == "__main__":
    main()
