"""External check, step 4: predictions of the FROZEN L and N checkpoints on FHWA-HIF-18-046 Example 2. New file.

POST HOC. Reads the approved freeze record only to take the run list and the selected checkpoints (hash-checked by
eaai2_final_L.selection); calls the frozen prediction and table code unchanged (imported, not edited). Data and outputs are
outside the sealed directories: eaai_v2/external/fhwa_ex2/{data, pred, tables}.
usage: ext_fhwa2_predict_L.py [--labels L_e150,N_e150,L,N]
"""
import argparse, json, os, sys, time, types
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eaai2_common_L as EC  # noqa: E402
import eaai2_freeze_L as FR  # noqa: E402
import eaai2_final_L as FN  # noqa: E402

EXT = os.path.join(EC.EAAI2, "external", "fhwa_ex2")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--labels", default="L_e150,N_e150,L,N"); ap.add_argument("--threads", type=int, default=2)
    A = ap.parse_args()
    import eaai2_predict_L as PR, eaai2_evalcore_L as C
    c = FN.Ctx(); c.F = json.load(open(FR.FREEZE_PATH)); assert c.F.get("approved"), "freeze record not approved"
    c.sealed = False; c.rehearsal = True
    sel, PT = FN.selection(c); rows = FN.pick(sel, A.labels)
    pk = os.path.join(EXT, "data", "ext_homog_girder.pkl"); man = json.load(open(os.path.join(EXT, "data", "ext_manifest.json")))
    assert EC.sha256_file(pk) == man["pkl"], "case set changed after step 3"
    pd_, td = os.path.join(EXT, "pred"), os.path.join(EXT, "tables"); os.makedirs(pd_, exist_ok=True); os.makedirs(td, exist_ok=True)
    log = os.path.join(EXT, "prediction_log.jsonl")
    for r in rows:
        key = f"{r['label']}_s{r['seed']}"; p = os.path.join(pd_, key + "__ext_homog_girder.npz")
        if not os.path.exists(p):
            a = types.SimpleNamespace(kind=r["model"], ckpt=r["selected"]["ckpt"], data=[pk], out=p + ".tmp.npz", root=None, states="edit,base", single=1,
                                      route="", util=r["util"], g_moment=r["g_moment"], threads=A.threads, device="cpu", sealed=False, smoke=False, max_graphs=0)
            rr = C.RunRecord(PR.__file__, a); t0 = time.time(); C.run_guarded(rr, lambda: PR.main(a, C, rr, model=PT.build(r)))
            os.replace(p + ".tmp.npz", p)
            with open(log, "a") as f:
                f.write(json.dumps(dict(label=r["label"], seed=r["seed"], run=r["run"], ckpt=r["selected"]["ckpt"], ckpt_sha256=r["selected"]["sha256"],
                                        data_sha256=man["pkl"], out=p, out_sha256=EC.sha256_file(p), wall_s=time.time() - t0, time=EC.now())) + "\n")
            print("predicted", key, f"{time.time() - t0:.0f}s", flush=True)
        t = os.path.join(td, key + ".pkl")
        if not os.path.exists(t): FN._table_job((key, [p], t, False)); print("table", key, flush=True)


if __name__ == "__main__":
    main()
