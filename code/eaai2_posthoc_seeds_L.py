"""POST HOC extra seeds on the sealed final test (new file, 2026-12-03; no existing file is edited).

Reviewer request (seed variability): L and N at 150 epochs, seeds 3 and 4, trained after the sealed test was opened with the
frozen recipe unchanged (lr 3e-4, R2, ds2, checkpoint selected by the unchanged eaai2_validate_L rule on development data).
These runs are NOT in FREEZE_v2.json. Every number produced here is post hoc and is reported as such; the sealed conclusions
(seeds 0-2, final_v2/) are not replaced.

How: eaai2_final_L.py is imported and run unchanged, after three in-process changes:
  * the run list = the six frozen L_e150 / N_e150 runs of FREEZE_v2.json (seeds 0-2; SHA-256 re-checked by require_freeze) plus
    the four post hoc runs listed in POSTHOC (selection SHA-256 recomputed on disk by eaai2_posttrain_L.selection);
  * eaai2_freeze_L.gate accepts a checkpoint that is either frozen or one of the four post hoc checkpoints (nothing else);
  * output = eaai_v2/results/sealed/posthoc_20261203/ (sealed marker kept); the frozen seeds' test predictions are reused by
    symbolic links to final_v2/pred_test (their checkpoint SHA-256 is asserted by eaai2_final_L as usual).

  python code/eaai2_posthoc_seeds_L.py predict --device cuda ; ... tables ; stats ; decision
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eaai2_common_L as EC  # noqa: E402
import eaai2_freeze_L as FR  # noqa: E402
import eaai2_final_L as FL  # noqa: E402

CK = os.path.join(EC.EAAI2, "checkpoints_r")
POSTHOC = [os.path.join(CK, r) for r in ("L_R2_e150_lr0.0003_s3", "L_R2_e150_lr0.0003_s4", "N_R2_e150_lr0.0003_s3", "N_R2_e150_lr0.0003_s4")]
FROZEN = [f"L_R2_e150_lr0.0003_s{k}" for k in range(3)] + [f"N_R2_e150_lr0.0003_s{k}" for k in range(3)]
OUT = os.path.join(EC.EAAI2, "results", "sealed", "posthoc_20261203")


def posthoc_entries():
    out = []
    for r in POSTHOC:
        v = json.load(open(os.path.join(r, "validation.json"))); s = v["selected"]
        assert EC.sha256_file(s["ckpt"]) == s["sha256"], r
        out.append(dict(run=r, posthoc=True, selected=dict(ckpt=s["ckpt"], sha256_on_disk=s["sha256"])))
    return out


_require = FR.require_freeze


def require_freeze_posthoc(ckpt=None, path=FR.FREEZE_PATH):
    F = _require(None, path)                                       # the original gate, unchanged (frozen SHA-256 re-checked)
    runs = [r for r in F["runs"] if os.path.basename(r["run"]) in FROZEN]
    assert len(runs) == len(FROZEN), "frozen L / N 150-epoch runs not all found in FREEZE_v2.json"
    extra = posthoc_entries(); F = dict(F, runs=runs + extra)
    if ckpt is not None:
        h = EC.sha256_file(ckpt)
        if h not in {r["selected"]["sha256_on_disk"] for r in F["runs"]}:
            raise FR.FreezeError(f"post hoc sealed access refused: {ckpt} is neither frozen (L/N e150) nor a listed post hoc seed")
    return F


def main():
    FR.require_freeze = require_freeze_posthoc
    FR.gate = lambda sealed, ckpt=None: require_freeze_posthoc(ckpt) if sealed else None
    FL.SEALED_OUT = OUT
    os.makedirs(os.path.join(OUT, "pred_test"), exist_ok=True)
    src = os.path.join(EC.EAAI2, "results", "sealed", "final_v2", "pred_test")
    for f in sorted(os.listdir(src)):
        if (f.startswith("L_e150_s") or f.startswith("N_e150_s")) and f.endswith(".npz") and not f.endswith(".tmp.npz"):
            d = os.path.join(OUT, "pred_test", f)
            if not os.path.exists(d): os.symlink(os.path.join(src, f), d)
    json.dump(dict(note=__doc__, posthoc_runs=posthoc_entries(), frozen_runs=FROZEN, freeze_sha256=EC.sha256_file(FR.FREEZE_PATH),
                   time=EC.now()), open(os.path.join(OUT, "POSTHOC_RUNS.json"), "w"), indent=1)
    FL.main()


if __name__ == "__main__":
    main()
