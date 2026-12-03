"""Batch-3 prediction step (new file; nothing existing is edited): code/eaai2_predictx_L.py (selection + chunked predictions,
--chunks 1) unchanged, after these in-process registrations:
  * model "S3" (eaai2_s3model_L.register_S3); eaai2_posttrain_L.build is rebound so that every S3 row is rebuilt with its own
    run's s3_meta.json settings;
  * labels unique per (label, seed) for the batch-3 run directories (label_of3 below); every other directory keeps the
    batch-1/2 label (eaai2_posttrainx_L.label_of):
        <M>_R2_e<ep>_lr<lr>_lofo<fam>_s<k>   -> <lab>_lofo_<fam>     (<lab> = eaai2_posttrain_L.BASE_LABEL, e.g. L, N)
        <M>_R2_e<ep>_lr<lr>_frac<p>_s<k>     -> <lab>_frac<p>
        <M>_R2_e<ep>_lr<lr>_torsw<w>_s<k>    -> <lab>_torsw<w>
        L_R3_e<ep>_lr<lr>_s<k>               -> L_R3
        S3_R2_e<ep>_lr<lr>_<tag>_s<k>        -> S3_<tag>
        L_R2 / N_R2 / T_R2 / S_R2 / S3_R2 with lr != 0.0003 -> <label>_lr<lr>   (e.g. L_lr0.001, T_lr0.0001, S_lr0.0001)
    (labels contain no '-', which separates the two sides of a comparison).
  * --runlog_dir D (smoke tests): the eaai2_evalcore_L.RunRecord files go to D instead of eaai_v2/logs/runs/.

  python code/eaai2_predictx3_L.py --runs eaai_v2/batch3_runs.txt --out eaai_v2/results/posttrain_dev_batch3 --chunks 1 --states edit \
         --device cuda [--part 0/4] [--max_graphs N]
then: python code/eaai2_statschunk3_L.py --whole eaai_v2/results/posttrain_dev_batch1 --chunks eaai_v2/results/posttrain_dev_batch3 --out ...
"""
import datetime, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eaai2_posttrain_L as PT  # noqa: E402
import eaai2_posttrainx_L as PX  # noqa: E402
import eaai2_predictx_L as PXX  # noqa: E402
import eaai2_freeze_L as FR  # noqa: E402
import eaai2_s3model_L as S3M  # noqa: E402

RX = re.compile(r"^(?P<base>.+?)_e(?P<ep>\d+)_lr(?P<lr>[\d.]+)(?:_(?P<tag>[a-z0-9]+))?_s(?P<seed>\d+)$")
LR_BASES = ("L_R2", "N_R2", "T_R2", "S_R2", "S3_R2")
STD_LR = "0.0003"
_px_label = PX.label_of


def label_of3(run):
    rid = os.path.basename(os.path.normpath(run)); m = RX.match(rid)
    if not m: return _px_label(run)
    base, lr, tag = m.group("base"), m.group("lr"), m.group("tag") or ""
    bl = PT.BASE_LABEL.get(base, base)
    if tag.startswith("lofo"): lab = f"{bl}_lofo_{tag[4:]}"
    elif re.fullmatch(r"frac\d+", tag) or re.fullmatch(r"torsw\d+", tag): lab = f"{bl}_{tag}"
    elif base == "S3_R2": lab = "S3_" + (tag or "default")
    else: lab = _px_label(run)
    if base in LR_BASES and lr != STD_LR: lab += f"_lr{lr}"
    assert "-" not in lab, lab
    return lab


def redirect_runlogs(d):
    import eaai2_evalcore_L as C
    os.makedirs(d, exist_ok=True); Base = C.RunRecord

    class RunRecordHere(Base):
        def __init__(self, script, args, data_files=()):
            import time
            self.t0 = time.time()
            self.rec = dict(script=os.path.basename(script), cmdline=" ".join([sys.executable] + sys.argv), args=vars(args) if hasattr(args, "__dict__") else args,
                            code_sha256=C.EC.code_hashes(), data_files={}, data_manifest_sha256=None,
                            start=datetime.datetime.now(datetime.timezone.utc).isoformat(), end=None, status="running", host=os.uname().nodename,
                            note="batch-3 smoke: run log redirected by eaai2_predictx3_L --runlog_dir")
            self.set_data(data_files)
            stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%f")
            self.path = os.path.join(d, f"{os.path.splitext(os.path.basename(script))[0]}_{stamp}.json"); self.write()
    C.RunRecord = RunRecordHere


_pt_build = PT.build


def build3(row):
    """eaai2_posttrain_L.build, except that an S3 row is rebuilt with ITS run's s3_meta.json settings (several S3 variants may
    share one run list)."""
    if row["model"] != "S3": return _pt_build(row)
    import torch
    hp = json.load(open(os.path.join(row["run"], "s3_meta.json")))["hp"]
    m = S3M.StructGNNS3(**hp); m.load_state_dict(torch.load(row["selected"]["ckpt"], map_location="cpu")); return m


def install(runs):
    S3M.register_S3(None)                       # 'S3' in the model table (direct route)
    PT.build = build3
    PX.label_of = label_of3                     # eaai2_predictx_L.register() sets PT.label_of = PX.label_of


def main():
    argv = sys.argv[1:]
    if "--runlog_dir" in argv:
        i = argv.index("--runlog_dir"); redirect_runlogs(argv[i + 1]); del argv[i:i + 2]
    runs = FR.read_runs(argv[argv.index("--runs") + 1])
    install(runs)
    sys.argv = [os.path.join(HERE, "eaai2_predictx_L.py")] + argv
    PXX.main()


if __name__ == "__main__":
    main()
