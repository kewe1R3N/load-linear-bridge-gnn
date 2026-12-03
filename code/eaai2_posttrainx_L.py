"""EAAI v2 post-training pipeline with the batch-2 additions (new file; eaai2_posttrain_L.py is NOT edited).

Runs eaai2_posttrain_L.main() unchanged (same CLI, steps and outputs) after these in-process registrations:
  * model "T" (Graph Transformer, eaai2_gtmodel_L) in the shared model table / build_model, hyper-parameters from the first
    T run's t_meta.json (eaai2_gt_validate_L.register_T), so selection / prediction rebuild the network;
  * labels: run directories T_R2_e<ep>_lr<lr>_s<seed> -> "T"; S runs with tag 'native' (S_R2_e75_lr<lr>_native_s<seed>) ->
    "Snat" (otherwise they would collide with the aligned S label "S");
  * model "SD" (displacement-supervised StructGNN, eaai2_sgdisp_L.register_SD, width from sd_meta.json); SD_R2_* -> "SD";
  * comparisons "L-T", "L-Snat" and "L-SD" appended to the protocol list (used only when both labels are present).

  python code/eaai2_posttrainx_L.py --runs RUNLIST --out eaai_v2/results/posttrain_dev_batch2 --device cuda [...]
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eaai2_gt_validate_L as GV  # noqa: E402
import eaai2_posttrain_L as PT  # noqa: E402
import eaai2_freeze_L as FR  # noqa: E402

_label_of = PT.label_of


def label_of(run):
    lab = _label_of(run)
    rid = os.path.basename(os.path.normpath(run))
    if "_native_s" in rid and lab.startswith("S"):
        lab = "Snat" + lab[1:]
    return lab


def main():
    argv = sys.argv[1:]
    runs = FR.read_runs(argv[argv.index("--runs") + 1]) if "--runs" in argv else []
    t_runs = [r for r in runs if os.path.exists(os.path.join(r, "t_meta.json"))]
    hps = [json.dumps(GV.t_hp_of(r), sort_keys=True) for r in t_runs]
    assert len(set(hps)) <= 1, f"T runs with different hyper-parameters in one list: {set(hps)}"
    GV.register_T(GV.t_hp_of(t_runs[0]) if t_runs else None)
    sd = [json.load(open(os.path.join(r, "sd_meta.json")))["hidden"] for r in runs if os.path.exists(os.path.join(r, "sd_meta.json"))]
    assert len(set(sd)) <= 1, f"SD runs with different widths in one list: {set(sd)}"
    import eaai2_sgdisp_L as SDM
    SDM.register_SD(sd[0] if sd else SDM.SD_HIDDEN)
    PT.BASE_LABEL.setdefault("T_R2", "T"); PT.BASE_LABEL.setdefault("SD_R2", "SD")
    PT.label_of = label_of
    for c in ("L-T", "L-Snat", "L-SD"):
        if c not in PT.COMPARE: PT.COMPARE.append(c)
    PT.main()


if __name__ == "__main__":
    main()
