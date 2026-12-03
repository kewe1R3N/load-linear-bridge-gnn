"""EAAI v2, EXPLORATORY development analysis: decision-level measures for the 150-epoch runs.

Thin wrapper around code/eaai2_decision_L.py (not edited): only the run discovery is replaced, so that the prediction chunks
of the extension directories are read. All definitions and the computation are those of eaai2_decision_L.py.

  python code/eaai2_decision150_L.py --labels L_e150,N_e150,T_e150,U_e150 --out eaai_v2/results/decision_dev_e150
"""
import glob, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eaai2_decision_L as D  # noqa: E402

DIRS = [os.path.join(D.Y2R, "eaai_v2/results", d) for d in ("posttrain_dev_ext", "posttrain_dev_ext2")]
D.ORDER = D.ORDER + ["L_e150", "Lutil_e150", "L_R1_e150", "L_R0_e150", "N_e150", "T_e150", "F_e150", "U_e150", "G_e150",
                     "Lloc_e150", "Lglob_e150", "N_R0", "N_R0_e150"]


def runs(labels):
    R, seen = [], set()
    for d in DIRS:
        for s in json.load(open(os.path.join(d, "selection_batch2.json"))):
            key = (s["label"], int(s["seed"]))
            if key in seen or (labels and s["label"] not in labels): continue
            fs = sorted(glob.glob(os.path.join(d, "predictions_chunks", f"{s['label']}_s{s['seed']}__*.npz")))
            fs = [f for f in fs if re.match(rf"{re.escape(s['label'])}_s{s['seed']}__test_(homog|het)_[a-z]+\.npz$", os.path.basename(f))]
            if len(fs) == 6: R.append((s["label"], int(s["seed"]), fs)); seen.add(key)
    return sorted(R, key=lambda r: (D.ORDER.index(r[0]) if r[0] in D.ORDER else 99, r[1]))


D.runs = runs
if __name__ == "__main__":
    D.main()
