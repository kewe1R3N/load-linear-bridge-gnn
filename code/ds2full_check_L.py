"""ds2 FULL: check suite on the TRAIN and DEVELOPMENT splits of /home/kewei/FEA_ds2 only (never the sealed splits), with the
unchanged ds2_check_L.run (identical definitions to the pilot). Sets: old_homog / old_het = /home/kewei/FEA dev [0:100] (as the
pilot), train_homog / train_het = truss_train[::5] (300), dev_homog / dev_het = truss_test_audit (all 400).
-> pilot_L/ds2/full_raw/<fam>_<set>_<k>.pkl ; usage: ds2full_check_L.py fam [nproc=24]
"""
import glob, os, sys
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds2_check_L as DC
import diag10_common_L as C

ROOT = "/home/kewei/FEA_ds2"; DC.RAW = f"{DC.Y2R}/pilot_L/ds2/full_raw"
SETS = ["old_homog", "old_het", "train_homog", "train_het", "dev_homog", "dev_het"]
_old = DC.files


def files(fam, st):
    if st.startswith("old"): return _old(fam, st)
    sp, v = st.rsplit("_", 1); d = f"{ROOT}/sprint_x_{fam}{'_het' if v == 'het' else ''}"
    assert sp in ("train", "dev")                                                # sealed splits are never listed here
    if sp == "train": return sorted(glob.glob(f"{d}/truss_train/*.npz"))[::5]
    return sorted(glob.glob(f"{d}/truss_test_audit/*.npz"))


DC.files = files

if __name__ == "__main__":
    C.set_threads(1); fam = sys.argv[1]; npr = int(sys.argv[2]) if len(sys.argv) > 2 else 24
    jobs = [(fam, s, k) for s in SETS for k in range(len(files(fam, s)))]
    with Pool(npr, maxtasksperchild=40) as P:
        for _ in P.imap_unordered(DC.run, jobs, chunksize=2): pass
