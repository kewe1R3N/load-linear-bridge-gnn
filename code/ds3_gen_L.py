"""ds3 generation driver -> /home/kewei/FEA_ds3 (new root; FEA_ds2 untouched). New file: ds2full_gen_L is imported unchanged and
its module constants are re-pointed in this process (root, seeds, splits, generator = ds3_girder_L). Girder family only.
Splits: truss_train 750 (seed base 9_700_000_000), truss_test_audit 200 (+1e7): development data, nothing sealed.
Acceptance rule, staging, manifests, hashes: ds2full_gen_L.   usage: ds3_gen_L.py [--nproc 24]"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds2full_gen_L as D


def gen_fns(fam):
    import ds3_girder_L as M3
    return M3.design, M3.build, M3.het


D.ROOT = "/home/kewei/FEA_ds3"; D.STAGE = f"{D.ROOT}/_staging"; D.FAM_BASE = {"girder": 9_700_000_000}
D.SPLITS = {"truss_train": (0, 750), "truss_test_audit": (10_000_000, 200)}; D.SEALED = (); D.MARGIN = {"girder": 1.05}; D.gen_fns = gen_fns
if __name__ == "__main__":
    sys.argv = [sys.argv[0], "--fams", "girder", "--splits", "truss_train,truss_test_audit", "--code_version", "ds3"] + sys.argv[1:]
    D.main()
