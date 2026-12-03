"""Held-out girder set from the UNCHANGED extended generator ds3_girder_L (new file, 2026-11-29; plan and reading rule in
eaai_v2/logs/y_20261126/PLAN_HOLDOUT_20261129.md, written before generation). Same mechanism as ds3_gen_L.py: ds2full_gen_L is
imported unchanged and its module constants are re-pointed in this process. New root /home/kewei/FEA_ds3h; one split of 300
bridges, seeds 9_730_000_000 + k (ds3 training: 9_700_000_000 + k, ds3 development: 9_710_000_000 + k).
usage: ds3h_gen_L.py [--nproc 24]"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds2full_gen_L as D


def gen_fns(fam):
    import ds3_girder_L as M3
    return M3.design, M3.build, M3.het


D.ROOT = "/home/kewei/FEA_ds3h"; D.STAGE = f"{D.ROOT}/_staging"; D.FAM_BASE = {"girder": 9_700_000_000}
D.SPLITS = {"truss_test_audit": (30_000_000, 300)}; D.SEALED = (); D.MARGIN = {"girder": 1.05}; D.gen_fns = gen_fns
if __name__ == "__main__":
    sys.argv = [sys.argv[0], "--fams", "girder", "--splits", "truss_test_audit", "--code_version", "ds3"] + sys.argv[1:]
    D.main()
