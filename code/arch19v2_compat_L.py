"""arch19 v2 copy of arch19_compat_L.py (paths -> pilot_L/arch19/v2, hashcheck with R0 = identity check).
arch19 file-format compatibility test (loading only, NO training).
1. Builds pilot_L/arch19/v2/data/compat_root/ with symlinks: sprint_x_arch{,_het}/{truss_train,truss_test_audit} -> the arch2
   pilot dirs; sprint_x_{vierendeel,girder}{,_het} -> the existing corpora in /home/kewei/FEA (read-only use).
2. Runs the formal entry point's data path unchanged: code/eaai_train_L.py --model L --sampler R1 --hashcheck --n_train 4
   --n_test 4 (CPU; stops after data preparation = real_force_L load + --aug 3 FE-relabelled section copies + --loadaug 1
   multi-load relabelling + test-set FE; then repeats it on the unpatched real_force_L prefix and compares the hashes).
3. Direct checks on every pilot file: key set / dtypes / shapes equal to an existing arch file, real_force_L.load, Deck
   (deck lines, loadable count), check_original (stored pattern recovered), eaai_loads_L R1 draws, build_multiload_L.cases,
   and one forward pass of an UNTRAINED GNNLoadLin on CPU (shape check only).
-> pilot_L/arch19/v2/compat.json
"""
import glob, json, os, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
Y2R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = f"{Y2R}/pilot_L/arch19/v2/data"; ROOT = f"{D}/compat_root"


def build_root():
    os.makedirs(ROOT, exist_ok=True)
    for het in ("", "_het"):
        d = f"{ROOT}/sprint_x_arch{het}"; os.makedirs(d, exist_ok=True)
        for sp in ("truss_train", "truss_test_audit"):
            l = f"{d}/{sp}"
            if not os.path.islink(l): os.symlink(f"{D}/sprint_x_arch2{het}/pilot", l)
        for fam in ("vierendeel", "girder"):
            l = f"{ROOT}/sprint_x_{fam}{het}"
            if not os.path.islink(l): os.symlink(f"/home/kewei/FEA/sprint_x_{fam}{het}", l)


def main():
    build_root(); out = {}
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    cmd = [sys.executable, f"{Y2R}/code/eaai_train_L.py", "--model", "L", "--sampler", "R0", "--seed", "0", "--hashcheck",
           "--n_train", "4", "--n_test", "4", "--root", ROOT, "--out", f"{Y2R}/pilot_L/arch19/v2/compat_hashcheck"]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=Y2R)
    out["hashcheck_returncode"] = r.returncode; out["hashcheck_tail"] = (r.stdout + r.stderr)[-3000:]
    hp = f"{Y2R}/pilot_L/arch19/v2/compat_hashcheck/hashcheck.json"
    if os.path.exists(hp): out["hashcheck"] = json.load(open(hp))
    # direct checks
    import diag10_common_L as C, loadcases_L as LC, eaai_loads_L as EL, build_multiload_L as BM, torch
    ref = np.load(sorted(glob.glob("/home/kewei/FEA/sprint_x_arch_het/truss_train/*.npz"))[0])
    refh = np.load(sorted(glob.glob("/home/kewei/FEA/sprint_x_arch/truss_train/*.npz"))[0])
    import models_loadlin_L as LL
    torch.manual_seed(0); m = LL.GNNLoadLin(d=256).eval()
    rows = []
    for het in ("", "_het"):
        for f in sorted(glob.glob(f"{D}/sprint_x_arch2{het}/pilot/*.npz")):
            z = np.load(f); rf = ref if het else refh
            miss = sorted(set(rf.files) - set(z.files)); extra = sorted(set(z.files) - set(rf.files))
            bad = [k for k in rf.files if k in z.files and (z[k].dtype != rf[k].dtype or z[k].ndim != rf[k].ndim or z[k].shape[1:] != rf[k].shape[1:])]
            b = C.load(f); dk = LC.Deck(b.pos.numpy(), b.bc_mask_dof.numpy()); co = LC.check_original(dk, b.load_vec.numpy())
            rs = np.random.default_rng(0); kinds = [EL.sample_train(dk, rs, LC.P_RANGE["arch"], "R1")[1]["kind"] for _ in range(20)]
            fz, kk, _ = BM.cases(dk, co[0], "arch", np.random.default_rng(1))
            row = dict(file=os.path.basename(f), het=bool(het), missing=miss, extra=extra, bad_dtype_shape=bad, n_lines=len(dk.lines),
                       n_loadable=int(dk.loadable.sum()), P_fit_rel=float(abs(co[0] - json.loads(str(z["arch2_meta"]))["params"]["P"]) / co[0]),
                       pattern_resid=co[3], loaded_ok=co[4], n_cases=len(fz), r1_kinds=sorted(set(kinds)))
            if len(rows) < 4:
                with torch.no_grad():
                    B = C.collate([b]); B.load_vec = B.load_vec; o = m.forward_all(B)
                row["forward_shapes"] = [list(o["truss"].shape), list(o["beam"].shape)]
                row["forward_finite"] = bool(torch.isfinite(o["truss"]).all() and torch.isfinite(o["beam"]).all())
            rows.append(row)
    out["files"] = len(rows)
    out["all_keys_present"] = all(not r["missing"] for r in rows); out["extra_keys"] = rows[0]["extra"]
    out["any_bad_dtype_shape"] = [r for r in rows if r["bad_dtype_shape"]][:3]
    out["n_lines"] = sorted(set(r["n_lines"] for r in rows)); out["loaded_ok_all"] = all(r["loaded_ok"] for r in rows)
    out["P_fit_rel_max"] = max(r["P_fit_rel"] for r in rows); out["pattern_resid_max"] = max(r["pattern_resid"] for r in rows)
    out["n_cases"] = sorted(set(r["n_cases"] for r in rows)); out["r1_kinds"] = sorted(set(k for r in rows for k in r["r1_kinds"]))
    out["forward"] = [dict(file=r["file"], shapes=r["forward_shapes"], finite=r["forward_finite"]) for r in rows if "forward_shapes" in r]
    json.dump(out, open(f"{Y2R}/pilot_L/arch19/v2/compat.json", "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in out.items() if k != "hashcheck_tail"}, indent=1, default=str)); print(out["hashcheck_tail"][-800:])


if __name__ == "__main__":
    main()
