"""gv20 file-format compatibility test (loading only, NO training); arch19v2_compat_L procedure for girder2 / vier2.
1. pilot_L/gv20/data/compat_root/: sprint_x_{girder,vierendeel}{,_het}/{truss_train,truss_test_audit} -> the gv20 pilot dirs;
   sprint_x_arch{,_het} -> the existing corpora in /home/kewei/FEA (read-only use).
2. code/eaai_train_L.py --model L --sampler R0 --hashcheck --n_train 4 --n_test 4 (CPU; data preparation only: real_force_L
   load + --aug FE-relabelled section copies + --loadaug multi-load relabelling + test FE, patched vs unpatched prefix hash).
3. Direct checks on every pilot file: key set / dtypes / ranks vs an existing file of the same family and variant,
   real_force_L.load, Deck (lines, loadable), check_original (stored pattern recovered), eaai_loads_L R1 draws with the
   family P_RANGE and with arch19v2_loads_L design-tied range, build_multiload_L.cases / arch19v2_loads_L.cases, and one
   forward pass of an UNTRAINED GNNLoadLin on CPU (shape / finiteness).
-> pilot_L/gv20/compat.json
"""
import glob, json, os, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
Y2R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = f"{Y2R}/pilot_L/gv20/data"; ROOT = f"{D}/compat_root"
TAG = {"girder": "girder2", "vierendeel": "vier2"}


def build_root():
    os.makedirs(ROOT, exist_ok=True)
    for het in ("", "_het"):
        for fam, tg in TAG.items():
            d = f"{ROOT}/sprint_x_{fam}{het}"; os.makedirs(d, exist_ok=True)
            for sp in ("truss_train", "truss_test_audit"):
                l = f"{d}/{sp}"
                if not os.path.islink(l): os.symlink(f"{D}/sprint_x_{tg}{het}/pilot", l)
        l = f"{ROOT}/sprint_x_arch{het}"
        if not os.path.islink(l): os.symlink(f"/home/kewei/FEA/sprint_x_arch{het}", l)


def main():
    build_root(); out = {}
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    cmd = [sys.executable, f"{Y2R}/code/eaai_train_L.py", "--model", "L", "--sampler", "R0", "--seed", "0", "--hashcheck",
           "--n_train", "4", "--n_test", "4", "--root", ROOT, "--out", f"{Y2R}/pilot_L/gv20/compat_hashcheck"]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=Y2R)
    out["hashcheck_returncode"] = r.returncode; out["hashcheck_tail"] = (r.stdout + r.stderr)[-3000:]
    hp = f"{Y2R}/pilot_L/gv20/compat_hashcheck/hashcheck.json"
    if os.path.exists(hp): out["hashcheck"] = json.load(open(hp))
    import diag10_common_L as C, loadcases_L as LC, eaai_loads_L as EL, build_multiload_L as BM, arch19v2_loads_L as VL, torch
    import models_loadlin_L as LL
    torch.manual_seed(0); m = LL.GNNLoadLin(d=256).eval(); rows = []
    for fam, tg in TAG.items():
        for het in ("", "_het"):
            rf = np.load(sorted(glob.glob(f"/home/kewei/FEA/sprint_x_{fam}{het}/truss_train/*.npz"))[0])
            for f in sorted(glob.glob(f"{D}/sprint_x_{tg}{het}/pilot/*.npz")):
                z = np.load(f)
                miss = sorted(set(rf.files) - set(z.files)); extra = sorted(set(z.files) - set(rf.files))
                bad = [k for k in rf.files if k in z.files and (z[k].dtype != rf[k].dtype or z[k].ndim != rf[k].ndim or z[k].shape[1:] != rf[k].shape[1:])]
                b = C.load(f); dk = LC.Deck(b.pos.numpy(), b.bc_mask_dof.numpy()); co = LC.check_original(dk, b.load_vec.numpy())
                rs = np.random.default_rng(0); kinds = [EL.sample_train(dk, rs, LC.P_RANGE[fam], "R1")[1]["kind"] for _ in range(20)]
                kinds2 = [VL.sample_train(dk, rs, z, "R1")[1]["kind"] for _ in range(20)]
                fz, kk, _ = BM.cases(dk, co[0], fam, np.random.default_rng(1)); fz2, _, _ = VL.cases(dk, co[0], z, np.random.default_rng(1))
                meta = json.loads(str(z["gv20_meta"]))
                row = dict(fam=fam, file=os.path.basename(f), het=bool(het), missing=miss, extra=extra, bad_dtype_shape=bad, n_lines=len(dk.lines),
                           n_loadable=int(dk.loadable.sum()), P_fit_rel=float(abs(co[0] - meta["params"]["P"]) / co[0]), pattern_resid=co[3],
                           loaded_ok=co[4], n_cases=len(fz), n_cases_v2=len(fz2), r1_kinds=sorted(set(kinds) | set(kinds2)),
                           dead_nonzero_nondeck=int(((np.abs(z["dead_load_vec"][:, 2]) > 0) & ~dk.loadable).sum()))
                if sum(1 for r_ in rows if r_["fam"] == fam and "forward_shapes" in r_) < 2:
                    with torch.no_grad():
                        B = C.collate([b]); o = m.forward_all(B)
                    row["forward_shapes"] = [list(o["truss"].shape), list(o["beam"].shape)]
                    row["forward_finite"] = bool(torch.isfinite(o["truss"]).all() and torch.isfinite(o["beam"]).all())
                rows.append(row)
    for fam in TAG:
        R = [r_ for r_ in rows if r_["fam"] == fam]
        out[fam] = dict(files=len(R), all_keys_present=all(not r_["missing"] for r_ in R), missing_examples=[r_["missing"] for r_ in R if r_["missing"]][:2],
                        extra_keys_homog=next(r_["extra"] for r_ in R if not r_["het"]), extra_keys_het=next(r_["extra"] for r_ in R if r_["het"]),
                        any_bad_dtype_shape=[r_ for r_ in R if r_["bad_dtype_shape"]][:3], n_lines=sorted(set(r_["n_lines"] for r_ in R)),
                        loaded_ok_all=all(r_["loaded_ok"] for r_ in R), P_fit_rel_max=max(r_["P_fit_rel"] for r_ in R),
                        pattern_resid_max=max(r_["pattern_resid"] for r_ in R), n_cases=sorted(set(r_["n_cases"] for r_ in R)),
                        n_cases_v2=sorted(set(r_["n_cases_v2"] for r_ in R)), r1_kinds=sorted(set(k for r_ in R for k in r_["r1_kinds"])),
                        forward=[dict(file=r_["file"], shapes=r_["forward_shapes"], finite=r_["forward_finite"]) for r_ in R if "forward_shapes" in r_])
    json.dump(out, open(f"{Y2R}/pilot_L/gv20/compat.json", "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in out.items() if k != "hashcheck_tail"}, indent=1, default=str)); print(out["hashcheck_tail"][-1500:])


if __name__ == "__main__":
    main()
