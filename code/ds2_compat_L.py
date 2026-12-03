"""ds2 file-format compatibility test (loading only, NO training), gv20_compat_L / arch19v2_compat_L procedure, all three families.
1. pilot_L/ds2/data/compat_root[_<girder variant>]/sprint_x_{arch,girder,vierendeel}{,_het}/{truss_train,truss_test_audit} -> ds2 pilot dirs.
2. code/eaai_train_L.py --model L --sampler R0 --hashcheck --n_train 4 --n_test 4 on that root (once per girder variant).
3. Direct checks on every ds2 file: key set / dtypes / ranks vs an existing file of the same family and variant; ds2 key set
   identical across families; real_force_L.load; Deck; check_original; eaai_loads_L R1 draws (family P_RANGE) and
   ds2_loads_L draws (design-tied, also with the optional 'lines' kind); build_multiload_L.cases / ds2_loads_L.cases; untrained
   GNNLoadLin forward pass on 2 files per set. -> pilot_L/ds2/compat.json
"""
import glob, json, os, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
Y2R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = f"{Y2R}/pilot_L/ds2/data"
SETS = {"arch": ["ds2_arch"], "girder": ["ds2_girder_uni", "ds2_girder_zone"], "vierendeel": ["ds2_vier"]}


def build_root(gv):
    root = f"{D}/compat_root_{gv}"
    for fam in SETS:
        src = {"arch": "ds2_arch", "vierendeel": "ds2_vier", "girder": f"ds2_girder_{gv}"}[fam]
        for het in ("", "_het"):
            d = f"{root}/sprint_x_{fam}{het}"; os.makedirs(d, exist_ok=True)
            for sp in ("truss_train", "truss_test_audit"):
                l = f"{d}/{sp}"
                if not os.path.islink(l): os.symlink(f"{D}/{src}{het}/pilot", l)
    return root


def main():
    out = {}; env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    for gv in ("uni", "zone"):
        root = build_root(gv); o = f"{Y2R}/pilot_L/ds2/compat_hashcheck_{gv}"
        cmd = [sys.executable, f"{Y2R}/code/eaai_train_L.py", "--model", "L", "--sampler", "R0", "--seed", "0", "--hashcheck",
               "--n_train", "4", "--n_test", "4", "--root", root, "--out", o]
        r = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=Y2R)
        out[f"hashcheck_{gv}"] = dict(returncode=r.returncode, tail=(r.stdout + r.stderr)[-1500:],
                                      result=json.load(open(f"{o}/hashcheck.json")) if os.path.exists(f"{o}/hashcheck.json") else None)
    import diag10_common_L as C, loadcases_L as LC, eaai_loads_L as EL, build_multiload_L as BM, ds2_loads_L as DL, torch
    import models_loadlin_L as LL
    torch.manual_seed(0); m = LL.GNNLoadLin(d=256).eval(); keysets = {}
    for fam, sets in SETS.items():
        for sn in sets:
            for het in ("", "_het"):
                rf = np.load(sorted(glob.glob(f"/home/kewei/FEA/sprint_x_{fam}{het}/truss_train/*.npz"))[0]); rows = []
                for i, f in enumerate(sorted(glob.glob(f"{D}/{sn}{het}/pilot/*.npz"))):
                    z = np.load(f)
                    miss = sorted(set(rf.files) - set(z.files)); extra = sorted(set(z.files) - set(rf.files))
                    bad = [k for k in rf.files if k in z.files and (z[k].dtype != rf[k].dtype or z[k].ndim != rf[k].ndim or
                                                                    (z[k].ndim > 1 and z[k].shape[0] not in (2,) and z[k].shape[1:] != rf[k].shape[1:]))]
                    b = C.load(f); dk = LC.Deck(b.pos.numpy(), b.bc_mask_dof.numpy()); co = LC.check_original(dk, b.load_vec.numpy())
                    rs = np.random.default_rng(0); kinds = [EL.sample_train(dk, rs, LC.P_RANGE[fam], "R1")[1]["kind"] for _ in range(10)]
                    kinds += [DL.sample_train(dk, rs, z, "R1", p_lines=0.3)[1]["kind"] for _ in range(20)]
                    fz, _, _ = BM.cases(dk, co[0], fam, np.random.default_rng(1)); fz2, _, _ = DL.cases(dk, co[0], z, np.random.default_rng(1))
                    meta = json.loads(str(z["ds2_meta"]))
                    row = dict(file=os.path.basename(f), missing=miss, extra=extra, bad=bad, n_lines=len(dk.lines), P_fit_rel=float(abs(co[0] - meta["params"]["P"]) / co[0]),
                               pattern_resid=co[3], loaded_ok=co[4], n_cases=len(fz), n_cases_ds2=len(fz2), kinds=sorted(set(kinds)))
                    if i < 2:
                        with torch.no_grad():
                            o = m.forward_all(C.collate([b]))
                        row["forward_finite"] = bool(torch.isfinite(o["truss"]).all() and torch.isfinite(o["beam"]).all())
                    rows.append(row)
                keysets[f"{sn}{het}"] = rows[0]["extra"]
                out[f"{sn}{het}"] = dict(files=len(rows), all_keys_present=all(not r["missing"] for r in rows), any_bad_dtype=[r for r in rows if r["bad"]][:2],
                                         extra_keys=rows[0]["extra"], n_lines=sorted(set(r["n_lines"] for r in rows)), loaded_ok_all=all(r["loaded_ok"] for r in rows),
                                         P_fit_rel_max=max(r["P_fit_rel"] for r in rows), pattern_resid_max=max(r["pattern_resid"] for r in rows),
                                         n_cases=sorted(set(r["n_cases"] for r in rows)), n_cases_ds2=sorted(set(r["n_cases_ds2"] for r in rows)),
                                         kinds=sorted(set(k for r in rows for k in r["kinds"])), forward_finite=all(r.get("forward_finite", True) for r in rows))
    base = set(keysets["ds2_vier"]) - {"beam_role", "member_role", "ds2_zone"}
    out["neutral_keyset_identical_across_families"] = {k: sorted(set(v) - {"beam_role", "member_role", "ds2_zone"} ^ base) for k, v in keysets.items()}
    json.dump(out, open(f"{Y2R}/pilot_L/ds2/compat.json", "w"), indent=1, default=str)
    print(json.dumps({k: (v if not isinstance(v, dict) or "tail" not in v else {kk: vv for kk, vv in v.items() if kk != "tail"}) for k, v in out.items()}, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
