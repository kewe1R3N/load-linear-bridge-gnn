"""Write code/manifest_K.json: the 45 runs of PREREG_Y2R_K [New arms] (IMPLEMENTATION_NOTES_K G1).
Same run-id scheme and train_y2r.py arguments as make_manifest.py (D1); runs go to y2r/runs/<id>/.
  K1_input        {H, X} x GK, output N   18
  K2_outputP      X x GK, output P         9
  K3_published    X x GD, output N         9
  K4_published_H  H x GD, output N         9   (published design on uniform data; pairs with hypothesis K2)
"""
from __future__ import annotations
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FAMS = ["vierendeel", "arch", "girder"]
SEEDS = [42, 43, 44]
DATA = {"H": "/home/kewei/FEA/sprint_x_{f}", "X": "/home/kewei/FEA/sprint_x_{f}_het"}
LR = {"GK": 1e-3, "GD": 1e-3}
D_HIDDEN = {"GK": 256, "GD": 128}


def run(arm, data, variant, out, fam, seed):
    rid = f"{data}-{variant}-{out}-{fam}-s{seed}"
    a = ["--variant", variant, "--output_form", out, "--member_feats", "1", "--data_dir", DATA[data].format(f=fam),
         "--family", fam, "--data_tag", data, "--seed", str(seed), "--K", "1000", "--lr", str(LR[variant]),
         "--d_hidden", str(D_HIDDEN[variant]), "--n_layers", "5"]
    return dict(id=rid, arm=arm, data=data, variant=variant, output_form=out, family=fam, seed=seed, rank=None,
                n_train=900, lr=LR[variant], args=a, rel_cost=0.4)


def main():
    runs = []
    for fam in FAMS:
        for s in SEEDS:
            for d in ("H", "X"):
                runs.append(run("K1_input", d, "GK", "N", fam, s))
            runs.append(run("K2_outputP", "X", "GK", "P", fam, s))
            runs.append(run("K3_published", "X", "GD", "N", fam, s))
            runs.append(run("K4_published_H", "H", "GD", "N", fam, s))
    ids = [r["id"] for r in runs]
    old = {r["id"] for r in json.load(open(HERE / "manifest.json"))["runs"]}
    assert len(runs) == 45 and len(set(ids)) == 45 and not (set(ids) & old)
    cnt = {}
    for r in runs:
        cnt[r["arm"]] = cnt.get(r["arm"], 0) + 1
    assert cnt == {"K1_input": 18, "K2_outputP": 9, "K3_published": 9, "K4_published_H": 9}, cnt
    sha = (HERE.parents[1] / "PREREG_Y2R_K.sha256").read_text().split()[0]
    out = HERE / "manifest_K.json"
    json.dump({"prereg": "PREREG_Y2R_K.md", "prereg_sha256": sha, "parent_prereg_sha256":
               "45cad92a29f7239ba909d3bbc87ab927f0efde0438784d4c2d811b0b4d0a4b32",
               "n_runs": len(runs), "per_arm": cnt, "runs": runs}, open(out, "w"), indent=1)
    print(f"wrote {out}: {len(runs)} runs {cnt}")


if __name__ == "__main__":
    main()
