"""Write code/manifest.json: the 153 runs of PREREG_Y2R [Arms] (IMPLEMENTATION_NOTES D1)."""
from __future__ import annotations
import json
from pathlib import Path

FAMS = ["vierendeel", "arch", "girder"]
SEEDS = [42, 43, 44]
DATA = {"H": "/home/kewei/FEA/sprint_x_{f}", "X": "/home/kewei/FEA/sprint_x_{f}_het"}
LR = {"G": 1e-3, "TL": 1e-3, "TE": 1e-3, "TF": 3e-4, "TS": 3e-4}
DEFAULT_RANK = 16


def run(arm, data, variant, out, fam, seed, rank=None, n_train=None):
    rid = f"{data}-{variant}-{out}-{fam}-s{seed}" + (f"-r{rank}" if rank else "") + (f"-n{n_train}" if n_train else "")
    a = ["--variant", variant, "--output_form", out, "--member_feats", "1", "--data_dir", DATA[data].format(f=fam),
         "--family", fam, "--data_tag", data, "--seed", str(seed), "--K", "1000", "--lr", str(LR[variant])]
    if variant in ("TL", "TE"):
        r = rank or DEFAULT_RANK
        a += ["--rank", str(r), "--alpha", str(2.0 * r)]
    if n_train:
        a += ["--n_train", str(n_train)]
    cost = (0.4 if variant == "G" else 1.0) * (0.45 if n_train else 1.0)   # relative wall (for ordering only)
    return dict(id=rid, arm=arm, data=data, variant=variant, output_form=out, family=fam, seed=seed,
                rank=(rank or DEFAULT_RANK) if variant in ("TL", "TE") else None, n_train=n_train or 900,
                lr=LR[variant], args=a, rel_cost=cost)


def main():
    runs = []
    for fam in FAMS:
        for s in SEEDS:
            for d in ("H", "X"):
                for v in ("G", "TL", "TE", "TF", "TS"):
                    runs.append(run("1_main", d, v, "N", fam, s))
            for v in ("G", "TL", "TF"):
                runs.append(run("2_output_P", "X", v, "P", fam, s))
            for r in (DEFAULT_RANK // 4, DEFAULT_RANK * 4):
                runs.append(run("3_lora_rank", "X", "TL", "N", fam, s, rank=r))
            for v in ("G", "TF"):
                runs.append(run("4_data_size", "X", v, "N", fam, s, n_train=300))
    ids = [r["id"] for r in runs]
    assert len(runs) == 153 and len(set(ids)) == 153, (len(runs), len(set(ids)))
    cnt = {}
    for r in runs:
        cnt[r["arm"]] = cnt.get(r["arm"], 0) + 1
    assert cnt == {"1_main": 90, "2_output_P": 27, "3_lora_rank": 18, "4_data_size": 18}, cnt
    out = Path(__file__).resolve().parent / "manifest.json"
    json.dump({"prereg_sha256": "45cad92a29f7239ba909d3bbc87ab927f0efde0438784d4c2d811b0b4d0a4b32",
               "n_runs": len(runs), "per_arm": cnt, "runs": runs}, open(out, "w"), indent=1)
    print(f"wrote {out}: {len(runs)} runs {cnt}")


if __name__ == "__main__":
    main()
