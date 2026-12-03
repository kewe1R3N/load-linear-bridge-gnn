"""Post hoc reporting tables from the sealed statistics (new file; reads stats_test.json only, computes nothing new).
Writes a markdown file with, for env_sw_both: every model (mean over seeds, per seed), every comparison with L (relative
reduction = (mean-over-seeds P90 of control - that of L) / that of control; 95 % paired bootstrap over test geometries),
per seed and per family.   python code/eaai2_posthoc_tables_L.py <stats_test.json> <out.md>"""
import json, sys
d = json.load(open(sys.argv[1])); M = d["metrics"]["env_sw_both"]; out = []; W = out.append
G = ("het_all", "homog_all"); FAM = [g for g in M if not g.endswith("_all")]
f4 = lambda x: f"{x:.4f}"; pc = lambda x: f"{100 * x:.1f}"  # noqa: E731
W(f"# Sealed test, envelope sw_both: full tables (post hoc extraction from stats_test.json, mode {d['mode']})\n")
W(f"{d['n_geometries']} test geometries per set ({d['n_geometries_per_family']}), {d['nboot']} bootstrap replicates; {d['note']}.\n")
W("## 1. Models: P90, mean over seeds [95 % interval] and per seed (het / homog)\n\n| model | seeds | het mean | het per seed | homog mean | homog per seed |\n|---|---|---|---|---|---|")
for m, v in M["het_all"]["per_model"].items():
    row = [m]
    for g in G:
        pm = M[g]["per_model"][m]
        if g == G[0]: row.append(str(len(pm["seeds"])))
        row += [f"{f4(pm['mean'])} [{f4(pm['mean_ci95'][0])}, {f4(pm['mean_ci95'][1])}]", ", ".join(f4(x) for x in pm["seeds"].values())]
    W("| " + " | ".join(row) + " |")
W("\n## 2. Comparisons A-B: relative reduction of A against B, % (het / homog)\n\n| comparison | paired seeds | het mean [95 %] | het per seed | homog mean [95 %] | homog per seed |\n|---|---|---|---|---|---|")
for c in M["het_all"]["compare"]:
    row = [c]
    for g in G:
        x = M[g]["compare"][c]; mo = x.get("mean_over_seeds")
        if g == G[0]: row.append(str(len(x.get("paired_seeds", []))))
        row.append(f"{pc(mo['rel_reduction'])} [{pc(mo['rel_reduction_ci95'][0])}, {pc(mo['rel_reduction_ci95'][1])}]" if mo else "n/a")
        row.append(", ".join(pc(s["rel_reduction"]) for s in x.get("per_seed", {}).values()))
    W("| " + " | ".join(row) + " |")
W("\n## 3. Per family, 150 epochs: P90 mean over seeds and reduction of L against N, T, G, U (%)\n\n| set | L | N | T | G | U | L vs N [95 %] | L vs T | L vs G | L vs U |\n|---|---|---|---|---|---|---|---|---|---|")
for g in list(G) + sorted(FAM):
    pm = M[g]["per_model"]; cp = M[g]["compare"]
    def r(c, ci=False):
        mo = cp[c]["mean_over_seeds"]; s = pc(mo["rel_reduction"])
        return s + (f" [{pc(mo['rel_reduction_ci95'][0])}, {pc(mo['rel_reduction_ci95'][1])}]" if ci else "")
    W(f"| {g} | " + " | ".join(f4(pm[k + '_e150']["mean"]) for k in "LNTGU") + f" | {r('L_e150-N_e150', True)} | {r('L_e150-T_e150', True)} | {r('L_e150-G_e150', True)} | {r('L_e150-U_e150', True)} |")
open(sys.argv[2], "w").write("\n".join(out) + "\n"); print("\n".join(out))
