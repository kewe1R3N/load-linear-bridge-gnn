"""nl17 compact tables (DEVELOPMENT SET, EXPLORATORY, arches only, 40 structures, no training) from pilot_L/nl17/analysis.pkl
-> pilot_L/nl17/compact.md. Per structure: 'd13' = worst over the 8 diag13 families (c15/c40/c100/ax2 x alpha 0/1), 'env' = sw_both
envelope; 'stable' selection as nl17_analyse_L. Cells: P90 / median over structures with a value (n)."""
import os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nl17_common_L as N
D13 = ["c15_a0", "c15_a1", "c40_a0", "c40_a1", "c100_a0", "c100_a1", "ax2_a0", "ax2_a1"]
KEYS = ["rel0.25", "rel0.5", "rel0.75", "abs0.2", "abs0.3", "abs0.6", "abs0.8", "abs1.0"]


def cell(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return f"{np.quantile(v, .9):.3f} / {np.median(v):.3f} ({len(v)})" if len(v) else "- (0)"


def main():
    S = pickle.load(open(f"{N.OUT}/analysis.pkl", "rb"))["S"]; out = []
    W = out.append
    W("# nl17 compact tables (DEVELOPMENT SET, EXPLORATORY, arches only, 40 structures, no training)\n")
    for sel in ("stable", "all"):
        W(f"\n## Governing error vs nonlinear truth ({sel} cases): P90 / median (n structures)\n")
        W("| level | group | load | (i) H(D+L) | (ii) q_NL(D)+H_t L | (iii) q_NL(D)+H L | zero-shot q_NL(D)+Hhat L | zero-shot Hhat(D+L) | ref: Hhat vs LINEAR truth | live-increment err (ii) | median amp |")
        W("|---|---|---|---|---|---|---|---|---|---|---|")
        for k in KEYS:
            for g in N.GROUPS:
                R = [r for r in S if r["ts"] == g and r["key"] == k and r["dead_ok"]]
                for ld in ("env", "d13"):
                    def val(r, p):
                        if ld == "env": return r[f"{sel}|sw_both|{p}"]
                        v = [r[f"{sel}|{fm}|{p}"] for fm in D13]; v = [x for x in v if np.isfinite(x)]
                        return max(v) if v else np.nan
                    amp = [val(r, "amp") for r in R]
                    W(f"| {k} | {g} | {ld} | " + " | ".join(cell([val(r, p) for r in R]) for p in ("lin", "tan", "dsl", "zs_dsl", "zs_lin", "zs_vs_lin", "inc_tan"))
                      + f" | {np.nanmedian(amp) if np.isfinite(amp).any() else np.nan:.3f} |")
    open(f"{N.OUT}/compact.md", "w").write("\n".join(out) + "\n"); print("\n".join(out))


if __name__ == "__main__":
    main()
