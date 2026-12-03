"""stab18 analysis (DEVELOPMENT SET, EXPLORATORY): raw/*.pkl, nl/*.pkl, brace.pkl, nl17 raw -> tables.md, results.json, fig/."""
import glob, json, os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stab18_common_L as S
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = S.OUT; FIG = S.FIG; os.makedirs(FIG, exist_ok=True)
T = []; J = {}


def q(v, ps=(0, 10, 50, 90, 100)):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return " / ".join(f"{np.percentile(v, p):.3g}" for p in ps) if len(v) else "-"


def load(ts, nsub):
    return [pickle.load(open(p, "rb")) for p in sorted(glob.glob(f"{OUT}/raw/{ts}_*_n{nsub}.pkl"), key=lambda p: int(p.split("_")[-2]))]


def row(*c): T.append("| " + " | ".join(str(x) for x in c) + " |")


def main():
    R = {ts: load(ts, 4) for ts in ("homog_arch", "het_arch")}
    R1 = {ts: {r["gi"]: r for r in load(ts, 1)} for ts in ("homog_arch", "het_arch")}
    T.append("# stab18 tables (DEVELOPMENT SET, EXPLORATORY)\n")
    T.append(f"n structures: homog_arch {len(R['homog_arch'])}, het_arch {len(R['het_arch'])} (n_sub = 4); n_sub = 1: "
             f"{len(R1['homog_arch'])} / {len(R1['het_arch'])}\n")
    # ---------------- item 1 geometry
    T.append("## Item 1: geometry / sections (min / P10 / median / P90 / max)\n")
    row("quantity", "homog_arch", "het_arch"); row("---", "---", "---")
    for k, lab in (("span", "span [m]"), ("rise_span", "rise / span"), ("n_panels", "panels"), ("width", "rib spacing [m]"),
                   ("width_span", "rib spacing / span"), ("rib_A", "rib A [m2] (median member)"), ("rib_depth", "equiv. depth sqrt(12 I/A) [m]"),
                   ("rib_r", "rib r = sqrt(I/A) [m]"), ("depth_span", "rib depth / span"), ("slend_panel", "L_panel / r"), ("slend_arc", "rib arc length / r"),
                   ("brace_A_over_rib", "bracing A / rib A"), ("hanger_A_over_rib", "hanger A / rib A"), ("n_rib_brace", "rib-plane diagonals"),
                   ("n_tie_brace", "tie-plane diagonals"), ("keS1", "K_e scaled eig 1, stored supports"), ("keS2", "K_e scaled eig 2, stored"),
                   ("keB1", "K_e scaled eig 1, variant B"), ("ltb", "M_cr,LTB(panel) / M_y, J = I (pi sqrt(EG) d / (2 L fy))")):
        vals = []
        for ts in R:
            v = []
            for r in R[ts]:
                g = dict(r["geom"]); g["rise_span"] = g["rise"] / g["span"]; g["width_span"] = g["width"] / g["span"]
                g["depth_span"] = g["rib_depth"] / g["span"]; g["keS1"] = r["ke_ev_S"][0]; g["keS2"] = r["ke_ev_S"][1]; g["keB1"] = r["ke_ev_B"][0]
                g["ltb"] = np.pi * np.sqrt(2.1e11 * 2.1e11 / 2.6) * g["rib_depth"] / (2 * g["L_panel"] * 355e6)
                v.append(g[k])
            vals.append(q(v))
        row(lab, *vals)
    J["n_null_S"] = {ts: [int(r["n_null_S"]) for r in R[ts]] for ts in R}
    J["n_null_B"] = {ts: int(sum(r["n_null_B"] for r in R[ts])) for ts in R}
    T.append(f"\nNull vectors of K_e: stored supports {set(sum(J['n_null_S'].values(), []))} per structure; variant B total {J['n_null_B']}.\n")
    # ---------------- item 2 patterns
    T.append("## Item 2: linearised buckling, u_cr = lambda_cr x u_lin (linear max utilisation of the pattern at buckling)\n")
    T.append("min / P10 / median / P90 / max; M1 (own consistent Kg), n_sub = 4, supports B\n")
    row("pattern", "group", "u_cr", "lambda / lambda_a (load ratio)", "first-mode types", "n u_cr<0.6 / <1 / <2 / <4")
    row(*["---"] * 6)
    UCR = {}
    for p in ("a", "b1", "b2", "b3"):
        for ts in R:
            u = np.array([r["pat"][p]["M1_B"][0] * r["pat"][p]["u_lin"] for r in R[ts]]); UCR[(p, ts)] = u
            lr = np.array([r["pat"][p]["M1_B"][0] / r["pat"]["a"]["M1_B"][0] for r in R[ts]])
            ty = [r["pat"][p]["M1_B_types"][0]["type"] for r in R[ts]]; tc = {t: ty.count(t) for t in sorted(set(ty))}
            row(p, ts, q(u), q(lr), tc, f"{(u < 0.6).sum()} / {(u < 1).sum()} / {(u < 2).sum()} / {(u < 4).sum()} of {len(u)}")
    J["ucr_med"] = {f"{p}_{ts}": float(np.median(v)) for (p, ts), v in UCR.items()}
    # first in-plane mode among 4
    T.append("\nFirst in-plane mode (among the 4 lowest) for pattern a: u_cr_IP / u_cr_1 (n without IP mode among 4 given)\n")
    for ts in R:
        rat = []; nn = 0
        for r in R[ts]:
            pa = r["pat"]["a"]; ip = [k for k, t in enumerate(pa["M1_B_types"]) if t["type"].startswith("IP")]
            if ip: rat.append(pa["M1_B"][ip[0]] / pa["M1_B"][0])
            else: nn += 1
        T.append(f"- {ts}: {q(rat)} (no IP among 4: {nn})")
    # checks
    T.append("\nChecks: stored supports S (penalty on the null vector) vs B, |lambda_S / lambda_B - 1| max; leak ||Kg z||/||Kg|| max; "
             "OpenSees PDelta-differenced Kg vs own string Kg (pattern a) max |ratio - 1|; linear axial forces vs cached H (max rel)\n")
    for ts in R:
        sb = max(abs(r["pat"][p]["M1_S"][0] / r["pat"][p]["M1_B"][0] - 1) for r in R[ts] for p in r["pat"])
        lk = max(r["pat"][p]["leak1_S"] for r in R[ts] for p in r["pat"])
        pd = max(abs(r["pat"]["a"]["M2pd_B"][0] / r["pat"]["a"]["M1string_B"][0] - 1) for r in R[ts])
        pk = max(r["pat"]["a"]["M2pd_vs_string_Kg"] for r in R[ts]); lc = max(r["lin_check"] for r in R[ts])
        st = np.array([r["pat"]["a"]["M1string_B"][0] / r["pat"]["a"]["M1_B"][0] for r in R[ts]])
        T.append(f"- {ts}: S/B {sb:.2e}, leak {lk:.2e}, PDelta vs string lambda {pd:.2e} (Kg entries {pk:.2e}), linear {lc:.2e}; "
                 f"string-Kg / consistent-Kg lambda (pattern a): {q(st)}")
        J[f"checks_{ts}"] = dict(SB=sb, leak=lk, pdelta=pd, lin=lc)
    # n_sub
    T.append("\nMesh: u_cr(a) with n_sub = 1 (nl17 mesh) / n_sub = 4: " + "; ".join(
        f"{ts} {q([R1[ts][r['gi']]['pat']['a']['M1_B'][0] / r['pat']['a']['M1_B'][0] for r in R[ts] if r['gi'] in R1[ts]])}" for ts in R) + "\n")
    # ---------------- item 3 dataset
    T.append("## Item 3: dataset load cases (50 stored dev cases, edit state, + stored generator pattern = 51 per structure)\n")
    row("group", "u_lin all cases", "u_lin per-structure max", "lambda_cr per-structure min (worst case)", "lambda_cr per-structure median case",
        "u at buckling (lambda x u_lin) per-structure min", "worst-case kind")
    row(*["---"] * 7)
    DS = {}
    for ts in R:
        ul = np.concatenate([r["cases"]["u_lin"] for r in R[ts]]); umx = np.array([r["cases"]["u_lin"].max() for r in R[ts]])
        lmin = np.array([r["cases"]["lam_M1"].min() for r in R[ts]]); lmed = np.array([np.median(r["cases"]["lam_M1"]) for r in R[ts]])
        uc = np.array([(r["cases"]["lam_M1"] * r["cases"]["u_lin"]).min() for r in R[ts]])
        kk = [r["cases"]["kinds"][np.argmin(r["cases"]["lam_M1"])] for r in R[ts]]; kc = {t: kk.count(t) for t in sorted(set(kk))}
        row(ts, q(ul), q(umx), q(lmin), q(lmed), q(uc), kc); DS[ts] = dict(lmin=lmin, lmed=lmed, uc=uc, ul=ul, umx=umx)
    T.append("\nCounts of structures with buckling safety factor below 1 / 2 / 4 (M1, linearised):\n")
    row("group", "dataset worst case (min lambda over 51)", "dataset median case", "utilisation-1, pattern a (u_cr)", "utilisation-1, pattern b1",
        "utilisation-1, worst dataset case scaled to u_lin = 1")
    row(*["---"] * 6)
    cnt = lambda v: f"{(v < 1).sum()} / {(v < 2).sum()} / {(v < 4).sum()} of {len(v)}"
    for ts in R:
        row(ts, cnt(DS[ts]["lmin"]), cnt(DS[ts]["lmed"]), cnt(UCR[("a", ts)]), cnt(UCR[("b1", ts)]), cnt(DS[ts]["uc"]))
        J[f"counts_{ts}"] = dict(ds_min=[int((DS[ts]["lmin"] < x).sum()) for x in (1, 2, 4)], ds_med=[int((DS[ts]["lmed"] < x).sum()) for x in (1, 2, 4)],
                                 u1_a=[int((UCR[("a", ts)] < x).sum()) for x in (1, 2, 4)], u1_ds=[int((DS[ts]["uc"] < x).sum()) for x in (1, 2, 4)])
        J[f"ds_{ts}"] = dict(lmin_med=float(np.median(DS[ts]["lmin"])), lmed_med=float(np.median(DS[ts]["lmed"])), ul_med=float(np.median(DS[ts]["ul"])),
                             umx_med=float(np.median(DS[ts]["umx"])))
    # ---------------- M3 nonlinear
    NL = [pickle.load(open(p, "rb")) for p in sorted(glob.glob(f"{OUT}/nl/*.pkl"))]
    if NL:
        T.append(f"\n## Nonlinear corotational path (M3) vs linearised (M1), {len(NL)} nl17 arches, n_sub = 4 (a_n1: n_sub = 1)\n")
        row("pattern", "lambda_NL / lambda_LBA (min / P10 / med / P90 / max)", "kinds", "u at NL instability (med)")
        row(*["---"] * 4)
        for p in ("a", "b1", "b2", "ds_minlam", "ds_maxu", "a_n1"):
            rr = [x["r"][p] for x in NL]; ra = np.array([x["ratio"] for x in rr]); k = [x["kind"] for x in rr]
            row(p, q(ra), {t: k.count(t) for t in sorted(set(k))}, f"{np.median([x['lam'] * x['u_lin'] for x in rr]):.3g}")
            J[f"nl_ratio_{p}"] = float(np.median(ra))
        # nonlinear dataset SF for these 40
        sfn = np.array([min(x["r"]["ds_minlam"]["lam"], x["r"]["ds_maxu"]["lam"]) for x in NL])
        T.append(f"\nNonlinear SF against the dataset (min of NL lambda for the min-LBA case and the max-u case), 40 arches: {q(sfn)}; "
                 f"below 1 / 2 / 4: {cnt(sfn)}")
        J["nl_ds_sf"] = [int((sfn < x).sum()) for x in (1, 2, 4)]; J["nl_ds_sf_med"] = float(np.median(sfn))
    # ---------------- item 4 nl17
    T.append("\n## Item 4: nl17 u_cr vs stab18 (uniform pattern a), 40 arches\n")
    rows = []
    for pth in sorted(glob.glob(f"{S.Y2R}/pilot_L/nl17/raw/*.pkl")):
        z = pickle.load(open(pth, "rb")); ts, gi = z["ts"], z["gi"]
        r4 = next(r for r in R[ts] if r["gi"] == gi); r1 = R1[ts].get(gi)
        nl = next((x for x in NL if x["ts"] == ts and x["gi"] == gi), None)
        rows.append(dict(tag=f"{ts}_{gi}", nl17=z["crit"]["u_cr"], kind=z["crit"]["kind"], m1_4=r4["pat"]["a"]["M1_B"][0] * r4["pat"]["a"]["u_lin"],
                         m1_1=(r1["pat"]["a"]["M1_B"][0] * r1["pat"]["a"]["u_lin"]) if r1 else np.nan,
                         m3_4=(nl["r"]["a"]["lam"] * nl["r"]["a"]["u_lin"]) if nl else np.nan, m3_4k=nl["r"]["a"]["kind"] if nl else "",
                         m3_1=(nl["r"]["a_n1"]["lam"] * nl["r"]["a_n1"]["u_lin"]) if nl else np.nan, m3_1k=nl["r"]["a_n1"]["kind"] if nl else "",
                         type=r4["pat"]["a"]["M1_B_types"][0]["type"], nl17_sy=(z["crit"]["comp"][1] if z["crit"]["comp"] is not None else np.nan)))
    X = {k: np.array([r[k] for r in rows], float) for k in ("nl17", "m1_4", "m1_1", "m3_4", "m3_1")}
    kinds = np.array([r["kind"] for r in rows])
    from scipy.stats import spearmanr, pearsonr
    for k in ("m1_1", "m1_4", "m3_1", "m3_4"):
        ok = np.isfinite(X[k]) & np.isfinite(X["nl17"])
        for kd in ("bifurcation", "fail", "all"):
            sel = ok & ((kinds == kd) if kd != "all" else True)
            if sel.sum() < 3: continue
            lr = np.log(X["nl17"][sel] / X[k][sel])
            T.append(f"- nl17 vs {k} ({kd}, n {sel.sum()}): Pearson(log) {pearsonr(np.log(X['nl17'][sel]), np.log(X[k][sel]))[0]:.3f}, "
                     f"Spearman {spearmanr(X['nl17'][sel], X[k][sel])[0]:.3f}, ratio nl17/{k} {q(np.exp(lr))}")
            J[f"nl17_vs_{k}_{kd}"] = dict(n=int(sel.sum()), ratio_med=float(np.exp(np.median(lr))), spearman=float(spearmanr(X['nl17'][sel], X[k][sel])[0]))
    T.append("\nPer structure (u_cr, pattern a):\n")
    row("structure", "nl17 u_cr", "nl17 kind", "M1 n1", "M1 n4", "M3 n1", "M3 n4", "M1 mode", "nl17 u_y share")
    row(*["---"] * 9)
    for r in rows:
        row(r["tag"], f"{r['nl17']:.3f}", r["kind"], f"{r['m1_1']:.3f}", f"{r['m1_4']:.3f}", f"{r['m3_1']:.3f} ({r['m3_1k']})", f"{r['m3_4']:.3f} ({r['m3_4k']})",
            r["type"], f"{r['nl17_sy']:.2f}")
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.5))
    for a_, k, lab in ((ax[0], "m1_1", "M1 linearised, n_sub = 1 (nl17 mesh)"), (ax[1], "m3_1", "M3 corotational path, n_sub = 1")):
        for kd, mk, c in (("bifurcation", "o", "#2a6fdb"), ("fail", "^", "#d1495b")):
            s_ = kinds == kd; a_.scatter(X[k][s_], X["nl17"][s_], marker=mk, c=c, label=f"nl17 {kd}", s=28)
        lim = [0.05, 3]; a_.plot(lim, lim, "k:", lw=1); a_.set_xscale("log"); a_.set_yscale("log"); a_.set_xlim(lim); a_.set_ylim(lim)
        a_.set_xlabel(f"stab18 u_cr ({lab})"); a_.set_ylabel("nl17 u_cr"); a_.legend(fontsize=8); a_.grid(alpha=.3)
    fig.suptitle("Uniform dead + live, 40 nl17 arches (development set, exploratory)"); fig.tight_layout(); fig.savefig(f"{FIG}/nl17_scatter.png", dpi=130); plt.close(fig)
    # ---------------- figures item 2/3
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    bins = np.logspace(-2, 2, 41)
    for i, ts in enumerate(R):
        for p, c in (("a", "#2a6fdb"), ("b1", "#d1495b"), ("b2", "#3c9d5d")):
            ax[i].hist(UCR[(p, ts)], bins, histtype="step", lw=1.6, color=c, label=f"pattern {p}")
        ax[i].hist(DS[ts]["uc"], bins, histtype="step", lw=1.6, color="k", ls="--", label="worst dataset case")
        ax[i].axvline(1, color="gray", lw=0.8); ax[i].set_xscale("log"); ax[i].set_title(ts); ax[i].set_xlabel("linear max utilisation at buckling (u_cr)")
        ax[i].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{FIG}/ucr_hist.png", dpi=130); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4))
    for ts, c in (("homog_arch", "#2a6fdb"), ("het_arch", "#d1495b")):
        for v, ls, lab in ((DS[ts]["lmin"], "-", "worst case"), (DS[ts]["lmed"], "--", "median case")):
            x = np.sort(v); ax.step(x, np.arange(1, len(x) + 1) / len(x), ls=ls, color=c, label=f"{ts} {lab}")
    for x in (1, 2, 4): ax.axvline(x, color="gray", lw=0.7)
    ax.set_xscale("log"); ax.set_xlabel("buckling load factor vs dataset load case (M1)"); ax.set_ylabel("fraction of structures"); ax.legend(fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(f"{FIG}/dataset_sf_cdf.png", dpi=130); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4))
    for ts, c in (("homog_arch", "#2a6fdb"), ("het_arch", "#d1495b")):
        x = np.sort(DS[ts]["ul"]); ax.step(x, np.arange(1, len(x) + 1) / len(x), color=c, label=f"{ts} all cases")
        x = np.sort(DS[ts]["umx"]); ax.step(x, np.arange(1, len(x) + 1) / len(x), color=c, ls="--", label=f"{ts} per-structure max")
    ax.set_xscale("log"); ax.set_xlabel("linear max utilisation of dataset load cases"); ax.legend(fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(f"{FIG}/dataset_ulin_cdf.png", dpi=130); plt.close(fig)
    # ---------------- item 5 bracing
    if os.path.exists(f"{OUT}/brace.pkl"):
        B = pickle.load(open(f"{OUT}/brace.pkl", "rb"))
        T.append("\n## Item 5: bracing sensitivity, 10 arches (first 5 homog + first 5 het of the nl17 list)\n")
        row("variant", "added members / restrained nodes", "lambda_a / base (min / med / max)", "lambda_b1 / base", "lambda_ds_min / base",
            "first-mode types (a)", "first-mode IP share (a)", "||dH||_W / ||H||_W (med / max)", "|d max util| dataset (med / max)", "gn(H', H) dataset (med / max)", "gn env")
        row(*["---"] * 11)
        for v in ("base", "portal", "Xall", "rest_end", "rest_all"):
            ra = [x["var"][v]["lam"]["a"][0] / x["var"]["base"]["lam"]["a"][0] for x in B]
            rb = [x["var"][v]["lam"]["b1"][0] / x["var"]["base"]["lam"]["b1"][0] for x in B]
            rd = [x["var"][v]["lam"]["ds_min"][0] / x["var"]["base"]["lam"]["ds_min"][0] for x in B]
            ty = [x["var"][v]["types"]["a"][0] for x in B]; ip = sum(t.startswith("IP") for t in ty)
            dH = [x["var"][v]["dH"] for x in B]; du = np.concatenate([np.abs(x["var"][v]["dumax"]) for x in B]); gn = np.concatenate([x["var"][v]["gn"] for x in B])
            ge = [x["var"][v]["gn_env"] for x in B]
            nx = f"{np.median([x['var'][v]['n_extra'] for x in B]):.0f} / {np.median([x['var'][v]['n_fix'] for x in B]):.0f}"
            row(v, nx, q(ra, (0, 50, 100)), q(rb, (0, 50, 100)), q(rd, (0, 50, 100)), {t: ty.count(t) for t in sorted(set(ty))}, f"{ip}/10",
                q(dH, (50, 100)), q(du, (50, 100)), q(gn, (50, 100)), q(ge, (50, 100)))
            J[f"brace_{v}"] = dict(lam_a_med=float(np.median(ra)), lam_ds_med=float(np.median(rd)), dH_med=float(np.median(dH)), dH_max=float(np.max(dH)),
                                   du_max=float(du.max()), gn_max=float(gn.max()), ip=int(ip))
        fig, ax = plt.subplots(figsize=(7, 4))
        vs = ("portal", "Xall", "rest_end", "rest_all")
        for i, v in enumerate(vs):
            ra = [x["var"][v]["lam"]["a"][0] / x["var"]["base"]["lam"]["a"][0] for x in B]
            ax.scatter(np.full(len(ra), i) + np.linspace(-0.15, 0.15, len(ra)), ra, c=["#2a6fdb" if x["tag"].startswith("homog") else "#d1495b" for x in B], s=25)
        ax.set_xticks(range(len(vs))); ax.set_xticklabels(vs); ax.axhline(1, color="gray", lw=.8); ax.set_ylabel("lambda_cr(a) / base"); ax.grid(alpha=.3)
        ax.set_title("bracing sensitivity (blue homog, red het)"); fig.tight_layout(); fig.savefig(f"{FIG}/brace.png", dpi=130); plt.close(fig)
    # ---------------- item 6
    T.append("\n## Item 6: girder and vierendeel (pattern a and dataset cases, M1, n_sub = 4)\n")
    row("group", "n", "u_cr pattern a", "first-mode types", "lambda vs dataset worst case (per structure)", "lambda vs dataset median case",
        "dataset u_lin per-structure max", "S/B max dev")
    row(*["---"] * 8)
    for ts in ("homog_girder", "het_girder", "homog_vierendeel", "het_vierendeel"):
        RR = load(ts, 4)
        if not RR: continue
        u = [r["pat"]["a"]["M1_B"][0] * r["pat"]["a"]["u_lin"] for r in RR]; ty = [r["pat"]["a"]["M1_B_types"][0]["type"] for r in RR]
        sb = max(abs(r["pat"][p]["M1_S"][0] / r["pat"][p]["M1_B"][0] - 1) for r in RR for p in r["pat"])
        row(ts, len(RR), q(u), {t: ty.count(t) for t in sorted(set(ty))}, q([r["cases"]["lam_M1"].min() for r in RR]),
            q([np.median(r["cases"]["lam_M1"]) for r in RR]), q([r["cases"]["u_lin"].max() for r in RR]), f"{sb:.1e}")
        J[f"other_{ts}"] = dict(ucr_med=float(np.median(u)), ds_min_med=float(np.median([r["cases"]["lam_M1"].min() for r in RR])))
    open(f"{OUT}/tables.md", "w").write("\n".join(T) + "\n")
    json.dump(J, open(f"{OUT}/results.json", "w"), indent=1, default=float)
    print("\n".join(T))


if __name__ == "__main__":
    main()
