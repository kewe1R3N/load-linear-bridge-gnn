"""Figures of the Results section, second version (2026-11-29). Reads finished result files only; no model is run.
Supersedes make_figs_v6.py and writes the same output names (paper/figures/v6_*.pdf / .png), so the paper needs no change.

Design rules followed (from two public figure guides read as references, figures4papers / scientific-figure-making and
vivid-illustration-skill, and from the author's emphasis rules; no code of either repository is used):
  - each figure answers one question, stated in the function docstring; the form is chosen for that question
    (paired dots joined by a bar for "A against B", a line with a seed band for a trend, arrows for before / after);
  - same-axis layering: faint individual seeds behind bold means; light context, dark saturated core;
  - three lightness tiers that survive grayscale: proposed model L = dark blue, compared model N = red, accent = orange,
    everything else = greys; black edges on the core markers; top / right spines off; values printed where they are read;
  - all axes that show magnitudes start at zero or are logarithmic; nothing is truncated to enlarge a difference.

  python paper/figures/make_figs_v7.py      (run from the project root)
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); OUT = os.path.join(ROOT, "paper", "figures")
Y = os.path.join(ROOT, "eaai_v2", "logs", "y_20261126"); K = os.path.join(ROOT, "eaai_v2", "logs", "k_20261124")
J = lambda *p: json.load(open(os.path.join(*p)))  # noqa: E731
BLUE, BLUE2, RED, RED2, ORANGE, GREY, LGREY, DGREY = "#004488", "#6699CC", "#BB5566", "#E3A9B2", "#B5862A", "#8C8C8C", "#D9D9D9", "#3A3A3A"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8.5,
                     "axes.linewidth": 1.0, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "xtick.major.width": 1.0, "ytick.major.width": 1.0, "pdf.fonttype": 42, "svg.fonttype": "none",
                     "axes.titlesize": 9, "axes.titleweight": "bold", "axes.labelsize": 8.5, "legend.fontsize": 7.5,
                     "axes.edgecolor": DGREY, "xtick.color": DGREY, "ytick.color": DGREY, "text.color": "#1A1A1A"})
SEEDS = (0, 1, 2); GRP = (("het", "Heterogeneous sections"), ("homog", "Homogeneous sections"))
E = J(ROOT, "eaai_v2", "results", "sealed", "final_v2", "endpoints_test.json")
sv = lambda m, s, k="env_sw_both": [E[m][s][k][str(i)] for i in SEEDS]  # noqa: E731


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight", pad_inches=0.03)
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=300, bbox_inches="tight", pad_inches=0.03); plt.close(fig); print("written", name)


def dumbbell(ax, y, lv, nv, dx):
    """Paired dots for L (blue) and N (red) at height y: faint seeds, bold means, a grey bar for the gap, the reduction."""
    lm, nm = float(np.mean(lv)), float(np.mean(nv))
    ax.plot([lm, nm], [y, y], color=LGREY, lw=4.7, solid_capstyle="round", zorder=1)
    ax.scatter(lv, [y] * len(lv), s=9, color=BLUE2, zorder=2, linewidths=0); ax.scatter(nv, [y] * len(nv), s=9, color=RED2, zorder=2, linewidths=0)
    ax.scatter([nm], [y], s=40, color=RED, edgecolor="white", linewidths=0.7, zorder=3); ax.scatter([lm], [y], s=46, color=BLUE, edgecolor="black", linewidths=0.9, zorder=4)
    ax.text(max(max(nv), nm) + dx, y, f"{100 * (1 - lm / nm):.0f} %", va="center", ha="left", fontsize=7, color=BLUE, fontweight="bold")


LEG_LN = [Line2D([], [], marker="o", ls="", ms=7, mfc=BLUE, mec="black", mew=0.9, label="L (superposition in the parameterisation)"),
          Line2D([], [], marker="o", ls="", ms=6.5, mfc=RED, mec="white", mew=0.7, label="N (nonlinear twin)"),
          Line2D([], [], marker="o", ls="", ms=3, mfc=GREY, mec="none", label="single training seeds")]


# ------------------------------------------------------------------------------------------------------------------ sealed
def fig_primary():
    """Is the envelope error of L lower than that of N, and is that so in every family and for every load endpoint?"""
    fig, ax = plt.subplots(1, 2, figsize=(7.3, 3.9), constrained_layout=True, gridspec_kw=dict(width_ratios=[1.25, 1.0]))
    a = ax[0]; a.set_xlim(0, 0.15); rows = []; y = 0
    fam = (("arch", "arch"), ("girder", "girder"), ("Vierendeel", "vierendeel"))
    blocks = (("Primary endpoints, 150 epochs", [("heterogeneous", "L_e150", "N_e150", "het_all"), ("homogeneous", "L_e150", "N_e150", "homog_all")]),
              ("Same endpoints, 75 epochs", [("heterogeneous", "L", "N", "het_all"), ("homogeneous", "L", "N", "homog_all")]),
              ("By family, 150 epochs, heterogeneous", [(f, "L_e150", "N_e150", "het_" + k) for f, k in fam]),
              ("By family, 150 epochs, homogeneous", [(f, "L_e150", "N_e150", "homog_" + k) for f, k in fam]))
    for title, items in blocks:
        a.text(0.001, y - 0.05, title, fontsize=7.3, fontweight="bold", color=DGREY, va="center", ha="left"); y += 0.85
        for lab, ml, mn, s in items:
            dumbbell(a, y, sv(ml, s), sv(mn, s), 0.004); rows.append((y, lab)); y += 0.8
        y += 0.45
    a.set_ylim(y - 0.6, -0.65); a.set_yticks([r[0] for r in rows]); a.set_yticklabels([r[1] for r in rows], fontsize=7.5); a.tick_params(axis="y", length=0)
    a.set_xlabel("P90 envelope error (lower is better)"); a.set_title("a  Envelope error on the sealed test", loc="left")
    a.text(0.149, y - 1.0, "blue number:\nreduction by L", fontsize=6.5, color=BLUE, ha="right", va="bottom", fontweight="bold")
    b = ax[1]; ks = (("env_dl_sw_both", "dead + live envelope"), ("hl93_service", "HL-93 service"), ("hl93_strength", "HL-93 strength"), ("rand_axles", "random axles"),
                     ("rand_patch", "random patch"), ("rand_deadlive", "random dead + live"), ("rand_full", "random full deck"), ("ch_oneside", "one-sided patch"), ("ch_offset", "offset patch"))
    red = lambda s, k: [100 * (1 - l / n) for l, n in zip(sv("L_e150", s, k), sv("N_e150", s, k))]  # noqa: E731
    b.axhspan(0.5, 2.5, color="#F5EEDF", zorder=0); b.text(57.5, 1.5, "not used\nin training", fontsize=6.5, color=ORANGE, ha="right", va="center", fontweight="bold")
    for i, (k, _l) in enumerate(ks):
        for s, dy, col, mk in (("het_all", -0.17, BLUE, "o"), ("homog_all", 0.17, BLUE2, "s")):
            v = red(s, k); m = np.mean(v); b.plot([0, m], [i + dy, i + dy], color=col, lw=1.6, zorder=2, solid_capstyle="butt")
            b.scatter(v, [i + dy] * 3, s=8, color=GREY, zorder=3, linewidths=0); b.scatter([m], [i + dy], s=34, marker=mk, color=col, edgecolor="black", linewidths=0.8, zorder=4)
    b.axvline(0, color=DGREY, lw=1.0); b.set_xlim(0, 58); b.set_ylim(len(ks) - 0.5, -0.6); b.set_yticks(range(len(ks))); b.set_yticklabels([l for _k, l in ks], fontsize=7.5); b.tick_params(axis="y", length=0)
    b.set_xlabel("reduction of the P90 error by L against N (%)"); b.set_title("b  Other pre-declared load endpoints", loc="left")
    b.legend(handles=[Line2D([], [], marker="o", ls="-", lw=1.6, color=BLUE, ms=6, mec="black", mew=0.8, label="heterogeneous"),
                      Line2D([], [], marker="s", ls="-", lw=1.6, color=BLUE2, ms=6, mec="black", mew=0.8, label="homogeneous")], loc="lower right", fontsize=7)
    fig.legend(handles=LEG_LN, loc="outside lower center", ncol=3, fontsize=7.2, handletextpad=0.3, columnspacing=1.4)
    save(fig, "v6_primary")


def fig_construction():
    """Does exact linearity in the load by itself give the accuracy of L?"""
    # revised 2026-12-03 (V07): Jft label spelled as in the text and marked with its own training schedule
    rows = (("L_e150", "L  (proposed)", True, BLUE), ("N_e150", "N  (nonlinear twin)", False, RED), ("Lglob_e150", "L without local mixing", True, GREY),
            ("U_e150", "U  (unit loads, superposed)", True, GREY), ("T_e150", "T  (graph Transformer)", False, GREY), ("F_e150", "F  (direct force network)", False, GREY), ("Lloc_e150", "L without global exchange", True, GREY),
            ("Jft", "Jft  (fine-tuned U, own schedule)", True, GREY), ("G_e150", "G  (global low-rank operator)", True, GREY))
    fig, ax = plt.subplots(1, 2, figsize=(7.3, 3.0), sharey=True, constrained_layout=True)
    for a, (g, gname) in zip(ax, GRP):
        l0 = float(np.mean(sv("L_e150", g + "_all"))); a.axvspan(0, l0, color="#DCE4EE", zorder=0); a.axvline(l0, color=BLUE, lw=1.0, zorder=1)
        for i, (m, _lab, lin, col) in enumerate(rows):
            v = sv(m, g + "_all"); mm = float(np.mean(v)); core = col != GREY
            a.plot([l0, mm], [i, i], color=LGREY, lw=3.0 if core else 2.2, zorder=1, solid_capstyle="round")
            a.scatter(v, [i] * 3, s=9, color=GREY if not core else (BLUE2 if col == BLUE else RED2), zorder=2, linewidths=0)
            a.scatter([mm], [i], s=58 if core else 42, marker="s" if lin else "o", color=col if core else "white", edgecolor=RED if col == RED else "black", linewidths=1.0 if core else 1.2, zorder=4)
            a.text(max(v) + 0.004, i, f"{mm:.3f}" + ("" if m == "L_e150" else f"   ×{mm / l0:.1f}"), va="center", fontsize=6.8, color=DGREY, fontweight="bold" if core else "normal")
        a.set_yticks(range(len(rows))); a.set_yticklabels([r[1] for r in rows], fontsize=7.5); a.tick_params(axis="y", length=0); a.set_ylim(len(rows) - 0.5, -0.6)
        a.set_xlim(0, 0.185); a.set_xticks([0, 0.05, 0.10, 0.15]); a.set_xlabel("P90 envelope error"); a.set_title(("a  " if g == "het" else "b  ") + gname, loc="left")
    fig.legend(handles=[Line2D([], [], marker="s", ls="", ms=6.5, mfc="white", mec="black", mew=1.2, label="exactly linear in the load"),
                        Line2D([], [], marker="o", ls="", ms=6.5, mfc="white", mec="black", mew=1.2, label="not linear in the load"),
                        Line2D([], [], marker="o", ls="", ms=3, mfc=GREY, mec="none", label="single training seeds"),
                        Line2D([], [], ls="-", lw=1.0, color=BLUE, label="level of L;  number x = error relative to L")], loc="outside lower center", ncol=4, fontsize=7, handletextpad=0.3, columnspacing=1.2)
    save(fig, "v6_construction")


# -------------------------------------------------------------------------------------------------------------- exploratory
def fig_placement():
    """When the nonlinear twin is made to obey superposition more closely, does its error against FE fall?"""
    W = {**J(Y, "linwrap_fit_dev_L_N_Ns.json"), **J(Y, "linwrap_fit_dev_Ns10.json")}; Ad = {**J(Y, "additivity_dev_N_Ns.json"), **J(Y, "additivity_dev_Ns10.json")}
    fig, ax = plt.subplots(1, 2, figsize=(7.3, 3.35), sharey=True, constrained_layout=True); X0 = 1.5e-3
    spec = (("N", "N (superposition not imposed)", RED, "o"), ("Ns", r"N + penalty, $\lambda$ = 0.1", "#7F6AA6", "s"), ("Ns10", r"N + penalty, $\lambda$ = 10", ORANGE, "D"))
    for a, (g, gname) in zip(ax, GRP):
        Lv = [W[f"L_s{s}"]["summary"][g + "_all"]["err_direct"] for s in SEEDS]; Nm = np.mean([W[f"N_s{s}"]["summary"][g + "_all"]["err_direct"] for s in SEEDS])
        a.axhspan(0.02, max(Lv), color="#DCE4EE", zorder=0); a.axhline(np.mean(Lv), color=BLUE, lw=1.2, zorder=1); a.axvspan(X0 * 0.55, X0 * 1.9, color="#F2F2F2", zorder=0)
        xs, ys = [], []
        for m, lab, col, mk in spec:
            xd = [Ad[f"{m}_s{s}"]["summary"][g]["add_env"]["P90"] for s in SEEDS]; yd = [W[f"{m}_s{s}"]["summary"][g + "_all"]["err_direct"] for s in SEEDS]
            yf = [W[f"{m}_s{s}"]["summary"][g + "_all"]["err_fit"] for s in SEEDS]; xs.append(np.mean(xd)); ys.append(np.mean(yd))
            a.scatter(xd, yd, s=14, marker=mk, color=col, alpha=0.45, zorder=2, linewidths=0); a.scatter([np.mean(xd)], [np.mean(yd)], s=50, marker=mk, color=col, edgecolor="black", linewidths=0.8, zorder=4, label=lab)
            xf = X0 * (0.75 if m == "N" else 1.0 if m == "Ns" else 1.35)
            a.scatter([xf] * 3, yf, s=14, marker=mk, facecolor="none", edgecolor=col, alpha=0.6, linewidths=0.8, zorder=2)
            a.scatter([xf], [np.mean(yf)], s=50, marker=mk, facecolor="white", edgecolor=col, linewidths=1.6, zorder=4, label="same model + linear operator fitted after training" if m == "N" else None)
        a.plot(xs, ys, color=DGREY, lw=1.0, zorder=3)
        a.scatter([X0], [np.mean(Lv)], s=150, marker="*", color=BLUE, edgecolor="black", linewidths=0.9, zorder=5, label="L (superposition in the parameterisation)")
        a.annotate("", xy=(0.088, np.mean(Lv)), xytext=(0.088, Nm), arrowprops=dict(arrowstyle="<->", color=BLUE, lw=1.1))
        a.text(0.082, 0.5 * (np.mean(Lv) + Nm), f"{100 * (1 - np.mean(Lv) / Nm):.0f} %\nlower", ha="right", va="center", fontsize=7.5, color=BLUE, fontweight="bold")
        top = max(ys) + 0.0075
        a.annotate("", xy=(xs[2], top), xytext=(xs[0], top), arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.4))
        a.text(np.sqrt(xs[0] * xs[2]), top + 0.001, f"superposition error {xs[0] / xs[2]:.1f}× smaller", ha="center", va="bottom", fontsize=7, color=ORANGE, fontweight="bold")
        a.set_xscale("log"); a.set_xlim(X0 * 0.55, 0.11); a.set_xticks([X0, 0.01, 0.1]); a.set_xticklabels(["0\n(exact)", "0.01", "0.1"]); a.minorticks_off()
        # revised 2026-12-03 (V05): axis break between the exact-zero column (not on the log scale) and the log axis
        xb = X0 * 1.9; tr = a.get_xaxis_transform(); from matplotlib.patches import Rectangle as _R
        a.add_patch(_R((xb / 1.07, -0.02), xb * 1.07 - xb / 1.07, 0.04, transform=tr, fc="white", ec="none", clip_on=False, zorder=7))
        for xx_ in (xb / 1.07, xb * 1.07): a.plot([xx_ / 1.035, xx_ * 1.035], [-0.03, 0.03], transform=tr, color=DGREY, lw=1.0, clip_on=False, zorder=8)
        a.set_xlabel("superposition error of the envelope (P90)"); a.set_title(("a  " if g == "het" else "b  ") + gname, loc="left"); a.set_ylim(0.02, 0.078)
    ax[0].set_ylabel("P90 envelope error against FE"); h, l = ax[1].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=3, fontsize=6.9, handletextpad=0.2, columnspacing=1.0)
    save(fig, "v6_placement")


def fig_operator():
    """Is the operator of L closer to the FE operator than the operator fitted to N, and how does that depend on the load?"""
    O = J(Y, "opeval_dev_L_N_Ns.json")["summary"]; R = J(Y, "opnorm_dev.json")
    fig, ax = plt.subplots(1, 3, figsize=(7.3, 3.0), constrained_layout=True, gridspec_kw=dict(width_ratios=[1, 1, 1.05]))
    sets = (("deadlive", "dead + live"), ("in", "mixed\ntraining kinds"), ("axle1", "single axle,\none side")); x = np.arange(3)
    for a, (g, gname) in zip(ax[:2], GRP):
        cur = {}
        for m, p, col, ls, lab, lw in (("N", "direct", RED2, "-", "N, queried directly", 1.4), ("N", "fit", RED, "--", "operator fitted to N", 1.8), ("L", "direct", BLUE, "-", "operator of L", 2.4)):
            v = np.array([[O[g][f"{m}_s{s}|{p}|{k}"]["f_med"]["P90"] for s in SEEDS] for k, _l in sets]); cur[(m, p)] = v.mean(1)
            a.fill_between(x, v.min(1), v.max(1), color=col, alpha=0.18, linewidth=0, zorder=1)
            a.plot(x, v.mean(1), color=col, ls=ls, lw=lw, marker="o", ms=5.5 if m == "L" else 4.5, mec="black" if m == "L" else "white", mew=0.8, zorder=3 if m == "L" else 2, label=lab)
        for i in range(3):
            lo, hi = cur[("L", "direct")][i], cur[("N", "fit")][i]; a.plot([i, i], [lo, hi], color=DGREY, lw=0.8, ls=":", zorder=1)
            a.text(i, 0.003, f"×{hi / lo:.2f}", fontsize=7.6, va="bottom", ha="center", color=DGREY, fontweight="bold", bbox=dict(boxstyle="square,pad=0.25", fc="#F2F2F2", ec="none"))
        a.set_xticks(x); a.set_xticklabels([l for _k, l in sets], fontsize=7.2); a.set_xlim(-0.3, 2.35); a.set_ylim(0, 0.115); a.set_title(("a  " if g == "het" else "b  ") + gname.split()[0], loc="left")
        a.set_xlabel("load more concentrated  →", color=ORANGE, fontweight="bold", fontsize=7.5); a.text(-0.27, 0.0138, "error of fitted N / error of L:", fontsize=6.6, color=DGREY, va="bottom", ha="left")
    ax[0].set_ylabel("member-force error against FE (P90)"); ax[0].legend(loc="upper left", fontsize=7)
    c = ax[2]; rows = [r for n_, rr in R["rows"].items() for r in rr]; xx = np.array([r["N_s0"]["r_max"] for r in rows]); yy = np.array([r["L_s0"]["r_max"] for r in rows])
    lim = (0.008, 0.3); c.fill_between(lim, lim, [lim[0]] * 2, color="#DCE4EE", zorder=0); c.plot(lim, lim, color="black", lw=1.0, zorder=1)
    c.scatter(xx, yy, s=7, color=BLUE, alpha=0.4, linewidths=0, zorder=2); c.set_xscale("log"); c.set_yscale("log"); c.set_xlim(lim); c.set_ylim(lim)
    c.set_xlabel("worst-case error, operator fitted to N"); c.set_ylabel("worst-case error, operator of L"); c.set_title("c  Worst case, frame by frame", loc="left")
    c.text(0.96, 0.06, f"L smaller in\n{100 * np.mean(yy < xx):.0f} % of {len(xx)} frames", transform=c.transAxes, ha="right", va="bottom", fontsize=7.5, color=BLUE, fontweight="bold")
    c.text(0.05, 0.93, "L larger", transform=c.transAxes, ha="left", va="top", fontsize=7, color=DGREY)
    save(fig, "v6_operator")


def fig_decision():
    """Does the lower envelope error change what an engineer would decide?"""
    # numbers copied from eaai_v2/results/sealed/compile_20261129/SEALED_COMPILATION_20261129.md (150 epochs, mean of 3 seeds)
    D = (("governing member missed\n(tolerance 1 %)", (3.3, 4.0), (8.1, 9.2)), ("frame maximum under-\nestimated by > 5 %", (0.1, 0.0), (1.6, 0.5)),
         ("Strength I check\nflipped", (7.2, 3.3), (9.3, 4.8)), ("Strength I check flipped\nto the unsafe side", (1.8, 1.2), (3.2, 2.8)))
    fig, ax = plt.subplots(1, 2, figsize=(7.3, 2.25), sharey=True, constrained_layout=True)
    for j, (a, (g, gname)) in enumerate(zip(ax, GRP)):
        a.set_xlim(-1.7, 11.8)
        for i, (_l, lv, nv) in enumerate(D):
            l, n = lv[j], nv[j]; a.plot([l, n], [i, i], color=LGREY, lw=5, solid_capstyle="round", zorder=1)
            a.scatter([n], [i], s=44, color=RED, edgecolor="white", linewidths=0.7, zorder=3); a.scatter([l], [i], s=52, color=BLUE, edgecolor="black", linewidths=0.9, zorder=4)
            a.text(l - 0.3, i - 0.02, f"{l:.1f}", ha="right", va="center", fontsize=7, color=BLUE, fontweight="bold"); a.text(n + 0.3, i - 0.02, f"{n:.1f}", ha="left", va="center", fontsize=7, color=RED)
        a.axhline(1.5, color=GREY, lw=0.8, ls=":"); a.set_yticks(range(4)); a.set_yticklabels([d[0] for d in D], fontsize=7.3); a.tick_params(axis="y", length=0); a.set_ylim(3.6, -0.6)
        a.set_xticks([0, 2, 4, 6, 8, 10]); a.set_xlabel("share of the 600 sealed test frames (%)"); a.set_title(("a  " if g == "het" else "b  ") + gname, loc="left")
        a.text(11.7, 0.5, "sweep\nenvelope", ha="right", va="center", fontsize=6.8, color=GREY); a.text(11.7, 2.5, "HL-93\nStrength I", ha="right", va="center", fontsize=6.8, color=GREY)
    fig.legend(handles=LEG_LN[:2], loc="outside lower center", ncol=2, fontsize=7.2)
    save(fig, "v6_decision")


def fig_structure():
    """What happens to L and N under structural layouts absent from the training data, and after the data are extended?"""
    S0 = J(K, "spanratio_dev_LN150.json")["summary"]; S1 = J(Y, "spanratio_dev_Lx_Nx.json")["summary"]
    C0 = J(K, "compare_dev_girder_LN150_3seeds.json"); C1 = J(Y, "compare_dev_girder_Lx_Nx.json"); rhos = (1.0, 1.1, 1.2, 1.3)
    M = (("N", S0, "N, original data", RED, "-", "s", 1.4), ("L", S0, "L, original data", BLUE, "-", "o", 1.4), ("Nx", S1, "N, extended data", RED, "--", "s", 2.0), ("Lx", S1, "L, extended data", BLUE, "--", "o", 2.4))
    fig, ax = plt.subplots(1, 3, figsize=(7.3, 2.9), constrained_layout=True, gridspec_kw=dict(width_ratios=[1, 1, 1.2]))
    for a, (g, gname) in zip(ax[:2], GRP):
        for m, S, lab, col, ls, mk, lw in M:
            v = np.array([[S[g + "_girder"][f"err_{m}_s{s}_{r}_P90"] for s in SEEDS] for r in rhos])
            a.fill_between(rhos, v.min(1), v.max(1), color=col, alpha=0.15, linewidth=0)
            a.plot(rhos, v.mean(1), color=col, ls=ls, marker=mk, ms=4.5, lw=lw, label=lab, mfc="white" if ls == "--" else col, mec=col, mew=1.2)
        a.set_yscale("log"); a.set_ylim(0.012, 0.6); a.set_yticks([0.02, 0.05, 0.1, 0.2, 0.5]); a.set_yticklabels(["0.02", "0.05", "0.1", "0.2", "0.5"]); a.minorticks_off()
        a.text(0.03, 0.97, "development girders", transform=a.transAxes, ha="left", va="top", fontsize=7.0, color=DGREY, zorder=8,   # V09 (2026-12-03): neutral tag
               bbox=dict(boxstyle="square,pad=0.25", fc="white", ec=GREY, lw=0.7))
        a.set_xticks(rhos); a.set_xlabel("span ratio (1.0 = as in training)"); a.set_title(("a  " if g == "het" else "b  ") + "Unequal spans, " + ("het." if g == "het" else "hom."), loc="left")
    ax[0].set_ylabel("P90 envelope error (log scale)"); h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="outside lower center", ncol=4, fontsize=7, handlelength=2.8)
    c = ax[2]; names = (("N150", C0, "N, original data", RED, "-"), ("L150", C0, "L, original data", BLUE, "-"), ("Nx", C1, "N, extended data", RED, "--"), ("Lx", C1, "L, extended data", BLUE, "--"))
    for i, (m, Cd, lab, col, ls) in enumerate(names):
        for g, dy, al in (("het_girder", -0.16, 1.0), ("homog_girder", 0.16, 0.55)):
            a0 = np.mean([Cd[f"{m}_s{s}"][g]["asis"]["P90"] for s in SEEDS]); a1 = [Cd[f"{m}_s{s}"][g]["nobrace"]["P90"] for s in SEEDS]; yv = i + dy
            c.scatter(a1, [yv] * 3, s=8, color=col, alpha=0.35 * al + 0.1, linewidths=0, zorder=2)
            c.annotate("", xy=(np.mean(a1), yv), xytext=(a0, yv), arrowprops=dict(arrowstyle="-|>", color=col, lw=1.8, alpha=al, ls=ls, shrinkA=0, shrinkB=0))
            c.scatter([a0], [yv], s=30, marker="|", color=col, alpha=al, zorder=3, linewidths=1.6)
            if np.mean(a1) / a0 > 2: c.text(max(a1) * 1.18, yv, f"×{np.mean(a1) / a0:.0f}", va="center", fontsize=6.8, color=col, alpha=al, fontweight="bold")
    c.set_xscale("log"); c.set_xlim(0.012, 2.6); c.set_xticks([0.02, 0.05, 0.1, 0.2, 0.5, 1.0]); c.set_xticklabels(["0.02", "0.05", "0.1", "0.2", "0.5", "1"]); c.minorticks_off()
    c.set_yticks(range(4)); c.set_yticklabels([n[2] for n in names], fontsize=7.2); c.tick_params(axis="y", length=0); c.set_ylim(3.6, -0.75)
    c.set_xlabel("P90 envelope error (log scale)"); c.set_title("c  Force-free bracing removed", loc="left")
    c.text(0.98, 0.03, "│ as stored   → bracing removed\nupper arrow het., lower hom.", transform=c.transAxes, ha="right", va="bottom", fontsize=6.5, color=DGREY)
    save(fig, "v6_structure")


def fig_cases():
    """What do the predicted envelopes look like on a bridge, member by member, where each model is at its worst?"""
    from matplotlib.collections import LineCollection
    Z = np.load(os.path.join(Y, "cases_dev_het.npz")); fams = (("arch", "Tied arch"), ("girder", "Girder grillage"), ("vierendeel", "Vierendeel frame"))
    rows = [(f, fl, k) for f, fl in fams for k in ("worst_L", "worst_N")]; from matplotlib.colors import LinearSegmentedColormap as LSC; cmU = LSC.from_list("env", ["#E3E9F1", "#8AA6C8", "#2F5F94", "#0B2747"]); cmE = LSC.from_list("err", ["#F1EADB", "#D4B680", "#A27A2C", "#4E3810"])
    fig = plt.figure(figsize=(7.3, 6.6), constrained_layout=True); gs = fig.add_gridspec(len(rows) + 1, 5, height_ratios=[1] * len(rows) + [0.09])
    heads = ("FE reference\n", "L\nprediction", "L\nabsolute error", "N\nprediction", "N\nabsolute error")

    def draw(ax, key, val, vmax, cmap, main):
        pos = Z[key + "|pos"]; ij = np.concatenate([Z[key + "|beam"], Z[key + "|truss"]], 1)
        X = pos[:, 0] + 0.45 * pos[:, 1]; Yp = pos[:, 2] + 0.55 * pos[:, 1]; seg = np.stack([np.c_[X[ij[0]], Yp[ij[0]]], np.c_[X[ij[1]], Yp[ij[1]]]], 1)
        ax.add_collection(LineCollection(seg[~main], colors="#BDBDBD", linewidths=0.5, zorder=1))
        o = np.argsort(val[main]); ax.add_collection(LineCollection(seg[main][o], colors=cmap(np.clip(val[main][o] / vmax, 0, 1)), linewidths=1.7, zorder=2, capstyle="round"))
        ax.set_xlim(X.min() - 0.03 * np.ptp(X), X.max() + 0.03 * np.ptp(X)); ax.set_ylim(Yp.min() - 0.25 * np.ptp(Yp), Yp.max() + 0.25 * np.ptp(Yp)); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_visible(False)
    for i, (f, fl, k) in enumerate(rows):
        key = f"{f}|{k}"; main = Z[key + "|mask"] > 0.5; FE, L, N = Z[key + "|FE"], Z[key + "|L"], Z[key + "|N"]; eL, eN = Z[key + "|err"]
        um = float(FE[main].max()); dL, dN = np.abs(L - FE), np.abs(N - FE); em = float(max(dL[main].max(), dN[main].max()))
        for j, (val, vmax, cm) in enumerate(((FE, um, cmU), (L, um, cmU), (dL, em, cmE), (N, um, cmU), (dN, em, cmE))):
            ax = fig.add_subplot(gs[i, j]); draw(ax, key, val, vmax, cm, main)
            if i == 0: ax.set_title(heads[j], fontsize=8.2, fontweight="bold", linespacing=1.15, color=BLUE if j in (1, 2) else RED if j > 2 else "#1A1A1A")
            if j == 0:
                ax.text(-0.02, 0.5, f"{fl}\nworst case of {k[-1]}", transform=ax.transAxes, ha="right", va="center", fontsize=7.3, fontweight="bold", color=BLUE if k[-1] == "L" else RED)
                ax.text(0.5, -0.02, f"max. utilisation {um:.3f}", transform=ax.transAxes, ha="center", va="top", fontsize=6.3, color=DGREY)
            if j in (2, 4):
                e = eL if j == 2 else eN; ax.text(0.5, -0.02, f"endpoint error {e:.3f}", transform=ax.transAxes, ha="center", va="top", fontsize=6.6, color=BLUE if j == 2 else RED, fontweight="bold")
            if j == 2: ax.text(0.5, -0.17, f"error colours: 0 to {em:.3f}", transform=ax.transAxes, ha="center", va="top", fontsize=6.3, color=DGREY)
    for j0, j1, lab, cmb in ((0, 2, "utilisation envelope / maximum of the frame (FE)", cmU), (2, 5, "absolute error of the envelope / largest error in the row", cmE)):
        cax = fig.add_subplot(gs[len(rows), j0:j1]); cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, 1), cmap=cmb), cax=cax, orientation="horizontal")
        cb.set_label(lab, fontsize=7.2); cb.ax.tick_params(labelsize=6.5, length=2); cb.outline.set_linewidth(0.6)
    save(fig, "v7_cases")


def fig_cases_split():
    """Fig. 8 split in two (added 2026-12-03, V08): the same frames, data and colour scaling as fig_cases, written as
    v7_cases_L (rows: frame with the largest endpoint error of L, one per family) and v7_cases_N (frame with the largest
    endpoint error of N). Markers: the FE governing member (largest FE envelope among the main members) and, in the error
    panels, the member at which the endpoint error is attained (largest |predicted - FE| envelope among the main members
    with FE envelope >= 0.5 x frame maximum, divided by the frame maximum = the stored endpoint error)."""
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LinearSegmentedColormap as LSC
    Z = np.load(os.path.join(Y, "cases_dev_het.npz")); fams = (("arch", "Tied arch"), ("girder", "Girder grillage"), ("vierendeel", "Vierendeel frame"))
    cmU = LSC.from_list("env", ["#E3E9F1", "#8AA6C8", "#2F5F94", "#0B2747"]); cmE = LSC.from_list("err", ["#F1EADB", "#D4B680", "#A27A2C", "#4E3810"])
    heads = ("FE reference\n", "L\nprediction", "L\nabsolute error", "N\nprediction", "N\nabsolute error"); GOVC = "#E07B00"

    def geo(key):
        pos = Z[key + "|pos"]; ij = np.concatenate([Z[key + "|beam"], Z[key + "|truss"]], 1)
        X = pos[:, 0] + 0.45 * pos[:, 1]; Yp = pos[:, 2] + 0.55 * pos[:, 1]
        return np.stack([np.c_[X[ij[0]], Yp[ij[0]]], np.c_[X[ij[1]], Yp[ij[1]]]], 1), X, Yp

    def draw(ax, key, val, vmax, cmap, main, marks):
        seg, X, Yp = geo(key)
        ax.add_collection(LineCollection(seg[~main], colors="#BDBDBD", linewidths=0.5, zorder=1))
        o = np.argsort(val[main]); ax.add_collection(LineCollection(seg[main][o], colors=cmap(np.clip(val[main][o] / vmax, 0, 1)), linewidths=2.0, zorder=2, capstyle="round"))
        for m_, kw in marks:
            ax.scatter([seg[m_][:, 0].mean()], [seg[m_][:, 1].mean()], zorder=6, clip_on=False, **kw)
        ax.set_xlim(X.min() - 0.03 * np.ptp(X), X.max() + 0.03 * np.ptp(X)); ax.set_ylim(Yp.min() - 0.22 * np.ptp(Yp), Yp.max() + 0.22 * np.ptp(Yp)); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_visible(False)
    MG = dict(s=58, marker="o", facecolor="none", edgecolor=GOVC, linewidths=1.6)                      # FE governing member
    ME = dict(s=34, marker="v", facecolor="#D62728", edgecolor="black", linewidths=0.6)               # member of the endpoint error
    for k, tag in (("worst_L", "L"), ("worst_N", "N")):
        fig = plt.figure(figsize=(7.3, 4.8), constrained_layout=True); fig.get_layout_engine().set(h_pad=0.07)
        gs = fig.add_gridspec(4, 5, height_ratios=[1, 1, 1, 0.10])
        for i, (f, fl) in enumerate(fams):
            key = f"{f}|{k}"; main = Z[key + "|mask"] > 0.5; FE, L, N = Z[key + "|FE"], Z[key + "|L"], Z[key + "|N"]; eL, eN = Z[key + "|err"]
            um = float(FE[main].max()); dL, dN = np.abs(L - FE), np.abs(N - FE); em = float(max(dL[main].max(), dN[main].max()))
            gov = int(np.flatnonzero(main)[np.argmax(FE[main])]); crit = np.flatnonzero(main & (FE >= 0.5 * um))
            mL, mN = int(crit[np.argmax(dL[crit])]), int(crit[np.argmax(dN[crit])])
            assert abs(dL[mL] / um - eL) < 1e-4 and abs(dN[mN] / um - eN) < 1e-4, (key, dL[mL] / um, eL, dN[mN] / um, eN)
            panels = ((FE, um, cmU, [(gov, MG)]), (L, um, cmU, [(gov, MG)]), (dL, em, cmE, [(gov, MG), (mL, ME)]), (N, um, cmU, [(gov, MG)]), (dN, em, cmE, [(gov, MG), (mN, ME)]))
            for j, (val, vmax, cm, marks) in enumerate(panels):
                ax = fig.add_subplot(gs[i, j]); draw(ax, key, val, vmax, cm, main, marks)
                if i == 0: ax.set_title(heads[j], fontsize=10.4, fontweight="bold", linespacing=1.15, color=BLUE if j in (1, 2) else RED if j > 2 else "#1A1A1A")
                if j == 0:
                    ax.set_ylabel(fl.replace(" ", "\n"), fontsize=10.0, fontweight="bold", color="#1A1A1A", labelpad=4, linespacing=1.1)
                    ax.text(0.5, -0.02, f"max. utilisation\n{um:.3f}", transform=ax.transAxes, ha="center", va="top", fontsize=8.6, color=DGREY, linespacing=1.1)
                if j in (2, 4):
                    e = eL if j == 2 else eN
                    ax.text(0.5, -0.02, f"endpoint error {e:.3f}", transform=ax.transAxes, ha="center", va="top", fontsize=8.6, color=BLUE if j == 2 else RED, fontweight="bold").set_in_layout(False)
                    ax.text(0.5, -0.24, f"error colours 0 to {em:.3f}", transform=ax.transAxes, ha="center", va="top", fontsize=8.4, color=DGREY).set_in_layout(False)
        for j0, j1, lab, cmb in ((0, 2, "utilisation envelope / maximum of the frame (FE)", cmU), (2, 5, "absolute envelope error / largest error in the row", cmE)):
            cax = fig.add_subplot(gs[3, j0:j1]); cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, 1), cmap=cmb), cax=cax, orientation="horizontal")
            cb.set_label(lab, fontsize=9.0); cb.ax.tick_params(labelsize=8.4, length=2); cb.outline.set_linewidth(0.6)
        fig.suptitle(f"Frame with the largest endpoint error of {tag} in each family (development set, seed 0)", fontsize=10.0, fontweight="bold", color=BLUE if tag == "L" else RED)
        fig.legend(handles=[Line2D([], [], ls="", marker="o", ms=7, mfc="none", mec=GOVC, mew=1.6, label="FE governing member"),
                            Line2D([], [], ls="", marker="v", ms=6, mfc="#D62728", mec="black", mew=0.6, label="member with the endpoint error (L or N, per column)")],
                   loc="outside lower center", ncol=2, fontsize=8.8, handletextpad=0.3, columnspacing=1.6)
        save(fig, "v7_cases_" + tag)


if __name__ == "__main__":
    import sys
    todo = (fig_primary, fig_construction, fig_placement, fig_operator, fig_decision, fig_structure, fig_cases, fig_cases_split)
    for f in todo:
        if len(sys.argv) < 2 or f.__name__ in sys.argv[1:]: f()
