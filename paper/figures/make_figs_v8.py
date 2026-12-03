"""Figures added or rebuilt for the restructured paper (2026-11-30). Reads finished result files only; no model is run.
Style, colours and helper functions are those of make_figs_v7.py, which stays the source of the unchanged figures.

  fig_scene     v8_scene     Fig. 1: why multi-load analysis needs a reusable response operator (panel a computed for a
                             two-span beam; panels b and c are schematics)
  fig_primary   v8_primary   sealed comparison of L and N, the other load endpoints, and member-by-member envelopes of two
                             development girders
  fig_operator  v8_operator  member-force error case by case, worst case, and the effect of the fitting loads

  python paper/figures/make_figs_v8.py [names]      (run from the project root)
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_figs_v7 as V  # noqa: E402
from make_figs_v7 import BLUE, BLUE2, RED, RED2, ORANGE, GREY, LGREY, DGREY, J, Y, SEEDS, GRP, sv, save, dumbbell  # noqa: E402


# ---------------------------------------------------------------------------------------------------------- Fig. 1
def _two_span_beam(ne=16):
    """Bending moments of a two-span continuous beam (spans 1 + 1, EI = 1) for a unit load at every node."""
    n = 2 * ne + 1; h = 1.0 / ne; K = np.zeros((2 * n, 2 * n))
    ke = np.array([[12, 6 * h, -12, 6 * h], [6 * h, 4 * h * h, -6 * h, 2 * h * h], [-12, -6 * h, 12, -6 * h], [6 * h, 2 * h * h, -6 * h, 4 * h * h]]) / h ** 3
    for e in range(2 * ne):
        d = [2 * e, 2 * e + 1, 2 * e + 2, 2 * e + 3]; K[np.ix_(d, d)] += ke
    fix = [0, 2 * ne, 2 * (n - 1)]; free = [i for i in range(2 * n) if i not in fix]; Kf = np.linalg.inv(K[np.ix_(free, free)])
    M = np.zeros((n, n))                                    # M[section, load position]
    for j in range(n):
        f = np.zeros(2 * n); f[2 * j] = -1.0; u = np.zeros(2 * n); u[free] = Kf @ f[free]
        for e in range(2 * ne):
            q = ke @ u[2 * e:2 * e + 4]; M[e, j] = -q[1]; M[e + 1, j] = q[3]
    return np.linspace(0, 2, n), M                          # sagging positive


def _box(ax, xy, w, h, text, fc, ec, tc="#1A1A1A", fs=7.4, bold=False, lw=1.2):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="square,pad=0.012", fc=fc, ec=ec, lw=lw, zorder=2))
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, fontweight="bold" if bold else "normal", zorder=3, linespacing=1.25)


def _arr(ax, p, q, col=DGREY, lw=1.3):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, color=col, lw=lw, zorder=1, shrinkA=0, shrinkB=0))


def _dtag(ax, text, x=0.99, y=0.99):
    """Dataset tag in the upper right corner of a panel (added 2026-12-03, V04)."""
    ax.text(x, y, text, transform=ax.transAxes, ha="right", va="top", fontsize=7.0, color=DGREY, zorder=8,
            bbox=dict(boxstyle="square,pad=0.25", fc="white", ec=GREY, lw=0.7))


def fig_scene():
    """Why is a prediction for one load case not enough for a bridge, and what does a reusable operator change?"""
    x, M = _two_span_beam(); fig = plt.figure(figsize=(7.3, 3.5), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.25, 1, 1], height_ratios=[0.42, 1]); a0 = fig.add_subplot(gs[0, 0]); a1 = fig.add_subplot(gs[1, 0])
    # (a) top: beam and load positions
    a0.plot([0, 2], [0, 0], color=DGREY, lw=3, solid_capstyle="butt")
    for s in (0, 1, 2): a0.plot([s], [-0.12], marker="^", ms=7, color=DGREY)
    pos = np.arange(1, len(x) - 1); hi = 6
    for j in pos[1::2]:
        if x[j] in (0, 1, 2): continue
        c = ORANGE if j == hi else "#DCC9A0"; a0.annotate("", xy=(x[j], 0.04), xytext=(x[j], 0.62 if j == hi else 0.45), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.8 if j == hi else 1.0, mutation_scale=8))
    a0.text(x[hi], 0.68, "one load position", color=ORANGE, fontsize=7, ha="center", va="bottom", fontweight="bold")
    a0.text(1.62, 0.52, "all positions\nto be checked", color="#8C6A1F", fontsize=6.6, ha="center", va="bottom")
    a0.set_xlim(-0.06, 2.06); a0.set_ylim(-0.3, 1.0); a0.axis("off"); a0.text(0.0, 1.08, "a  One structure, many load positions", transform=a0.transAxes, ha="left", va="center", fontsize=8.0, fontweight="bold", color="white", bbox=dict(boxstyle="square,pad=0.34", fc="#3A3A3A", ec="none"), zorder=6)
    # (a) bottom: responses and their envelope
    for j in pos: a1.plot(x, M[:, j], color=LGREY, lw=0.8, zorder=1)
    a1.plot(x, M[:, hi], color=ORANGE, lw=1.5, zorder=2); emax, emin = M[:, pos].max(1), M[:, pos].min(1)
    a1.plot(x, emax, color="black", lw=2.0, zorder=3); a1.plot(x, emin, color="black", lw=2.0, zorder=3)
    k = int(np.argmax(np.maximum(emax, -emin))); val = emax[k] if emax[k] > -emin[k] else emin[k]
    a1.scatter([x[k]], [val], s=46, color=ORANGE, edgecolor="black", linewidths=0.9, zorder=5)
    a1.annotate("governing\nsection", (x[k], val), xytext=(x[k] + 0.5, val + 0.02), fontsize=7, color=DGREY, fontweight="bold", va="center", ha="left", arrowprops=dict(arrowstyle="-", color=DGREY, lw=0.8))
    a1.axhline(0, color=DGREY, lw=0.8); a1.invert_yaxis(); a1.set_xlim(-0.06, 2.06); a1.set_xticks([0, 1, 2]); a1.set_xticklabels(["support", "support", "support"], fontsize=7)
    a1.set_ylabel("bending moment / (load × span)"); a1.set_ylim(0.25, -0.24)
    a1.legend(handles=[Line2D([], [], color=ORANGE, lw=1.5, label="response to one position"), Line2D([], [], color=LGREY, lw=0.8, label="responses to the others"),
                       Line2D([], [], color="black", lw=2.0, label="envelope over all positions")], loc="upper center", fontsize=6.6, ncol=1)
    # (b) and (c): two approaches, as a problem / solution contrast (schematics; see caption)
    # revised 2026-12-03 (V01): no cross on panel b; each panel carries a plain statement about superposition
    PANEL = {False: dict(tint="#F7EDEF", border="#E3A9B2", badge=RED,  mark="", markc=RED, note="superposition is\nnot guaranteed"),
             True:  dict(tint="#EEF2F7", border="#B4C5DA", badge=BLUE, mark="✓", markc="#3F7F78", note="exact superposition\nby construction")}
    for col, (ttl, isop) in enumerate((("b  Load as a feature", False), ("c  Our response operator", True)), start=1):
        ax = fig.add_subplot(gs[:, col]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off"); p = PANEL[isop]
        ax.add_patch(FancyBboxPatch((0.015, 0.01), 0.97, 0.985, boxstyle="square,pad=0", fc=p["tint"], ec=p["border"], lw=1.1, zorder=0, transform=ax.transAxes, clip_on=False))
        ax.text(0.055, 0.95, ttl, transform=ax.transAxes, ha="left", va="center", fontsize=8.0, fontweight="bold", color="white", bbox=dict(boxstyle="square,pad=0.34", fc=p["badge"], ec="none"), zorder=6)
        ax.text(0.51, 0.845, p["note"], transform=ax.transAxes, ha="center", va="center", fontsize=7.2, fontweight="bold", color=p["badge"], zorder=6, linespacing=1.15).set_in_layout(False)
        if p["mark"]: ax.text(0.10, 0.845, p["mark"], transform=ax.transAxes, ha="center", va="center", fontsize=12, fontweight="bold", color=p["markc"], zorder=6)
        _box(ax, (0.05, 0.68), 0.40, 0.09, "structure", "#FFFFFF", GREY); _box(ax, (0.57, 0.68), 0.40, 0.09, "load", "#FFFFFF", ORANGE, tc=ORANGE)
        if not isop:
            _box(ax, (0.15, 0.47), 0.72, 0.13, "nonlinear network", "#EDD3D7", RED, bold=True)
            _arr(ax, (0.25, 0.668), (0.37, 0.612)); _arr(ax, (0.77, 0.668), (0.65, 0.612), ORANGE); _arr(ax, (0.51, 0.458), (0.51, 0.412))
            _box(ax, (0.15, 0.28), 0.72, 0.12, "forces for this load only", "#FFFFFF", GREY)
            ax.text(0.51, 0.145, "a new load position\nneeds a new query", ha="center", va="center", fontsize=6.9, color=RED, linespacing=1.3, zorder=4)
        else:
            _box(ax, (0.05, 0.55), 0.40, 0.05, "network", "#DCE4EE", BLUE); _arr(ax, (0.25, 0.668), (0.25, 0.612))
            _box(ax, (0.05, 0.36), 0.40, 0.12, "operator of\nthe structure", BLUE, "black", tc="white", bold=True); _arr(ax, (0.25, 0.538), (0.25, 0.492), BLUE)
            _arr(ax, (0.77, 0.668), (0.77, 0.44), ORANGE); _arr(ax, (0.77, 0.42), (0.46, 0.42), ORANGE); ax.text(0.62, 0.445, "multiply", fontsize=6.6, color=ORANGE, ha="center", va="bottom", zorder=4)
            _arr(ax, (0.25, 0.348), (0.25, 0.292)); _box(ax, (0.05, 0.14), 0.92, 0.14, "forces for any load,\nby superposition", "#FFFFFF", GREY)
            ax.text(0.51, 0.05, "computed once per structure,\nreused for every load position", ha="center", va="center", fontsize=6.9, color=BLUE, linespacing=1.3, zorder=4)
    save(fig, "v8_scene")


# ---------------------------------------------------------------------------------------------------------- Fig. 4
def fig_primary():
    """Is the envelope error of L lower than that of N on the sealed test, and what does the difference look like member by member?"""
    fig = plt.figure(figsize=(7.3, 6.3), constrained_layout=True); gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1.0], height_ratios=[1.75, 1.0])
    a = fig.add_subplot(gs[0, 0]); a.set_xlim(0, 0.15); rows = []; y = 0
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
    _dtag(a, "sealed test")
    a.text(0.149, y - 1.0, "blue number:\nreduction by L", fontsize=6.5, color=BLUE, ha="right", va="bottom", fontweight="bold")
    fig.legend(handles=V.LEG_LN, loc="outside upper center", ncol=3, fontsize=7.2, handletextpad=0.3, columnspacing=1.4)
    b = fig.add_subplot(gs[0, 1]); ks = (("env_dl_sw_both", "dead + live envelope"), ("hl93_service", "HL-93 service"), ("hl93_strength", "HL-93 strength"), ("rand_axles", "random axles"),
                                         ("rand_patch", "random patch"), ("rand_deadlive", "random dead + live"), ("rand_full", "random full deck"), ("ch_oneside", "one-sided patch"), ("ch_offset", "offset patch"))
    red = lambda s, k: [100 * (1 - l / n) for l, n in zip(sv("L_e150", s, k), sv("N_e150", s, k))]  # noqa: E731
    b.axhspan(0.5, 2.5, color="#F5EEDF", zorder=0); b.text(57.5, 1.5, "not used\nin training", fontsize=6.5, color=ORANGE, ha="right", va="center", fontweight="bold")
    for i, (k, _l) in enumerate(ks):
        for s, dy, col, mk in (("het_all", -0.17, BLUE, "o"), ("homog_all", 0.17, BLUE2, "s")):
            v = red(s, k); m = np.mean(v); b.plot([0, m], [i + dy, i + dy], color=col, lw=1.6, zorder=2, solid_capstyle="butt")
            b.scatter(v, [i + dy] * 3, s=8, color=GREY, zorder=3, linewidths=0); b.scatter([m], [i + dy], s=34, marker=mk, color=col, edgecolor="black", linewidths=0.8, zorder=4)
    b.axvline(0, color=DGREY, lw=1.0); b.set_xlim(0, 58); b.set_ylim(len(ks) - 0.5, -0.6); b.set_yticks(range(len(ks))); b.set_yticklabels([l for _k, l in ks], fontsize=7.5); b.tick_params(axis="y", length=0)
    b.set_xlabel("reduction of the P90 error by L against N (%)"); b.set_title("b  Other pre-declared load endpoints", loc="left"); _dtag(b, "sealed test")
    b.legend(handles=[Line2D([], [], marker="o", ls="-", lw=1.6, color=BLUE, ms=6, mec="black", mew=0.8, label="heterogeneous"),
                      Line2D([], [], marker="s", ls="-", lw=1.6, color=BLUE2, ms=6, mec="black", mew=0.8, label="homogeneous")], loc="center right", bbox_to_anchor=(1.0, 0.31), fontsize=7)
    # (c, d): member-by-member envelopes of two development girders
    Z = np.load(os.path.join(Y, "cases_dev_het.npz"))
    for col, (k, ttl) in enumerate((("worst_N", "c  Girder with the largest error of N"), ("worst_L", "d  Girder with the largest error of L"))):
        ax = fig.add_subplot(gs[1, col]); key = "girder|" + k; m = Z[key + "|mask"] > 0.5; FE, L, N = Z[key + "|FE"][m], Z[key + "|L"][m], Z[key + "|N"][m]; eL, eN = Z[key + "|err"]
        o = np.argsort(-FE); FE, L, N = FE[o], L[o], N[o]; r = np.arange(1, len(FE) + 1); nc = int(np.sum(FE >= 0.5 * FE[0])); dL, dN = (L - FE) / FE[0], (N - FE) / FE[0]
        lim = 1.7 * max(np.abs(dL).max(), np.abs(dN).max(), eL, eN); ax.axvspan(0.5, nc + 0.5, color="#F2F2F2", zorder=0); ax.axhline(0, color="black", lw=1.0, zorder=1)
        ax.vlines(r - 0.17, 0, dN, color=RED, lw=1.3, zorder=2); ax.vlines(r + 0.17, 0, dL, color=BLUE, lw=1.3, zorder=3)
        for e, c_, nm in ((eN, RED, "N"), (eL, BLUE, "L")):
            for sg in (1, -1): ax.plot([0.5, nc + 0.5], [sg * e] * 2, color=c_, lw=0.8, ls=(0, (4, 2)), zorder=1)
        ax.legend(handles=[Line2D([], [], color=RED, lw=1.6, label=f"N, endpoint error {eN:.3f}"), Line2D([], [], color=BLUE, lw=1.6, label=f"L, endpoint error {eL:.3f}")], loc="lower right", fontsize=6.6)
        ax.set_xlim(0.5, len(FE) + 0.5); ax.set_ylim(-lim, lim); ax.set_xlabel("main members, ordered by FE envelope"); ax.set_title(ttl, loc="left")
        if col == 0: ax.set_ylabel("(predicted - FE envelope)\n/ frame maximum")
        _dtag(ax, "development example, seed 0")
    save(fig, "v8_primary")


# ---------------------------------------------------------------------------------------------------------- Fig. 6
def fig_operator():
    """Is the operator of L closer to FE than the operator fitted to N, for which loads, in the worst case, and with which fitting loads?"""
    O = J(Y, "opeval_dev_L_N_Ns.json")["summary"]; R = J(Y, "opnorm_dev.json")
    fig, axs = plt.subplots(2, 2, figsize=(7.3, 5.6), constrained_layout=True); ax = axs[0]
    sets = (("deadlive", "dead + live"), ("in", "mixed\ntraining kinds"), ("axle1", "single axle,\none side")); x = np.arange(3)
    for a, (g, gname) in zip(ax, GRP):
        cur = {}
        for m, p, col, ls, lab, lw in (("N", "direct", RED2, "-", "N, queried directly", 1.4), ("N", "fit", RED, "--", "operator fitted to N", 1.8), ("L", "direct", BLUE, "-", "operator of L", 2.4)):
            v = np.array([[O[g][f"{m}_s{s}|{p}|{k}"]["f_med"]["P90"] for s in SEEDS] for k, _l in sets]); cur[(m, p)] = v.mean(1)
            a.fill_between(x, v.min(1), v.max(1), color=col, alpha=0.18, linewidth=0, zorder=1)
            a.plot(x, v.mean(1), color=col, ls=ls, lw=lw, marker="o", ms=5.5 if m == "L" else 4.5, mec="black" if m == "L" else "white", mew=0.8, zorder=3 if m == "L" else 2, label=lab)
        for i in range(3):
            lo, hi = cur[("L", "direct")][i], cur[("N", "fit")][i]; a.plot([i, i], [lo, hi], color=DGREY, lw=0.8, ls=":", zorder=1)
            a.text(i, 0.003, f"×{hi / lo:.2f}", fontsize=7.6, va="bottom", ha="center", color=DGREY, fontweight="bold", bbox=dict(boxstyle="square,pad=0.25", fc="#F2F2F2", ec="none"))
        a.set_xticks(x); a.set_xticklabels([l for _k, l in sets], fontsize=7.2); a.set_xlim(-0.3, 2.35); a.set_ylim(0, 0.115)
        a.set_title(("a  Force error by load case, " if g == "het" else "b  Force error by load case, ") + gname.split()[0].lower(), loc="left")
        a.set_xlabel("load set (not used in the linear fit)", fontsize=7.5); a.text(-0.27, 0.0138, "error of fitted N / error of L:", fontsize=6.6, color=DGREY, va="bottom", ha="left")
        a.set_ylabel("member-force error against FE (P90)")
    ax[0].legend(loc="upper left", fontsize=7)
    c = axs[1, 0]; rows = [r for n_, rr in R["rows"].items() for r in rr]; xx = np.array([r["N_s0"]["r_max"] for r in rows]); yy = np.array([r["L_s0"]["r_max"] for r in rows])
    lim = (0.008, 0.3); c.fill_between(lim, lim, [lim[0]] * 2, color="#DCE4EE", zorder=0); c.plot(lim, lim, color="black", lw=1.0, zorder=1)
    c.scatter(xx, yy, s=7, color=BLUE, alpha=0.4, linewidths=0, zorder=2); c.set_xscale("log"); c.set_yscale("log"); c.set_xlim(lim); c.set_ylim(lim)
    # revised 2026-12-03 (V06): r_max = sigma_max(Q^T (H - H_FE) W) / sigma_max(Q^T H_FE W), named by what it is
    c.set_xlabel("spectral-norm error, operator fitted to N"); c.set_ylabel("spectral-norm error, operator of L"); c.set_title("c  Normalised spectral-norm operator error", loc="left")
    from matplotlib.ticker import FixedLocator as _FL, NullLocator as _NL, FuncFormatter as _FF
    for _ax in (c.xaxis, c.yaxis):
        _ax.set_major_locator(_FL([0.01, 0.02, 0.05, 0.1, 0.2])); _ax.set_minor_locator(_NL()); _ax.set_major_formatter(_FF(lambda v, _: f"{v:g}"))
    c.text(0.96, 0.06, f"L smaller in\n{100 * np.mean(yy < xx):.0f} % of {len(xx)} frames", transform=c.transAxes, ha="right", va="bottom", fontsize=7.5, color=BLUE, fontweight="bold")
    c.text(0.05, 0.93, "L larger", transform=c.transAxes, ha="left", va="top", fontsize=7, color=DGREY)
    # (d) effect of the fitting loads: unit-load force error of the fitted operator, and its envelope error (values of RESULTS_Y_20261128.md, section 12)
    d = axs[1, 1]; names = (("mixed", "mixed kinds\n(used above)"), ("R2", "full training\nmixture"), ("unitR2", "+ unit load at\nevery node")); xs = np.arange(3)
    env = {"het": (0.0551, 0.0544, 0.0551), "homog": (0.0412, 0.0420, 0.0419)}; envL = {"het": 0.0383, "homog": 0.0287}
    for g, mk, dx in (("het", "o", -0.06), ("homog", "s", 0.06)):
        S = [J(Y, f"opeval2_dev_{n}.json")["summary"][g] for n, _l in names]
        u = np.array([[s_[f"N_s{s}|fit|unit"]["f_med"]["P90"] for s in SEEDS] for s_ in S]); uL = np.mean([S[0][f"L_s{s}|direct|unit"]["f_med"]["P90"] for s in SEEDS])
        d.plot(xs + dx, u.mean(1), color=RED, ls="--", lw=1.6, marker=mk, ms=5.5, mec="white", mew=0.8, zorder=3)
        d.plot(xs + dx, env[g], color=RED, ls="-", lw=1.6, marker=mk, ms=5.5, mec="white", mew=0.8, zorder=3)
        d.plot([-0.3, 2.3], [uL, uL], color=BLUE, lw=1.0, ls="--", zorder=1); d.plot([-0.3, 2.3], [envL[g]] * 2, color=BLUE, lw=1.0, ls="-", zorder=1)
    d.set_yscale("log"); d.set_ylim(0.02, 0.6); d.set_xlim(-0.35, 2.35); d.set_xticks(xs); d.set_xticklabels([l for _n, l in names], fontsize=7.0)
    d.set_ylabel("error against FE (P90)"); d.set_title("d  Effect of the fitting loads", loc="left")
    from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter
    d.yaxis.set_major_locator(FixedLocator([0.03, 0.04, 0.06, 0.1, 0.2, 0.4])); d.yaxis.set_minor_locator(NullLocator())
    d.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    d.legend(handles=[Line2D([], [], color=RED, ls="--", lw=1.6, label="fitted N, unit loads"), Line2D([], [], color=RED, ls="-", lw=1.6, label="fitted N, envelope"),
                      Line2D([], [], color=BLUE, ls="--", lw=1.0, label="L, unit loads"), Line2D([], [], color=BLUE, ls="-", lw=1.0, label="L, envelope"),
                      Line2D([], [], color=DGREY, ls="", marker="o", ms=5, label="heterogeneous"), Line2D([], [], color=DGREY, ls="", marker="s", ms=5, label="homogeneous")],
             loc="upper right", fontsize=6.4, ncol=2, columnspacing=1.0, handlelength=2.2)
    save(fig, "v8_operator")


if __name__ == "__main__":
    for f in (fig_scene, fig_primary, fig_operator):
        if len(sys.argv) < 2 or f.__name__ in sys.argv[1:]: f()
