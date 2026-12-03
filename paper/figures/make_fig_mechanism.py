"""Explanatory figure of the parameterisation (2026-11-29): from the whole operator to one of its rows on the smallest
possible example, a simply supported beam with three load positions and one response (the mid-span bending moment).

Rules followed for an explanatory figure:
  1. start from the smallest example in which the idea is complete, with numbers a reader can check by hand;
  2. show vectors and equations as geometry (a load case = a line in the plane of two influence ordinates);
  3. show a formula as a shape (force = sum of load x ordinate = total area of bars of width f_j and height h_j);
  4. one colour code throughout: blue = what the model holds for a frame (operator, influence ordinates), orange = loads
     (the data that flow through it), grey = responses, red = the nonlinear twin;
  5. whole first, then the detail (panel a is the whole map, panels b to e zoom into one row of it);
  6. every panel answers a question, written as its title.
Panels a to d use exact values of the beam. Panel e is a schematic: its lines are NOT computed from a trained model.

  python paper/figures/make_fig_mechanism.py     (run from the project root; writes paper/figures/v7_mechanism.pdf / .png)
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, Polygon, FancyBboxPatch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)))
BLUE, BLUE2, LBLUE, RED, RED2, ORANGE, LORANGE, GREY, LGREY, DGREY = "#004488", "#6699CC", "#DCE4EE", "#BB5566", "#E3A9B2", "#B5862A", "#F5EEDF", "#8C8C8C", "#D9D9D9", "#3A3A3A"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8.5, "axes.linewidth": 1.0,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42, "axes.titlesize": 8.6,
                     "axes.titleweight": "bold", "axes.edgecolor": DGREY, "xtick.color": DGREY, "ytick.color": DGREY, "text.color": "#1A1A1A"})
H = np.array([0.5, 1.0, 0.5])            # exact influence ordinates of the mid-span moment, span 4, unit loads at x = 1, 2, 3
arrow = lambda ax, a, b, col, lw=1.4, st="-|>": ax.add_patch(FancyArrowPatch(a, b, arrowstyle=st, mutation_scale=9, color=col, lw=lw, shrinkA=0, shrinkB=0, zorder=5))  # noqa: E731


def off(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)


def panel_whole(ax):
    ax.set_title("a  What does the model return for a frame?", loc="left", fontsize=8.2); off(ax); ax.set_xlim(0, 10); ax.set_ylim(0, 5.6)
    ax.text(0.95, 4.35, "frame", ha="center", fontsize=7.5, color=DGREY); xs = np.linspace(0.2, 1.7, 5)
    ax.plot([0.2, 1.7], [3.3, 3.3], color=DGREY, lw=1.6); ax.plot(xs[1:-1], [3.95] * 3, color=DGREY, lw=1.6)
    for a_, b_ in zip(xs, [xs[1], xs[1], xs[2], xs[3], xs[3]]): ax.plot([a_, b_], [3.3, 3.95], color=DGREY, lw=1.0)
    arrow(ax, (1.9, 3.6), (2.75, 3.6), DGREY)
    ax.add_patch(Rectangle((2.9, 1.3), 3.0, 3.2, fc=BLUE, ec="black", lw=1.6)); ax.text(4.4, 3.3, r"$H_\phi(\theta)$", color="white", ha="center", fontsize=12, fontweight="bold")
    ax.text(4.4, 2.5, "one row per\nmember force", color="white", ha="center", va="center", fontsize=7.2)
    ax.add_patch(Rectangle((2.9, 2.05), 3.0, 0.42, fc=BLUE2, ec="white", lw=1.0)); ax.text(2.8, 2.26, "row", ha="right", va="center", fontsize=7, color=BLUE)
    ax.text(4.4, 4.62, "one column per\nload position", ha="center", va="bottom", fontsize=6.6, color=BLUE, linespacing=0.95)
    ax.text(6.25, 2.9, r"$\times$", fontsize=13, ha="center", va="center"); ax.add_patch(Rectangle((6.6, 1.3), 0.55, 3.2, fc=ORANGE, ec="black", lw=1.0)); ax.text(6.6, 4.62, "load f", ha="center", fontsize=7.5, color=ORANGE, fontweight="bold")
    ax.text(7.55, 2.9, "=", fontsize=13, ha="center", va="center"); ax.add_patch(Rectangle((7.95, 1.3), 0.55, 3.2, fc=LGREY, ec="black", lw=1.0)); ax.text(8.75, 4.62, "forces", ha="center", fontsize=7.5, color=DGREY, fontweight="bold")
    ax.text(0.1, 0.62, "blue: held by the model for this frame", fontsize=6.6, color=BLUE); ax.text(0.1, 0.18, "ochre: loads (any position or combination);  grey: responses", fontsize=6.6, color=DGREY)
    ax.add_patch(FancyArrowPatch((5.95, 2.26), (9.75, 2.26), arrowstyle="-|>", mutation_scale=9, color=BLUE2, lw=1.2, ls="--", zorder=1)); ax.text(9.85, 2.6, "b", fontsize=8.6, fontweight="bold", color=BLUE, ha="right")


def panel_row(ax):
    ax.set_title("b  What is one row? An influence line (smallest example)", loc="left", fontsize=8.2); off(ax); ax.set_xlim(-0.6, 4.9); ax.set_ylim(-2.35, 1.45)
    ax.plot([0, 4], [0, 0], color=DGREY, lw=3, solid_capstyle="butt"); ax.add_patch(Polygon([[0, 0], [-0.16, -0.24], [0.16, -0.24]], fc=GREY, ec=DGREY)); ax.add_patch(Polygon([[4, 0], [3.84, -0.24], [4.16, -0.24]], fc=GREY, ec=DGREY))
    for j, x in enumerate((1, 2, 3)):
        arrow(ax, (x, 0.95), (x, 0.06), ORANGE, 1.8); ax.text(x, 1.05, f"$f_{j + 1}$", color=ORANGE, ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.plot([2, 2], [-0.12, 0.12], color="black", lw=1.2); ax.text(2.12, -0.33, "mid-span moment s", fontsize=7, color=DGREY, ha="left", va="top")
    y0 = -0.75; ax.plot([0, 4], [y0, y0], color=GREY, lw=0.8); xx = np.array([0, 1, 2, 3, 4.0]); hh = np.array([0, 0.5, 1.0, 0.5, 0]) * 0.8
    ax.fill_between(xx, y0, y0 - hh, color=LBLUE, zorder=1); ax.plot(xx, y0 - hh, color=BLUE, lw=2, zorder=2)
    for j, x in enumerate((1, 2, 3)):
        ax.plot([x, x], [y0, y0 - H[j] * 0.8], color=BLUE, lw=1.2, zorder=3); ax.scatter([x], [y0 - H[j] * 0.8], s=26, color=BLUE, edgecolor="black", linewidths=0.8, zorder=4)
        ax.text(x + (-0.1 if j == 0 else 0.08), y0 - H[j] * 0.8 - (0.12 if j == 0 else 0.07), f"$h_{j + 1}$ = {H[j]:.1f}", color=BLUE, fontsize=7.6, ha="right" if j == 0 else "left", va="top", fontweight="bold")
    ax.text(-0.5, y0 - 0.35, "influence\nline", color=BLUE, fontsize=7.2, ha="left", va="center")
    ax.text(4.85, -2.0, "s = $h_1 f_1 + h_2 f_2 + h_3 f_3$", fontsize=8.6, ha="right", va="center", fontweight="bold")
    ax.text(0.0, -2.0, "span 4, loads at 1, 2, 3", fontsize=6.6, ha="left", va="center", color=DGREY)


def panel_area(ax):
    ax.set_title("c  How do loads combine? Force as an area", loc="left"); ax.set_xlim(-0.3, 15.6); ax.set_ylim(0, 1.5)
    cases = (("load case A", (2, 1, 0)), ("load case B", (0, 1, 2)), ("A and B together", (2, 2, 2))); x0 = 0.0
    for name, f in cases:
        x = x0; tot = 0.0
        for j in range(3):
            if f[j] > 0:
                ax.add_patch(Rectangle((x, 0), f[j], H[j], fc=LBLUE, ec=BLUE, lw=1.3, zorder=2)); ax.text(x + f[j] / 2, H[j] / 2, f"{f[j] * H[j]:.1f}", ha="center", va="center", fontsize=7.4, color=BLUE, fontweight="bold")
                ax.plot([x, x + f[j]], [-0.0, -0.0], color=ORANGE, lw=4, solid_capstyle="butt", zorder=3, clip_on=False); ax.text(x + f[j] / 2, -0.09, f"$f_{j + 1}$={f[j]}", ha="center", va="top", fontsize=6.6, color=ORANGE)
                x += f[j]; tot += f[j] * H[j]
        w = sum(f); ax.text(x0 + w / 2, 1.33, name, ha="center", fontsize=7.4, fontweight="bold"); ax.text(x0 + w / 2, 1.15, f"s = area = {tot:.1f}", ha="center", fontsize=7.4, color=DGREY)
        x0 += w + 1.3
    ax.text(3.65, 0.45, "+", fontsize=14, ha="center", va="center"); ax.text(8.25, 0.45, "=", fontsize=14, ha="center", va="center")
    ax.set_yticks([0, 0.5, 1.0]); ax.set_ylabel("ordinate h (blue)", color=BLUE, fontsize=7.6); ax.set_xticks([]); ax.spines["bottom"].set_visible(False)
    ax.text(15.5, -0.3, "bar width = load (ochre);  bar height = influence ordinate (blue);  number in a bar = its area", ha="right", va="top", fontsize=6.6, color=DGREY, clip_on=False)


def lines(ax, cases, col, lw=1.4, ls="-", labels=None, al=1.0):
    hh = np.linspace(-0.2, 1.5, 2)
    for k, (f1, f2, s) in enumerate(cases):
        ax.plot(hh, (s - f1 * hh) / f2, color=col, lw=lw, ls=ls, alpha=al, zorder=2)
        if labels: ax.text(*labels[k][:2], labels[k][2], fontsize=6.4, color=col, ha="left", va="center", rotation=labels[k][3])


def plane(ax, title):
    ax.set_title(title, loc="left", fontsize=8.2); ax.set_xlim(0, 1.15); ax.set_ylim(0.35, 1.75); ax.set_xlabel("ordinate $h_1$", fontsize=7.8); ax.set_ylabel("ordinate $h_2$", fontsize=7.8)
    ax.set_xticks([0, 0.5, 1.0]); ax.set_yticks([0.5, 1.0, 1.5]); ax.tick_params(labelsize=7)


def panel_L(ax):
    plane(ax, "d  What does one load case say about the row?"); T = ((3, 1), (1, 1), (1, 3)); cases = [(a, b, a * H[0] + b * H[1]) for a, b in T]
    lines(ax, cases, ORANGE, labels=((0.31, 1.66, "case 1:  3$h_1$ + $h_2$ = 2.5", 0), (0.02, 1.55, "case 2", 0), (0.02, 1.215, "case 3", 0)))
    ax.scatter([H[0]], [H[1]], s=190, marker="*", color=BLUE, edgecolor="black", linewidths=0.9, zorder=5)
    ax.annotate("the row: the one point\non every line", xy=(H[0], H[1]), xytext=(0.66, 1.38), fontsize=7.2, color=BLUE, fontweight="bold", ha="left", arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.8))
    ax.text(0.03, 0.40, "one combined load case = one line", fontsize=6.6, color=ORANGE, fontweight="bold")


def panel_N(ax):
    plane(ax, "e  A row fitted to a model's answers (schematic)"); T = ((3, 1), (1, 1), (1, 3)); ds = (0.42, -0.10, -0.42)
    cases = [(a, b, a * H[0] + b * H[1] + d) for (a, b), d in zip(T, ds)]; lines(ax, cases, RED, lw=1.3)
    P = []
    for i in range(3):
        for j in range(i + 1, 3):
            A_ = np.array([[cases[i][0], cases[i][1]], [cases[j][0], cases[j][1]]]); P.append(np.linalg.solve(A_, [cases[i][2], cases[j][2]]))
    P = np.array(P); ax.add_patch(Polygon(P, fc=RED2, ec="none", alpha=0.55, zorder=1))
    A_ = np.array([[c[0], c[1]] for c in cases]); fit = np.linalg.lstsq(A_, np.array([c[2] for c in cases]), rcond=None)[0]
    ax.scatter([H[0]], [H[1]], s=120, marker="*", color=BLUE, edgecolor="black", linewidths=0.8, zorder=5); ax.text(H[0] - 0.03, H[1] - 0.045, "true row", fontsize=6.6, color=BLUE, ha="right", va="top")
    ax.scatter([fit[0]], [fit[1]], s=46, marker="o", facecolor="white", edgecolor=RED, linewidths=1.8, zorder=6)
    # revised 2026-12-03 (V02): neutral label instead of "closest to the answers, not to the truth"
    ax.annotate("row fitted afterwards:\nleast-squares fit to\npredicted responses", xy=fit, xytext=(0.66, 1.36), fontsize=7.0, color=RED, fontweight="bold", ha="left", arrowprops=dict(arrowstyle="-", color=RED, lw=0.8))
    ax.text(0.03, 0.40, "the answers are the targets; their lines need not meet", fontsize=6.6, color=RED, fontweight="bold")


def main():
    fig = plt.figure(figsize=(7.3, 7.45))
    gs = fig.add_gridspec(3, 12, height_ratios=[0.95, 0.68, 1.25], hspace=0.40, wspace=1.6, left=0.07, right=0.985, top=0.925, bottom=0.05)
    aw = fig.add_subplot(gs[0, 0:5]); ar = fig.add_subplot(gs[0, 5:12]); ac = fig.add_subplot(gs[1, 0:12])
    al = fig.add_subplot(gs[2, 0:6]); an = fig.add_subplot(gs[2, 6:12])
    panel_whole(aw); panel_row(ar); panel_area(ac); panel_L(al); panel_N(an)
    aw.set_anchor("S"); ar.set_anchor("S")   # fixed-aspect panels sit on the row below; spare height goes to the cropped top
    cards = [(aw, "a", r"Parameterisation:  $\hat{\mathbf{s}} = \mathbf{H}_\phi(\theta)\,\mathbf{f}$", BLUE),
             (ar, "b", "One row = one influence line", BLUE),
             (ac, "c", "Superposition = adding areas", BLUE),
             (al, "d", "Each load case constrains the row", BLUE),
             (an, "e", "A row fitted afterwards (schematic)", RED)]
    fig.canvas.draw()
    for ax in (aw, ar):                      # close the gap above panel c
        p = ax.get_position(); ax.set_position([p.x0, p.y0 - 0.022, p.width, p.height]); ax.set_anchor("C")
    fig.canvas.draw()
    for ax, letter, ttl, col in cards:
        ax.set_title("", loc="left")
        p = ax.get_position(); px, py = 0.008, 0.011
        fig.add_artist(FancyBboxPatch((p.x0 - px, p.y0 - py), p.width + 2 * px, p.height + 2 * py,
                       boxstyle="square,pad=0", fc="none", ec="#BDBDBD", lw=1.0,
                       transform=fig.transFigure, zorder=0, clip_on=False))
        fig.text(p.x0 - px + 0.006, p.y0 + p.height + py, letter + "   " + ttl, ha="left", va="center",
                 fontsize=7.7, fontweight="bold", color="white",
                 bbox=dict(boxstyle="square,pad=0.32", fc=col, ec="none"), zorder=10)
    fig.savefig(os.path.join(OUT, "v7_mechanism.pdf"), bbox_inches="tight", pad_inches=0.04); fig.savefig(os.path.join(OUT, "v7_mechanism.png"), dpi=300, bbox_inches="tight", pad_inches=0.04); print("written v7_mechanism")


if __name__ == "__main__":
    main()
