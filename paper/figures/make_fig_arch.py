"""Network architecture of model L drawn on the frame itself (2026-12-01). Every step is shown on the same small
tied-arch graph: the structure stream (message passing, then a feature vector per node and per member) and the load
stream (lift of the load into node states, propagation rounds that spread the state, read-out to member forces).
The panels show which operations act on which nodes and members; no values are plotted. Output: paper/figures/arch_v8.pdf / .png.

  python paper/figures/make_fig_arch.py      (run from the project root)
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle, Polygon, Circle
from matplotlib.collections import LineCollection

OUT = os.path.dirname(os.path.abspath(__file__))
BLUE, BLUE2, RED, RED2, ORANGE, GREY, LGREY, DGREY = "#004488", "#6699CC", "#BB5566", "#E3A9B2", "#B5862A", "#8C8C8C", "#D9D9D9", "#3A3A3A"
TEAL, TEAL2 = "#3F7F78", "#A9C9C4"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "pdf.fonttype": 42, "svg.fonttype": "none", "text.color": "#1A1A1A", "mathtext.fontset": "dejavusans"})
FW, FH = 6.0, 4.5     # revised 2026-12-03 (V03): taller canvas for larger labels; included at \linewidth = 390 pt (scale about 0.91)

# ---------------- the graph: tied arch, 7 tie nodes + 5 arch nodes ----------------
tx = np.linspace(0, 1, 7)
XY = np.vstack([np.c_[tx, np.zeros(7)], np.c_[tx[1:6], 0.40 * np.sin(np.pi * tx[1:6])]])
TIE = [(i, i + 1) for i in range(6)]
ARCH = [(0, 7)] + [(7 + i, 8 + i) for i in range(4)] + [(11, 6)]
HANG = [(i, 6 + i) for i in range(1, 6)]
MEM = TIE + ARCH + HANG
KIND = ["tie"] * len(TIE) + ["arch"] * len(ARCH) + ["hanger"] * len(HANG)
N = len(XY)
A = np.zeros((N, N))
for a, b in MEM:
    A[a, b] = A[b, a] = 1
Anorm = A / A.sum(1, keepdims=True)
LOADNODE = 2


def diffuse(k, glob=False):
    h = np.zeros(N); h[LOADNODE] = 1.0
    for _ in range(k):
        h = h + Anorm @ h
        if glob:
            h = h + 0.15 * h.mean()
    return h / h.max()


def P(ox, oy, s):
    return np.c_[ox + XY[:, 0] * s, oy + XY[:, 1] * s * FW / FH]


def supports(ax, Q, s):
    for k in (0, 6):
        x0, y0 = Q[k]; d = 0.012 * s / 0.15
        ax.add_patch(Polygon([[x0, y0], [x0 - d, y0 - 1.7 * d * FW / FH / 1.4], [x0 + d, y0 - 1.7 * d * FW / FH / 1.4]], fc=DGREY, ec="none", zorder=4))


def graph(ax, ox, oy, s=0.15, nvals=None, ecols=None, elw=1.3, ncol=None, nsize=16, empty_nodes=True):
    Q = P(ox, oy, s)
    seg = [[Q[a], Q[b]] for a, b in MEM]
    ax.add_collection(LineCollection(seg, colors=ecols if ecols is not None else "#BDBDBD", linewidths=elw, zorder=3, capstyle="round"))
    supports(ax, Q, s)
    if nvals is not None:
        cm = plt.cm.Blues
        for i, (x, y) in enumerate(Q):
            v = nvals[i]
            if v < 0.02 and empty_nodes:
                ax.scatter([x], [y], s=nsize, fc="white", ec=GREY, lw=0.7, zorder=5)
            else:
                ax.scatter([x], [y], s=nsize + 30 * v, fc=cm(0.3 + 0.7 * v), ec=BLUE, lw=0.6, zorder=5)
    elif ncol is not None:
        ax.scatter(Q[:, 0], Q[:, 1], s=nsize, fc=ncol, ec="white", lw=0.5, zorder=5)
    return Q


def card(ax, x0, x1, y0, y1, title, col, tint="#FFFFFF"):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="square,pad=0", fc=tint, ec="#BDBDBD", lw=0.9, zorder=1))
    ax.text(x0 + 0.009, y1 - 0.030, title, ha="left", va="center", fontsize=7.6, fontweight="bold", color=col, zorder=7)


def arr(ax, p, q, col=DGREY, lw=1.5, ms=10, ls="-", z=6, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, color=col, lw=lw, zorder=z, shrinkA=0, shrinkB=0,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}"))


def hub(ax, Q, col, y_above, alpha=0.9, r=0.008):
    c = np.array([Q[:, 0].mean(), y_above])
    for q in Q:
        ax.plot([c[0], q[0]], [c[1], q[1]], color=col, lw=0.45, ls=(0, (2, 1.6)), zorder=2, alpha=alpha)
    ax.add_patch(Circle(c, r, fc=col, ec="white", lw=0.6, zorder=6))
    return c


def chanbar(ax, x, y, vals, w=0.009, h=0.009, cmap=plt.cm.Blues, edge=BLUE):
    for j, v in enumerate(vals):
        ax.add_patch(Rectangle((x, y + j * h), w, h, fc=cmap(0.25 + 0.7 * v), ec="white", lw=0.3, zorder=7))
    ax.add_patch(Rectangle((x, y), w, h * len(vals), fc="none", ec=edge, lw=0.6, zorder=8))


def tag(ax, x, y, text, ha="center", fs=7.3):
    """Red dashed tag: present in the nonlinear twin N only."""
    ax.text(x, y, text, ha=ha, va="center", fontsize=fs, color=RED, zorder=9, linespacing=1.0,
            bbox=dict(boxstyle="square,pad=0.2", fc="#F7EDEF", ec=RED, lw=0.9, ls=(0, (2.5, 1.5))))


def vblock(ax, x, w, text, fc, ec, tc, y=0.762, h=0.188, fs=8.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0", fc=fc, ec=ec, lw=1.1, zorder=5))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", rotation=90, fontsize=fs, color=tc, fontweight="bold", zorder=6, linespacing=1.05)


def zoom(ax, bx0, bx1, px0, px1, col, yb=0.762, yp=0.665):
    for a, b in ((bx0, px0), (bx1, px1)):
        ax.plot([a, b], [yb, yp], color=col, lw=0.7, ls=(0, (3, 2)), zorder=2)


def panel(ax, x0, x1, title, col, y0=0.13, y1=0.665):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="square,pad=0", fc="#FFFFFF", ec=col, lw=1.0, zorder=1))
    ax.text((x0 + x1) / 2, y0 + 0.030, title, ha="center", va="center", fontsize=9.0, fontweight="bold", color=col, zorder=7)


def main():
    # revised 2026-12-03 (V03): all labels enlarged (smallest 7.2 pt in the figure = about 6.5 pt printed; block and panel
    # titles 8.6-9.0 pt = about 8 pt printed); long sentences and matrix details removed from the panels (they are in the caption
    # and in the appendix). Symbols unchanged: A, a, b, c, d, R, f, theta, h, m_i, z_i, g, t_i, t_ij, s_F as in the appendix.
    fig = plt.figure(figsize=(FW, FH))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    CAP, LAB = 7.4, 7.3

    # =============================== TOP: overview pipeline ===============================
    ax.add_patch(FancyBboxPatch((0.010, 0.735), 0.980, 0.265, boxstyle="square,pad=0", fc="#F2F2F2", ec="none", zorder=0))
    ax.text(0.020, 0.975, "Model L", ha="left", va="center", fontsize=9.6, fontweight="bold", color=BLUE)
    yc = 0.854
    graph(ax, 0.020, 0.835, s=0.085, ecols=DGREY, elw=1.3, ncol=DGREY, nsize=6)
    ax.text(0.0625, 0.800, "frame $\\theta$", ha="center", va="center", fontsize=LAB + 0.4, color=DGREY)
    arr(ax, (0.108, yc), (0.128, yc), col=TEAL, lw=1.4, ms=8)
    vblock(ax, 0.130, 0.056, "Structure\nnetwork", TEAL, TEAL, "white")
    arr(ax, (0.188, yc), (0.204, yc), col=TEAL, lw=1.4, ms=8)
    chips = ["$\\mathbf{A}$", "$a$", "$b$", "$c$", "$d$", "$\\mathbf{R}$"]
    for q, t in enumerate(chips):
        cx = 0.207 + (q % 3) * 0.030; cy = 0.862 - (q // 3) * 0.052
        ax.add_patch(FancyBboxPatch((cx, cy), 0.026, 0.042, boxstyle="square,pad=0.002", fc=TEAL, ec="none", zorder=5))
        ax.text(cx + 0.013, cy + 0.021, t, ha="center", va="center", fontsize=8.4, color="white", zorder=6)
    ax.text(0.250, 0.785, "coefficients", ha="center", va="center", fontsize=LAB + 0.4, color=TEAL)

    ax.text(0.338, yc, "load $\\mathbf{f}$", ha="center", va="center", fontsize=8.6, color=ORANGE, fontweight="bold")
    arr(ax, (0.381, yc), (0.408, yc), col=ORANGE, lw=1.6, ms=9)
    vblock(ax, 0.410, 0.048, "Lift", "#B4C5DA", BLUE, "#1A1A1A")
    arr(ax, (0.460, yc), (0.546, yc), col=BLUE, lw=1.6, ms=9)
    vblock(ax, 0.548, 0.064, "Propagation\n$\\times\\,8$ rounds", BLUE, "black", "white", fs=8.2)
    arr(ax, (0.614, yc), (0.696, yc), col=BLUE, lw=1.6, ms=9)
    vblock(ax, 0.698, 0.048, "Read-out", "#B4C5DA", BLUE, "#1A1A1A")
    arr(ax, (0.748, yc), (0.834, yc), col=BLUE, lw=1.6, ms=9)
    ax.add_patch(FancyBboxPatch((0.836, 0.812), 0.137, 0.088, boxstyle="square,pad=0", fc="white", ec=BLUE, lw=1.1, zorder=5))
    ax.text(0.9045, 0.877, "member forces", ha="center", va="center", fontsize=LAB, color="#1A1A1A", zorder=6)
    ax.text(0.9045, 0.837, "$\\hat{\\mathbf{s}}=\\mathbf{H}_\\phi(\\theta)\\,\\mathbf{f}$", ha="center", va="center", fontsize=8.2, zorder=6)
    arr(ax, (0.9045, 0.811), (0.9045, 0.793), col=DGREY, lw=1.2, ms=7)
    ax.text(0.9045, 0.763, "envelope,\ngoverning member", ha="center", va="center", fontsize=LAB, color=DGREY, linespacing=1.1)

    # coefficients feed every block of the load stream (dashed, from above)
    yf = 0.968
    ax.plot([0.250, 0.250], [0.906, yf], color=TEAL, lw=1.0, ls=(0, (3, 2)), zorder=3)
    ax.plot([0.250, 0.722], [yf, yf], color=TEAL, lw=1.0, ls=(0, (3, 2)), zorder=3)
    for x in (0.434, 0.580, 0.722):
        arr(ax, (x, yf), (x, 0.951), col=TEAL, lw=1.0, ms=6, ls=(0, (3, 2)))
    ax.text(0.486, yf + 0.018, "fixed by the structure, shared by every load", ha="center", va="center", fontsize=LAB, color=TEAL, style="italic")

    # the only additions of the nonlinear twin N
    tag(ax, 0.503, 0.905, "+ bias\n+ GELU")
    tag(ax, 0.655, 0.905, "+ bias\n+ GELU")
    tag(ax, 0.791, 0.912, "+ bias")

    # =============================== BOTTOM: zoom-in panels ===============================
    PX = [(0.010, 0.262), (0.274, 0.474), (0.486, 0.756), (0.768, 0.990)]
    zoom(ax, 0.130, 0.186, *PX[0], TEAL); zoom(ax, 0.410, 0.458, *PX[1], BLUE); zoom(ax, 0.548, 0.612, *PX[2], BLUE); zoom(ax, 0.698, 0.746, *PX[3], BLUE)
    panel(ax, *PX[0], "Structure network", TEAL); panel(ax, *PX[1], "Lift", BLUE)
    panel(ax, *PX[2], "Propagation round", BLUE); panel(ax, *PX[3], "Read-out", BLUE)

    # --- structure network: message passing -> trunks ---
    gs_, ss = 0.420, 0.100
    Q = graph(ax, 0.020, gs_, s=ss, ecols="#BDBDBD", elw=1.1, ncol=TEAL, nsize=9)
    for a, b in ((1, 2), (2, 3), (4, 5), (7, 8), (9, 10), (3, 9), (1, 7), (5, 11)):
        for p, q in ((Q[a], Q[b]), (Q[b], Q[a])):
            ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=4, color=TEAL, lw=0.7,
                                         connectionstyle="arc3,rad=0.35", zorder=6, shrinkA=3, shrinkB=3))
    c = hub(ax, Q, TEAL, gs_ + 0.140, alpha=0.6, r=0.007)
    ax.text(c[0], c[1] + 0.030, "virtual node", fontsize=LAB, color=TEAL, ha="center", va="center")
    arr(ax, (0.124, gs_ + 0.035), (0.146, gs_ + 0.035), col=TEAL, lw=1.2, ms=7)
    ecol = {"tie": TEAL2, "arch": TEAL, "hanger": "#6FA39C"}
    Q = graph(ax, 0.152, gs_, s=ss, ecols=[ecol[k] for k in KIND], elw=2.2, ncol="white", nsize=3)
    rng = np.random.default_rng(3)
    for k, (x, y) in enumerate(Q):
        vals = np.clip(0.2 + 0.6 * rng.random(3) + (0.2 if k >= 7 else 0), 0, 1)
        chanbar(ax, x - 0.004, y + 0.008, vals, w=0.008, h=0.0095, cmap=plt.cm.Greys, edge=TEAL)
    ax.text(0.070, 0.355, "message\npassing", ha="center", va="center", fontsize=LAB, color=DGREY, linespacing=1.1)
    ax.text(0.202, 0.355, "trunks\n$\\mathbf{t}_i$, $\\mathbf{t}_{ij}$", ha="center", va="center", fontsize=LAB, color=DGREY, linespacing=1.1)
    ax.text(0.136, 0.245, "geometry, stiffness;\nno load input", ha="center", va="center", fontsize=CAP, color=TEAL, linespacing=1.15)

    # --- lift ---
    gy, sg = 0.395, 0.160; oxl = PX[1][0] + (PX[1][1] - PX[1][0] - sg) / 2
    Q = graph(ax, oxl, gy, s=sg, nvals=np.eye(N)[LOADNODE], nsize=18)
    xl, yl = Q[LOADNODE]
    arr(ax, (xl, yl + 0.130), (xl, yl + 0.016), col=ORANGE, lw=2.0, ms=9)
    ax.text(xl + 0.010, yl + 0.142, "load $\\mathbf{f}$", fontsize=8.0, color=ORANGE, fontweight="bold", ha="left", va="center")
    chanbar(ax, xl - 0.021, yl + 0.016, [0.9, 0.5, 0.75, 0.3, 0.6, 0.85], w=0.011, h=0.0125)
    ax.plot([xl - 0.005, xl - 0.011], [yl + 0.006, yl + 0.016], color=BLUE, lw=0.6, zorder=6)
    ax.text((PX[1][0] + PX[1][1]) / 2, 0.255, "node state $\\mathbf{h}^0_i$\nzero where unloaded",
            ha="center", va="center", fontsize=CAP, color=DGREY, linespacing=1.25)

    # --- one propagation round ---
    sp = 0.170; oxp = PX[2][0] + (PX[2][1] - PX[2][0] - sp) / 2; gp = 0.375
    Q = P(oxp, gp, sp)
    ax.add_collection(LineCollection([[Q[a], Q[b]] for a, b in MEM], colors="#BDBDBD", linewidths=1.2, zorder=3))
    supports(ax, Q, sp)
    c = hub(ax, Q, ORANGE, gp + 0.175, alpha=0.6, r=0.008)
    ax.scatter(Q[:, 0], Q[:, 1], s=18, fc="white", ec=BLUE, lw=0.9, zorder=5)
    for a, b in ((2, 1), (2, 3), (2, 8), (9, 10), (4, 10)):
        ax.add_patch(FancyArrowPatch(Q[b], Q[a], arrowstyle="-|>", mutation_scale=6, color=BLUE, lw=1.0,
                                     connectionstyle="arc3,rad=0.4", zorder=6, shrinkA=4, shrinkB=4))
    xs, ys = Q[10]
    ax.add_patch(FancyArrowPatch((xs + 0.006, ys + 0.010), (xs - 0.006, ys + 0.010), arrowstyle="-|>", mutation_scale=5,
                                 color=TEAL, lw=0.9, connectionstyle="arc3,rad=-2.2", zorder=6))
    ax.text(c[0], c[1] + 0.035, "global exchange $\\mathbf{g}$", fontsize=LAB, color=ORANGE, ha="center", va="center")
    ax.text(PX[2][0] + 0.006, gp + 0.150, "local\nmixing\n$\\mathbf{m}_i$", fontsize=LAB, color=BLUE, ha="left", va="center", linespacing=1.05)
    ax.text(PX[2][1] - 0.006, gp + 0.150, "self\nterm\n$\\mathbf{z}_i$", fontsize=LAB, color=TEAL, ha="right", va="center", linespacing=1.05)
    ax.text((PX[2][0] + PX[2][1]) / 2, 0.255, "every term is\nlinear in $\\mathbf{h}$",
            ha="center", va="center", fontsize=CAP, color=DGREY, linespacing=1.25)

    # --- read-out ---
    sr = 0.150; oxr = PX[3][0] + (PX[3][1] - PX[3][0] - sr) / 2; gr = 0.395
    Q = P(oxr, gr, sr)
    ax.add_collection(LineCollection([[Q[a], Q[b]] for a, b in MEM], colors="#BDBDBD", linewidths=1.2, zorder=3))
    supports(ax, Q, sr)
    ax.scatter(Q[:, 0], Q[:, 1], s=10, fc="white", ec=GREY, lw=0.7, zorder=5)
    ea, eb = 8, 9
    ax.plot([Q[ea][0], Q[eb][0]], [Q[ea][1], Q[eb][1]], color=BLUE, lw=3.2, zorder=4, solid_capstyle="round")
    for k, dxx, lab in ((ea, -0.036, "$\\mathbf{h}_i$"), (eb, 0.024, "$\\mathbf{h}_j$")):
        ax.scatter([Q[k][0]], [Q[k][1]], s=20, fc=plt.cm.Blues(0.75), ec=BLUE, lw=0.8, zorder=6)
        chanbar(ax, Q[k][0] + dxx, Q[k][1] + 0.018, [0.8, 0.4, 0.65, 0.3, 0.7, 0.5], w=0.011, h=0.0125)
        ax.plot([Q[k][0], Q[k][0] + dxx + 0.0055], [Q[k][1], Q[k][1] + 0.018], color=BLUE, lw=0.6, zorder=5)
        ax.text(Q[k][0] + dxx + (-0.014 if dxx < 0 else 0.025), Q[k][1] + 0.060, lab, fontsize=8.4, color=BLUE, ha="center", va="center")
    mx, my = (Q[ea] + Q[eb]) / 2
    arr(ax, (mx, my - 0.014), (mx, gr - 0.030), col=BLUE, lw=1.1, ms=7)
    ax.text((PX[3][0] + PX[3][1]) / 2, 0.255, "$\\hat{\\mathbf{s}}_e=s_F\\,\\mathbf{R}\\,[\\mathbf{h}_i;\\mathbf{h}_j]$\nfrom the two end states",
            ha="center", va="center", fontsize=CAP, color=DGREY, linespacing=1.3)

    # bottom: the two models in one line each
    ax.text(0.010, 0.085, "L (proposed):", ha="left", va="center", fontsize=8.0, color=BLUE, fontweight="bold")
    ax.text(0.168, 0.085, "every map acting on the load state $\\mathbf{h}$ is linear (no bias, no activation)",
            ha="left", va="center", fontsize=CAP, color="#1A1A1A")
    ax.text(0.010, 0.035, "N (nonlinear twin):", ha="left", va="center", fontsize=8.0, color=RED, fontweight="bold")
    ax.text(0.226, 0.035, "L plus the red dashed additions; superposition not guaranteed",
            ha="left", va="center", fontsize=CAP, color="#1A1A1A")

    fig.savefig(os.path.join(OUT, "arch_v8.pdf"), bbox_inches="tight", pad_inches=0.03)
    fig.savefig(os.path.join(OUT, "arch_v8.png"), dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig); print("written arch_v8")

if __name__ == "__main__":
    main()
