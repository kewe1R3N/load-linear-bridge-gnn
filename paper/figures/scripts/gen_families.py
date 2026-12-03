"""Figure fig:families: one generated structure per bridge-frame family, drawn from the
TRAINING split only, and the primary patch-placement sweep on the tied arch.

Reads ONLY the training files
  /home/kewei/FEA_ds2/sprint_x_{family}_het/truss_train/truss_XXXXX.npz
(the heterogeneous training versions, on which the models are trained; the training
list of code/eaai_common_L.train_file_list_hash). No development, test, sealed or
calibration file is opened (guarded below).

Member roles come from the stored per-member role ids (ds2_beam_role, ds2_member_role)
and the role lists stored in ds2_meta (role_names, main_roles, transverse_roles).
The patch placements are produced by code/loadcases_L.Deck.sweep_patch, the same code
that generates the primary sweep (patch of one fifth of the span at 20 positions).
"""
import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Polygon, FancyArrowPatch, Rectangle  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "code"))
from loadcases_L import Deck  # noqa: E402

DS2 = "/home/kewei/FEA_ds2"
# (family, training index, panel title)
CHOICE = [("arch", 1, "a  Tied arch"),
          ("vierendeel", 2, "b  Vierendeel frame"),
          ("girder", 3, "c  Multi-girder grillage")]
# per-panel view (azimuth, elevation) in degrees; the long grillage is viewed nearly in elevation
VIEW = {"arch": (-14.0, 22.0), "vierendeel": (-14.0, 22.0), "girder": (-3.0, 58.0)}
SWEEP_FAMILY = "arch"
C_EDIT = "#E07B00"
SWEEP_SHOW = (2, 13)     # two of the 20 placements of the patch sweep


def train_path(fam, idx):
    d = f"{DS2}/sprint_x_{fam}_het/truss_train"
    files = sorted(f for f in os.listdir(d) if f.endswith(".npz"))[:1500]
    p = os.path.join(d, files[idx])
    low = p.lower()
    assert "truss_train" in p and not any(s in low for s in ("test", "sealed", "calib", "_cal", "audit")), p
    return p


plt.rcParams.update({
    "font.size": 8, "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "text.color": "#1A1A1A",
    "mathtext.fontset": "dejavusans", "axes.labelsize": 8, "legend.fontsize": 7.5,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
})
C_MAIN = "#004488"
C_TRANS = "#8C8C8C"
C_OTHER = "#BDBDBD"
C_LOAD = "#B5862A"

AZ, EL = np.deg2rad(-14.0), np.deg2rad(22.0)


def set_view(fam):
    global AZ, EL
    AZ, EL = np.deg2rad(VIEW[fam][0]), np.deg2rad(VIEW[fam][1])


def proj(p):
    """Axonometric projection (x along span, y across, z up)."""
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    u = x * np.cos(AZ) - y * np.sin(AZ)
    w = x * np.sin(AZ) + y * np.cos(AZ)
    v = z * np.cos(EL) + w * np.sin(EL)
    return np.stack([u, v], -1)


def load(fam, idx):
    path = train_path(fam, idx)
    z = np.load(path)
    meta = json.loads(str(z["ds2_meta"]))
    rn = meta["role_names"]
    segs = []
    for key_i, key_r in (("beam_index", "ds2_beam_role"), ("member_index", "ds2_member_role")):
        ei, rr = z[key_i], z[key_r]
        for k in range(ei.shape[1]):
            role = rn[int(rr[k])]
            cls = ("main" if role in meta["main_roles"] else
                   "trans" if role in meta["transverse_roles"] else "other")
            segs.append((int(ei[0, k]), int(ei[1, k]), cls, role))
    return dict(path=path, pos=z["pos"].astype(float), bc=z["bc_mask"] > 0.5,
                bcdof=z["bc_mask_dof"], segs=segs, meta=meta)


def draw(ax, S, title, sweep=False, edit=False):
    pos = S["pos"]
    q = proj(pos)
    span = np.ptp(pos[:, 0])
    order = {"other": 0, "trans": 1, "main": 2}
    style = {"main": dict(color=C_MAIN, lw=1.5), "trans": dict(color=C_TRANS, lw=1.0),
             "other": dict(color=C_OTHER, lw=0.5, ls=(0, (3, 2)))}
    for a, b, cls, _ in sorted(S["segs"], key=lambda s: order[s[2]]):
        ax.plot(q[[a, b], 0], q[[a, b], 1], solid_capstyle="round", zorder=2 + order[cls], **style[cls])
    if edit:   # added 2026-12-02: one EXAMPLE of the edited main member (in the data the edited member is drawn at random)
        mains = [(a, b) for a, b, cls, _ in S["segs"] if cls == "main"]
        mid = lambda ab: 0.5 * (pos[ab[0]] + pos[ab[1]])  # noqa: E731
        x0, z0 = pos[:, 0].min() + 0.4 * span, pos[:, 2].min()
        a, b = min(mains, key=lambda ab: abs(mid(ab)[0] - x0) + 3 * abs(mid(ab)[2] - z0) + 3 * abs(pos[ab[0], 2] - pos[ab[1], 2]))
        ax.plot(q[[a, b], 0], q[[a, b], 1], color=C_EDIT, lw=3.2, solid_capstyle="round", zorder=9)
        m2 = 0.5 * (q[a] + q[b])
        ax.annotate("edited member\n(example)", xy=m2, xytext=(0.03, 0.06), textcoords="axes fraction",
                    fontsize=6.4, color=C_EDIT, fontweight="bold", ha="left", va="bottom", zorder=10, arrowprops=dict(arrowstyle="-", color=C_EDIT, lw=0.8))
    sup = np.flatnonzero(S["bc"])
    ax.scatter(q[sup, 0], q[sup, 1] - 0.012 * span, marker="^", s=26, facecolor="white",
               edgecolor="#1A1A1A", linewidth=0.7, zorder=6)
    if sweep:
        dk = Deck(pos, S["bcdof"])
        cases = dk.sweep_patch(1.0)
        ys = [pos[l[0], 1].mean() for l in dk.lines]
        y0, y1 = min(ys), max(ys)
        zd = pos[:, 2].min()
        cen = []
        for j, ls in zip(SWEEP_SHOW, ("-", "--")):
            _, m = cases[j]
            xa, l = m["xa"], m["l"]
            corners = np.array([[xa, y0, zd], [xa + l, y0, zd], [xa + l, y1, zd], [xa, y1, zd]])
            cq = proj(corners)
            ax.add_patch(Polygon(cq, closed=True, facecolor=C_LOAD, alpha=0.35 if ls == "-" else 0.15,
                                 edgecolor=C_LOAD, lw=1.0, ls=ls, zorder=7))
            h = 0.07 * span
            for xx in np.linspace(xa, xa + l, 4):
                for yy in (y0,):
                    t = proj(np.array([xx, yy, zd + h])); b = proj(np.array([xx, yy, zd]))
                    ax.annotate("", xy=b, xytext=t, zorder=8,
                                arrowprops=dict(arrowstyle="-|>", color=C_LOAD, lw=0.8,
                                                mutation_scale=6, ls=ls))
            cen.append(proj(np.array([xa + 0.5 * l, y0, zd])) - np.array([0.0, 0.07 * span]))
        ax.add_patch(FancyArrowPatch(cen[0], cen[1], arrowstyle="<|-|>", mutation_scale=8,
                                     color="#1A1A1A", lw=0.8, zorder=9))
        mid = 0.5 * (cen[0] + cen[1])
        ax.text(mid[0], mid[1] - 0.035 * span, "placement sweep", ha="center", va="top",
                fontsize=7.2, color="#3A3A3A", zorder=9,
                bbox=dict(facecolor="none", edgecolor="none", pad=0.6))
    ax.set_aspect("equal", adjustable="datalim")
    ax.axis("off")
    lo, hi = q.min(0), q.max(0)
    pad = 0.04 * span
    top = 0.12 * span   # room for the badge
    ax.set_xlim(lo[0] - pad, hi[0] + pad)
    ax.set_ylim(lo[1] - (0.17 if sweep else 0.05) * span, hi[1] + top)
    # square panel border and badge, same style as the other figures
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fc="none", ec="#BDBDBD", lw=0.9,
                           clip_on=False, zorder=0))
    ax.text(0.012, 0.985, title, transform=ax.transAxes, ha="left", va="top", fontsize=7.8,
            fontweight="bold", color="white", zorder=10,
            bbox=dict(boxstyle="square,pad=0.3", fc="#3A3A3A", ec="none"))
    n_mem = len(S["segs"])
    ty = 0.985 if S.get("tag_top") else 0.025
    ax.text(0.988, ty, f"{len(pos)} nodes  ·  {n_mem} members  ·  {len(sup)} supports",
            transform=ax.transAxes, ha="right", va="top" if S.get("tag_top") else "bottom", fontsize=6.4, color="#3A3A3A", zorder=10,
            bbox=dict(boxstyle="square,pad=0.3", fc="#F2F2F2", ec="none"))


def main():
    S = {fam: load(fam, idx) for fam, idx, _ in CHOICE}
    fig = plt.figure(figsize=(5.4, 3.1))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.62], hspace=0.05, wspace=0.03)
    S["girder"]["tag_top"] = True
    axes = {"arch": fig.add_subplot(gs[0, 0]), "vierendeel": fig.add_subplot(gs[0, 1]),
            "girder": fig.add_subplot(gs[1, :])}
    for fam, idx, title in CHOICE:
        set_view(fam)
        draw(axes[fam], S[fam], title, sweep=(fam == SWEEP_FAMILY), edit=(fam == "vierendeel"))
    handles = [Line2D([], [], color=C_MAIN, lw=1.5, label="main members (scored)"),
               Line2D([], [], color=C_TRANS, lw=1.0, label="transverse members"),
               Line2D([], [], color=C_OTHER, lw=0.6, ls=(0, (3, 2)), label="bracing"),
               Line2D([], [], marker="^", ls="", mfc="white", mec="#1A1A1A", ms=5, label="support"),
               Polygon([[0, 0]], facecolor=C_LOAD, alpha=0.35, edgecolor=C_LOAD, label="patch load"),
               Line2D([], [], color=C_EDIT, lw=3.0, label="edited member")]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=6.8,
               bbox_to_anchor=(0.5, -0.01), handlelength=1.8, columnspacing=1.1, handletextpad=0.5)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.96, bottom=0.08)
    fig.savefig(os.path.join(OUT, "families.pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(OUT, "families.png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    for fam, idx, _ in CHOICE:
        roles = sorted({(c, r) for *_x, c, r in S[fam]["segs"]})
        print(fam, idx, S[fam]["path"], S[fam]["meta"]["variant"], roles)


if __name__ == "__main__":
    main()
