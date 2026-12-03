"""Training-loss curves of the 300-epoch runs of L and N (2026-11-30). Reads the epoch logs of finished runs only.

Question answered by the figure: has the training loss levelled off by the end of the 300-epoch runs?
Left: the whole run on a logarithmic loss axis. Right: the last 100 epochs on a linear axis that starts at zero.
Faint lines = single seeds, bold line = mean over the seeds that have finished. The learning rate follows a cosine
schedule that ends at zero, shown as a grey line on the right-hand axis of the left panel.

  python paper/figures/make_fig_loss_e300.py      (run from the project root)
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); OUT = os.path.join(ROOT, "paper", "figures")
BLUE, BLUE2, RED, RED2, GREY, DGREY = "#004488", "#6699CC", "#BB5566", "#E3A9B2", "#8C8C8C", "#3A3A3A"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8.5,
                     "axes.linewidth": 1.0, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "pdf.fonttype": 42, "axes.titlesize": 9, "axes.titleweight": "bold", "axes.labelsize": 8.5,
                     "legend.fontsize": 7.5, "axes.edgecolor": DGREY, "xtick.color": DGREY, "ytick.color": DGREY})
NE = 300


def runs(m):
    out = []
    for s in (0, 1, 2):
        p = os.path.join(ROOT, "eaai_v2", "checkpoints_x", f"{m}_R2_e300_lr0.0003_s{s}", "epochs.jsonl")
        if os.path.exists(p):
            r = [json.loads(x) for x in open(p)]
            if len(r) == NE:
                out.append(r)
    return out


R = {m: runs(m) for m in "LN"}
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.62})
ep = np.arange(1, NE + 1)
for m, c, c2, name in (("N", RED, RED2, "Nonlinear twin N"), ("L", BLUE, BLUE2, "Proposed model L")):
    L = np.array([[e["loss_mean"] for e in r] for r in R[m]])
    for row in L:
        a.plot(ep, row, color=c2, lw=0.7, zorder=1); b.plot(ep[200:], row[200:] * 1e3, color=c2, lw=0.7, zorder=1)
    a.plot(ep, L.mean(0), color=c, lw=1.8, zorder=3, label=f"{name} ({len(L)} seed{'s' if len(L) > 1 else ''})")
    b.plot(ep[200:], L.mean(0)[200:] * 1e3, color=c, lw=1.8, zorder=3)
    b.annotate(f"{L.mean(0)[-1] * 1e3:.2f}", (NE, L.mean(0)[-1] * 1e3), xytext=(4, 0), textcoords="offset points", va="center", color=c, fontsize=8)
    print(m, "seeds", len(L), "loss at 250 / 270 / 300:", [round(float(L.mean(0)[i - 1]), 5) for i in (250, 270, 300)])
a.set_yscale("log"); a.set_xlabel("Epoch"); a.set_ylabel("Training loss"); a.set_xlim(0, NE); a.set_title("a  Whole run", loc="left")
a.legend(loc="upper right")
lr = np.array([R["L"][0][0]["lr_next"]] + [e["lr_next"] for e in R["L"][0][:-1]])
a2 = a.twinx(); a2.plot(ep, lr * 1e4, color=GREY, lw=1.0, ls=(0, (4, 2)), zorder=0); a2.set_ylim(0, 3.15)
a2.set_ylabel(r"Learning rate ($\times 10^{-4}$)", color=GREY); a2.spines["right"].set_visible(True); a2.spines["right"].set_color(GREY); a2.tick_params(colors=GREY)
b.set_xlim(200, NE + 14); b.set_ylim(0, None); b.set_xticks([200, 225, 250, 275, 300]); b.set_xlabel("Epoch")
b.set_ylabel(r"Training loss ($\times 10^{-3}$)"); b.set_title("b  Last 100 epochs", loc="left")
for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
    fig.savefig(os.path.join(OUT, "v8_loss_e300." + ext), bbox_inches="tight", pad_inches=0.03, **kw)
print("written v8_loss_e300")
