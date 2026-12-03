"""stab18: first buckling modes (pattern a, M1, n_sub = 4) of two development arches -> fig/modes.png (plan view + elevation)."""
import os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stab18_common_L as S
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(2, 2, figsize=(11, 6))
for c, (ts, gi) in enumerate((("homog_arch", 0), ("het_arch", 6))):
    r = pickle.load(open(f"{S.OUT}/raw/{ts}_{gi}_n4.pkl", "rb")); G = S.dev_structs(ts)[gi]; b, be, ld = S.struct_of(G)
    m = S.Mesh(S.lateral_fix(be), 4); phi = r["pat"]["a"]["mode1_M1"].reshape(-1, 6)[:, :3]
    sc = 0.08 * np.ptp(m.P[:, 0]) / np.abs(phi).max(); Q = m.P + sc * phi
    for i, j, *_ in m.beams:
        for a_, (u, v) in ((ax[0, c], (0, 1)), (ax[1, c], (0, 2))):
            a_.plot(m.P[[i, j], u], m.P[[i, j], v], color="#bbbbbb", lw=0.8); a_.plot(Q[[i, j], u], Q[[i, j], v], color="#2a6fdb", lw=1.2)
    for i, j, *_ in m.trusses:
        for a_, (u, v) in ((ax[0, c], (0, 1)), (ax[1, c], (0, 2))):
            a_.plot(Q[[i, j], u], Q[[i, j], v], color="#d1495b", lw=0.6)
    t = r["pat"]["a"]["M1_B_types"][0]
    ax[0, c].set_title(f"{ts}_{gi}: mode 1 {t['type']}, u_cr = {r['pat']['a']['M1_B'][0] * r['pat']['a']['u_lin']:.2f} (plan, x-y)")
    ax[1, c].set_title("elevation (x-z); grey undeformed, red trusses", fontsize=9)
    for a_ in ax[:, c]: a_.set_aspect("auto"); a_.grid(alpha=.3)
fig.tight_layout(); fig.savefig(f"{S.FIG}/modes.png", dpi=130)
