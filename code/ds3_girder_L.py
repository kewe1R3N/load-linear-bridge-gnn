"""ds3 girder generator: ds2full_girder_L (zoned, rho_flb fix) EXTENDED by the two structural variations whose absence in ds2
was shown to limit the frozen models (2026-11-25; COMPARE_RESULTS_20261124.md, SPANRATIO_RESULTS_20261125.md). New file; no
ds2 file is edited: ds2_girder_L is imported and three of its functions are re-pointed in this process only.

Additions (everything else, including sizing, zoning rule, HL-93 design loads, het scheme, gates, is ds2):
  1. Unequal spans. For continuous bridges (2 or 3 spans) with probability 0.75 a span ratio rho ~ U(1.05, 1.5) is drawn;
     spans = (a, rho a) or (rho a, a) for 2 spans (equal odds); (a, rho a, a) with probability 0.75, else (rho a, a, rho a) for
     3 spans; total length as drawn by ds2. If a span leaves the ds2 range 25-80 m, rho - 1 is halved (up to 6 times, then 1).
  2. Panel length varying between spans: the number of panels of every span is round(L_k / lam_t) (>= 3; total <= 30, the
     largest reduced first), so that panels are about lam_t long in every span. For continuous bridges, with probability 0.3
     every span gets the SAME number of panels instead (panel-length ratio = span ratio), and with probability 0.2 one span
     gets one panel more or fewer. Stations are uniform within a span.
  3. Deck-plane lateral bracing present with probability 0.5 (ds2: always). It carries no force under vertical load.
Consequences handled here: zones use the length of the span the element is in; the two-truck pier configuration uses the
shorter adjacent span; p['span_i'] = the longest span (girder depth, depth bounds); p['n_per'] = None.
Random stream: ds2's sample_params is called first and unchanged, then exactly 7 further uniforms are drawn (6 for the spans and panels, 1 for the bracing).
"""
from __future__ import annotations
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds2full_girder_L as F2                                               # noqa: E402  (applies the rho_flb fix to ds2_girder_L)
import gv20_common_L as G                                                   # noqa: E402

M = F2.M
_sample_params_ds2 = M.sample_params
P_UNEQ, RHO, P_CENTRE, P_SAME, P_JIT, P_BRACE = 0.75, (1.05, 1.5), 0.75, 0.3, 0.2, 0.5


def sample_params(rng):
    p = _sample_params_ds2(rng); u = rng.random(6); ns = p["n_spans"]; L = p["span"]
    rho = RHO[0] + (RHO[1] - RHO[0]) * u[1] if (ns > 1 and u[0] < P_UNEQ) else 1.0
    for _ in range(8):
        if ns == 1: w = np.ones(1)
        elif ns == 2: w = np.array([1.0, rho] if u[2] < 0.5 else [rho, 1.0])
        else: w = np.array([1.0, rho, 1.0] if u[2] < P_CENTRE else [rho, 1.0, rho])
        spans = L * w / w.sum()
        if spans.min() >= M.SPAN_I[0] and spans.max() <= M.SPAN_I[1]: break
        rho = 1.0 + 0.5 * (rho - 1.0) if _ < 6 else 1.0
    n = [max(3, int(round(s / p["lam_t"]))) for s in spans]
    if ns > 1 and u[3] < P_SAME: n = [max(3, int(round(L / ns / p["lam_t"])))] * ns          # same panel count in every span
    elif ns > 1 and u[3] < P_SAME + P_JIT:
        k = int(u[4] * ns) % ns; n[k] = max(3, n[k] + (1 if u[5] < 0.5 else -1))
    while sum(n) > M.NX_MAX: n[int(np.argmax(n))] -= 1
    p.update(spans=[float(s) for s in spans], n_pers=[int(k) for k in n], n_x=int(sum(n)), n_per=None, span_i=float(spans.max()),
             rho=float(spans.max() / spans.min()), panel_ratio=float(max(s / k for s, k in zip(spans, n)) / min(s / k for s, k in zip(spans, n))),
             brace=bool(rng.random() < P_BRACE), generator="ds3")
    return p


def topology(p):
    n_g = p["n_g"]; s = p["spacing"]; ns = p["n_spans"]; xb = np.r_[0.0, np.cumsum(p["spans"])]
    xs = np.concatenate([np.linspace(xb[k], xb[k + 1], p["n_pers"][k] + 1)[(0 if k == 0 else 1):] for k in range(ns)]); n_x = len(xs) - 1
    assert n_x == p["n_x"]; ys = (np.arange(n_g) - (n_g - 1) / 2) * s
    nodes, nid = [], {}
    for i in range(n_x + 1):
        for j in range(n_g): nid[(i, j)] = len(nodes); nodes.append((float(xs[i]), float(ys[j]), 0.0))
    piers = [int(k) for k in np.r_[0, np.cumsum(p["n_pers"])]]; pset = set(piers); xp = [xs[k] for k in piers]
    beams, broles, trusses, troles, zone = [], [], [], [], []
    for j in range(n_g):
        for i in range(n_x):
            beams.append((nid[(i, j)], nid[(i + 1, j)])); broles.append("girder")
            if not p.get("zoned"): zone.append(0); continue
            xm = 0.5 * (xs[i] + xs[i + 1]); k = min(int(np.searchsorted(xp, xm) - 1), ns - 1); Li = xp[k + 1] - xp[k]; dl, dr = xm - xp[k], xp[k + 1] - xm
            zl = (3 if dl <= 0.20 * Li else 2) if k > 0 else (1 if dl <= 0.15 * Li else 2)
            zr = (3 if dr <= 0.20 * Li else 2) if k < ns - 1 else (1 if dr <= 0.15 * Li else 2)
            z = 3 if 3 in (zl, zr) else (1 if 1 in (zl, zr) else 2)
            zone.append(z + (10 if (n_g >= 3 and 0 < j < n_g - 1) else 0))
    for i in range(n_x + 1):
        for j in range(n_g - 1): beams.append((nid[(i, j)], nid[(i, j + 1)])); broles.append("sup_cross" if i in pset else "cross"); zone.append(0)
    if p["brace"]:
        for i in range(n_x):
            trusses.append((nid[(i, 0)], nid[(i + 1, n_g - 1)]) if i % 2 == 0 else (nid[(i, n_g - 1)], nid[(i + 1, 0)])); troles.append("lat_brace")
    j0 = (n_g - 1) // 2; ifix = piers[0] if ns == 1 else piers[1]; supports = {}
    for ip in piers:
        for j in range(n_g):
            if ip == ifix: supports[nid[(ip, j)]] = (1, 1, 1, 0, 0, 0) if j == j0 else (1, 0, 1, 0, 0, 0)
            else: supports[nid[(ip, j)]] = (0, 1, 1, 0, 0, 0) if j == j0 else (0, 0, 1, 0, 0, 0)
    ids = np.array([[nid[(i, j)] for j in range(n_g)] for i in range(n_x + 1)])
    return dict(P=np.array(nodes), beams=beams, broles=broles, trusses=trusses, troles=troles, supports=supports, xs=xs, ys=ys,
                nid=nid, ids=ids, piers=piers, ifix=ifix, j0=j0, zone=zone)


def design_loads(p, top):
    """ds2_girder_L.design_loads with the pier two-truck window from the SHORTER adjacent span (ds2: the common span)."""
    N = len(top["P"]); g = G.Grid(top["xs"], top["ys"], top["ids"], N); W = p["width"]; L = p["span"]
    y0, y1 = -W / 2 + G.BARRIER_W, W / 2 - G.BARRIER_W
    dc = g.area([(-W / 2, W / 2, p["t_slab"] * G.RHO_C)], 0.0, L) + g.line(-W / 2 + G.BARRIER_W / 2, G.BARRIER) + g.line(W / 2 - G.BARRIER_W / 2, G.BARRIER)
    dw = g.area([(y0, y1, G.DW_KPA)], 0.0, L)
    xp = [top["xs"][k] for k in top["piers"]]; ns = p["n_spans"]
    pats = [("full", [(0.0, L)])] + [(f"span{k}", [(xp[k], xp[k + 1])]) for k in range(ns)] if ns > 1 else [("full", [(0.0, L)])]
    if ns >= 2: pats += [(f"pair{k}", [(xp[k], xp[k + 2])]) for k in range(ns - 1)]
    if ns == 3: pats += [("alt", [(xp[0], xp[1]), (xp[2], xp[3])])]
    two = []
    for k in range(1, ns):
        a = max(0.45 * min(xp[k] - xp[k - 1], xp[k + 1] - xp[k]), 11.8); two.append(([(xp[k - 1], xp[k + 1])], xp[k] - a, xp[k] + a))
    xpos = np.linspace(0.0, L, 2 * p["n_x"] + 1)
    live = G.build_live(g, y0, y1, [], pats, xpos, two)
    sup = set(top["supports"]); loadable = np.array([n for n in range(N) if n not in sup])
    call = [i for i, c in enumerate(live["configs"]) if c["side"] == "L" and c["k"] == live["n_dl"]][0]
    full = live["LANE"][call, 0] + live["VEH"][call, 0, len(xpos) // 2]
    P_des = float(-full.sum() / len(loadable))
    return dict(DC_deck=dc, DW=dw, live=live, grid=g, P_des=P_des, call=call, loadable=loadable, roadway=(y0, y1))


M.sample_params, M.topology, M.design_loads = sample_params, topology, design_loads


def design(seed):
    return M._design(seed, zoned=True)


build = M.build
het = M.het

if __name__ == "__main__":
    import time
    for s in range(int(sys.argv[1]) if len(sys.argv) > 1 else 8):
        t = time.time(); seed = 9_790_000_000 + s; base, why = design(seed)
        if base is None: print(s, "REJ", why, flush=True); continue
        r = build(seed, base, "homog"); rh, att = het(seed, base); pp = base[0]
        print(s, f"L {pp['span']:.0f} spans {np.round(pp['spans'], 1)} n {pp['n_pers']} rho {pp['rho']:.2f} panel {pp['panel_ratio']:.2f} brace {pp['brace']} ng {pp['n_g']} {pp['kind']} "
              f"homog {'ok' if r else 'FAIL'} u {(r[1]['role_u'] if r else None)} het {'ok' if rh else 'FAIL'} nt {len(base[1]['trusses'])} {time.time() - t:.1f}s", flush=True)
