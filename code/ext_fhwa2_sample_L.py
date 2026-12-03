"""External check, step 3: FHWA-HIF-18-046 Example 2 written in the ds2 dataset format and its case set. New file.

POST HOC (after the v2 freeze). No frozen file is edited; generator / builder functions are imported and called unchanged.
Structure = model G of ext_fhwa2_grid_L (27 stations x 4 girders, majority section per panel), in the generator's conventions:
  - girders: the source's plate sections (unsymmetric I; Wy = the smaller of the top / bottom elastic moduli);
  - cross-frames: one solid-web I per bay in the generator's cross_sec proportions (ds2: "light solid-web equivalent of a
    cross-frame"), its depth solved so that E_s * Iy equals the Euler-equivalent stiffness of the source's shear-flexible
    equivalent beam (Tables 38 / 39, 65 % modulus): E_xf * I / (1 + Phi);
  - no lateral bracing (none in the source); bearings by the generator's rule (vertical at every bearing, in-plane restraints on
    the reference line only; for vertical loads on a planar grillage the in-plane restraints do not affect the response);
  - dead load = the source's own DC1 + barrier (DC) and future wearing surface (DW), Table 35, lumped at the stations;
  - live load = the generator's HL-93 builder (gv20_common_L.build_live) on the source's 37.5 ft roadway;
  - stored pattern magnitude: P = P_des (P_frac = 1), no gradient, no asymmetry.
Case set: eaai2_build_dev_L.job with the sealed-test options of eaai2_build_final_L (groups main, dead, dlsw, d13, challenge,
unseen, hl93; design-tied magnitudes; edit of one main beam drawn with the test edit seed 3; case salt 100; index 0).
Outputs: eaai_v2/external/fhwa_ex2/data/{truss_00000.npz, ext_homog_girder.pkl, ext_manifest.json}.
"""
from __future__ import annotations
import hashlib, json, os, pickle, sys, types
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ext_fhwa2_common_L as C                                              # noqa: E402
import ext_fhwa2_grid_L as GR                                               # noqa: E402
import gv20_common_L as G                                                   # noqa: E402
import ds2_girder_L as M                                                    # noqa: E402

OUT = os.path.join(os.path.dirname(HERE), "eaai_v2", "external", "fhwa_ex2", "data")
SEED = 20261124


def params():
    L = C.L_FT * C.FT
    return dict(span=L, n_spans=3, span_i=L / 3, spans=[s * C.FT for s in C.SPANS_FT], lam_t=20.0 * C.FT, n_per=None, n_x=26, n_g=C.N_G,
                spacing=C.SPACING_FT * C.FT, overhang=C.OVERHANG_FT * C.FT, width=C.WIDTH_FT * C.FT, kind="I", t_slab=9.5 * C.IN, E=C.E_S,
                P_frac=1.0, asym=1.0, grad=0.0, zoned=True, external="FHWA-HIF-18-046 Example 2")


def topology(p):
    xs = C.XS_FT * C.FT; ys = C.YS_FT * C.FT; n_x, n_g = len(xs) - 1, C.N_G
    nodes, nid = [], {}
    for i in range(n_x + 1):
        for j in range(n_g): nid[(i, j)] = len(nodes); nodes.append((float(xs[i]), float(ys[j]), 0.0))
    piers = [int(np.argmin(abs(C.XS_FT - q))) for q in C.PIERS_FT]; pset = set(piers); xp = [xs[k] for k in piers]; ns = 3
    beams, broles, zone, names = [], [], [], []
    for j in range(n_g):
        for i in range(n_x):
            beams.append((nid[(i, j)], nid[(i + 1, j)])); broles.append("girder"); names.append(GR.panel_section(C.XS_FT[i], C.XS_FT[i + 1]))
            xm = 0.5 * (xs[i] + xs[i + 1]); k = min(int(np.searchsorted(xp, xm) - 1), ns - 1); Li = xp[k + 1] - xp[k]; dl, dr = xm - xp[k], xp[k + 1] - xm
            zl = (3 if dl <= 0.20 * Li else 2) if k > 0 else (1 if dl <= 0.15 * Li else 2)
            zr = (3 if dr <= 0.20 * Li else 2) if k < ns - 1 else (1 if dr <= 0.15 * Li else 2)
            z = 3 if 3 in (zl, zr) else (1 if 1 in (zl, zr) else 2); zone.append(z + (10 if 0 < j < n_g - 1 else 0))
    for i in range(n_x + 1):
        for j in range(n_g - 1): beams.append((nid[(i, j)], nid[(i, j + 1)])); broles.append("sup_cross" if i in pset else "cross"); zone.append(0); names.append(None)
    j0 = (n_g - 1) // 2; ifix = piers[1]; supports = {}
    for ip in piers:
        for j in range(n_g):
            if ip == ifix: supports[nid[(ip, j)]] = (1, 1, 1, 0, 0, 0) if j == j0 else (1, 0, 1, 0, 0, 0)
            else: supports[nid[(ip, j)]] = (0, 1, 1, 0, 0, 0) if j == j0 else (0, 0, 1, 0, 0, 0)
    ids = np.array([[nid[(i, j)] for j in range(n_g)] for i in range(n_x + 1)])
    return dict(P=np.array(nodes), beams=beams, broles=broles, trusses=[], troles=[], supports=supports, xs=xs, ys=ys, nid=nid, ids=ids,
                piers=piers, ifix=ifix, j0=j0, zone=zone, sec_names=names)


def cross_equiv(pier):
    """Depth of the generator-style solid-web I whose E_s * Iy equals the Euler-equivalent stiffness of the source cross-frame."""
    q = GR.xf_props(pier, euler=True); target = q["I"] * C.E_XF / C.E_S
    lo, hi = 0.2, 3.0
    for _ in range(80):
        h = 0.5 * (lo + hi)
        if M.cross_sec(h, 0.0)["Iy"] < target: lo = h
        else: hi = h
    s = M.cross_sec(0.5 * (lo + hi), 0.0); assert abs(s["Iy"] / target - 1) < 1e-9
    return s, target


def sections(top):
    nb = len(top["beams"]); S = {k: np.zeros(nb) for k in M.KEYS}; info = {}
    xi, _ = cross_equiv(False); xp_, _ = cross_equiv(True)
    for e, r in enumerate(top["broles"]):
        if r == "girder":
            s = C.isec(top["sec_names"][e])
            d = dict(A=s["A"], Iy=s["Iy"], Iz=s["Iz"], J=s["J"], Wy=min(s["Wy_top"], s["Wy_bot"]), Wz=s["Wz"], h=s["h"], b=s["b"], tf=s["tf"], tw=s["tw"], kind=2)
        else: d = xp_ if r == "sup_cross" else xi
        for k in M.KEYS: S[k][e] = d[k]
    info["cross"] = {k: float(xi[k]) for k in ("h", "b", "tf", "tw", "A", "Iy", "Iz", "J")}
    info["sup_cross"] = {k: float(xp_[k]) for k in ("h", "b", "tf", "tw", "A", "Iy", "Iz", "J")}
    return S, np.zeros(0), info


def source_dead(top):
    """(DC, DW) vertical nodal loads (N), the source's Table 35 per-girder values lumped at the stations."""
    xs_ft = C.XS_FT; ids = top["ids"]; dc = np.zeros(len(top["P"])); dw = np.zeros(len(top["P"]))
    for j in range(C.N_G):
        ext = j in (0, C.N_G - 1)
        for i in range(len(xs_ft) - 1):
            s = GR.panel_section(xs_ft[i], xs_ft[i + 1]); Lp = (xs_ft[i + 1] - xs_ft[i])
            w = C.DEAD["sw"][s] + C.DEAD["sip"][ext] + C.DEAD["deck"][ext] + (C.DEAD["haunch_ext"] if ext else C.DEAD["haunch_int"])[s] + C.DEAD["barrier"]
            for n in (ids[i, j], ids[i + 1, j]): dc[n] -= 0.5 * w * Lp * C.KIP; dw[n] -= 0.5 * C.DEAD["fws"][ext] * Lp * C.KIP
        for i, xst in enumerate(xs_ft):
            if i not in top["piers"]: dc[ids[i, j]] -= C.DEAD["xf"][ext] * C.KIP
    return dc, dw


def design_loads(p, top, S):
    """As ds2_girder_L.design_loads, with the source's roadway and dead loads (steel part of DC = generator's lumped rule is
    replaced: DC_deck is set so that G_sw + DC_deck = the source's DC)."""
    N = len(top["P"]); g = G.Grid(top["xs"], top["ys"], top["ids"], N); L = p["span"]
    y0, y1 = -0.5 * C.ROADWAY_FT * C.FT, 0.5 * C.ROADWAY_FT * C.FT
    dc, dw = source_dead(top); sw = G.self_weight(top["P"], top["beams"], top["trusses"], S["A"], np.zeros(0))
    xp = [top["xs"][k] for k in top["piers"]]; ns = 3
    pats = [("full", [(0.0, L)])] + [(f"span{k}", [(xp[k], xp[k + 1])]) for k in range(ns)]
    pats += [(f"pair{k}", [(xp[k], xp[k + 2])]) for k in range(ns - 1)] + [("alt", [(xp[0], xp[1]), (xp[2], xp[3])])]
    two = []
    for k in range(1, ns):
        a = max(0.45 * min(xp[k] - xp[k - 1], xp[k + 1] - xp[k]), 11.8); two.append(([(xp[k - 1], xp[k + 1])], xp[k] - a, xp[k] + a))
    xs = top["xs"]; xpos = np.unique(np.r_[xs, 0.5 * (xs[1:] + xs[:-1])])
    live = G.build_live(g, y0, y1, [], pats, xpos, two)
    sup = set(top["supports"]); loadable = np.array([n for n in range(N) if n not in sup])
    call = [i for i, c in enumerate(live["configs"]) if c["side"] == "L" and c["k"] == live["n_dl"]][0]
    full = live["LANE"][call, 0] + live["VEH"][call, 0, len(xpos) // 2]
    P_des = float(-full.sum() / len(loadable))
    return dict(DC_deck=dc - sw, DW=dw, live=live, grid=g, P_des=P_des, call=call, loadable=loadable, roadway=(y0, y1), dc_source=dc)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def main():
    os.makedirs(OUT, exist_ok=True)
    p = params(); top = topology(p); S, At, xinfo = sections(top); ld = design_loads(p, top, S); p["P"] = p["P_frac"] * ld["P_des"]
    ev = M.evaluate(p, top, S, At, ld)
    assert np.allclose(ev["G_sw"] + ld["DC_deck"], ld["dc_source"])
    info = dict(iterations=0)
    extra = dict(external=True, source="FHWA-HIF-18-046 Example 2", cross_equivalent=xinfo, note="sections as specified by the source, not sized by the generator")
    out = M.build(SEED, (p, top, ld, None, S, At, ev, info), "homog", extra)
    assert out is not None, "make_sample failed"
    sample, meta = out
    f = os.path.join(OUT, "truss_00000.npz"); np.savez_compressed(f, **sample)
    # cross-check of the stored structure against the independent grillage model G of ext_fhwa2_grid_L (DC1 load)
    import build_multiload_L as BM
    b = BM.load(f); mg = GR.build("G"); fg = GR.dc1(mg)
    tN, qb = BM.fe_multi(b, fg[None])
    feG = mg["fe"]; Fx = np.zeros((1, feG.nd)); Fx[0, 2::6] = fg; UG = feG.solve(Fx); MG, _ = GR.girder_curves(mg, UG)
    nx = len(C.XS_FT); Mds = np.zeros((C.N_G, nx))
    for j in range(C.N_G):
        for i in range(nx - 1): Mds[j, i] = qb[0, j * (nx - 1) + i, 2]
        Mds[j, nx - 1] = qb[0, j * (nx - 1) + nx - 2, 3]
    Mds = Mds / (C.KIP * C.FT)
    sgn = np.sign((Mds * MG).sum()); dev = float(np.abs(sgn * Mds - MG).max() / np.abs(MG).max())
    print("dataset-format FE vs grillage model G, DC1 girder moments: max rel dev", f"{dev:.3e}", "sign", sgn)
    # case set with the sealed-test options (eaai2_build_final_L), HL-93 live vectors of THIS structure
    import eaai2_build_dev_L as BD, eaai2_loads_L as V2, ds2_hl93eval_L as HE
    HE.live_of = lambda z: ("girder", p, top, ld["live"])
    opts = types.SimpleNamespace(mag="design", dead="real", dead_supports="zero", groups="main,dead,dlsw,d13,challenge,unseen,hl93", hl93_K=12,
                                 edit_pool="main", edit_w="sqrt2", main_rule="salted", case_salt=100, n_check=3)
    z = np.load(f); rng = np.random.default_rng(3)
    e = V2.edit_draw(rng, types.SimpleNamespace(beam_index=z["beam_index"]), opts, z["ds2_main_beam"])
    Gr = BD.job((f, 0, "girder", 0, e, opts)); Gr["set"], Gr["fam"] = "homog", "girder"
    name = os.path.join(OUT, "ext_homog_girder.pkl")
    pickle.dump(dict(meta=dict(doc=__doc__, set="ext", family="girder", variant="homog", source=f, edit_seed=3, case_salt=100, groups=opts.groups,
                               mag="design", dead="real"), graphs=[Gr]), open(name, "wb"))
    kinds = {}
    for k in Gr["kinds"]: kinds[k] = kinds.get(k, 0) + 1
    man = dict(source="FHWA-HIF-18-046 Example 2", npz=sha(f), pkl=sha(name), n_nodes=int(sample["pos"].shape[0]), n_beams=int(sample["beam_index"].shape[1]),
               n_truss=int(sample["member_index"].shape[1]), edit_beam=int(e), P_des=float(ld["P_des"]), n_dl=int(ld["live"]["n_dl"]),
               u_main_max_strength_I=float(meta.get("u_main_max", np.nan)), role_u=meta.get("role_u"), defl_ratio=meta.get("defl_ratio"),
               cases_per_state=len(Gr["kinds"]), kinds=kinds, n_hl93=Gr["n_hl93"], fe_check_max_rel=Gr.get("fe_check_max_rel"),
               base_geom=Gr["base_geom"], case_hash=Gr["case_hash"], dataset_vs_modelG_dc1=dev, cross_equivalent=xinfo,
               code_sha256={n: sha(os.path.join(HERE, n)) for n in ("ext_fhwa2_common_L.py", "ext_fhwa2_grid_L.py", "ext_fhwa2_sample_L.py")})
    json.dump(man, open(os.path.join(OUT, "ext_manifest.json"), "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in man.items() if k not in ("code_sha256", "cross_equivalent")}, indent=1, default=float))


if __name__ == "__main__":
    main()
