"""External check, POST HOC DIAGNOSIS (after the step-4 results were seen): which departure from the generator makes the
frozen models fail on FHWA-HIF-18-046 Example 2? New file. The step-4 result (RESULTS_20261124.md) is NOT replaced by anything here.

Each variant is a MODIFIED structure with its own exact FE reference (same pipeline as ext_fhwa2_sample_L):
  base      the step-3 structure (rebuilt here; must reproduce the step-3 hash-independent numbers)
  brace     + deck-plane lateral bracing by the generator's rule (alternating full-width diagonals, gv20 brace_area). For vertical
            loads on a planar grillage these members carry no force: the FE reference is unchanged, only the graph changes.
  cross     cross-frame equivalents replaced by generator-typical diaphragms: cross_sec(0.6 h_girder), supports cross_sec(0.85 h_girder)
  both      brace + cross
  crossK    cross-frame equivalents scaled so that Iy(cross) / Iy(girder, median) = K x the step-3 value (K from --scale), no bracing
Models: frozen L_e150 and N_e150, seeds 0, 1, 2 (default). Output: eaai_v2/external/fhwa_ex2/diag/<variant>/ and diag/summary.json.
usage: ext_fhwa2_diag_L.py --variants base,brace,cross,both [--labels L_e150,N_e150]
"""
import argparse, json, os, pickle, sys, time, types
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ext_fhwa2_common_L as C                                              # noqa: E402
import ext_fhwa2_sample_L as S3                                             # noqa: E402
import gv20_common_L as G                                                   # noqa: E402
import ds2_girder_L as M                                                    # noqa: E402
import eaai2_common_L as EC                                                 # noqa: E402
import eaai2_freeze_L as FR                                                 # noqa: E402
import eaai2_final_L as FN                                                  # noqa: E402

DIAG = os.path.join(EC.EAAI2, "external", "fhwa_ex2", "diag")


def make(variant, scale=1.0):
    eq = variant.endswith("_eq"); variant_full = variant; variant = variant[:-3] if eq else variant
    p = S3.params(); top = S3.topology(p)
    if eq:                                                                 # equal-span twin: piecewise-linear x map, piers at L/3, 2L/3
        xp_old = np.array([top["xs"][k] for k in top["piers"]]); xp_new = np.linspace(0.0, p["span"], 4)
        top["xs"] = np.interp(top["xs"], xp_old, xp_new); top["P"][:, 0] = np.interp(top["P"][:, 0], xp_old, xp_new)
    S, At, xinfo = S3.sections(top); br = np.array(top["broles"]); g = br == "girder"
    hg = float(np.median(S["h"][g]))
    if variant in ("cross", "both"):
        for role, ratio in (("cross", 0.6), ("sup_cross", 0.85)):
            s = M.cross_sec(ratio * hg, 0.0)
            for e in np.flatnonzero(br == role):
                for k in M.KEYS: S[k][e] = s[k]
    if variant.startswith("crossK"):
        for role in ("cross", "sup_cross"):
            e0 = int(np.flatnonzero(br == role)[0]); target = S["Iy"][e0] * scale; lo, hi = 0.2, 6.0
            for _ in range(80):
                h = 0.5 * (lo + hi)
                if M.cross_sec(h, 0.0)["Iy"] < target: lo = h
                else: hi = h
            s = M.cross_sec(0.5 * (lo + hi), 0.0)
            for e in np.flatnonzero(br == role):
                for k in M.KEYS: S[k][e] = s[k]
    ld = S3.design_loads(p, top, S)                                        # before the bracing is added (truss-free self-weight call)
    if variant in ("brace", "both"):
        nid = top["nid"]; n_x = len(top["xs"]) - 1; n_g = C.N_G; tr = []
        for i in range(n_x):
            tr.append((nid[(i, 0)], nid[(i + 1, n_g - 1)]) if i % 2 == 0 else (nid[(i, n_g - 1)], nid[(i + 1, 0)]))
        top["trusses"] = tr; top["troles"] = ["lat_brace"] * len(tr); P = top["P"]
        At = np.array([G.brace_area(np.linalg.norm(P[j] - P[i]), 1.0) for i, j in tr])
    if len(At):                                                            # keep the source's DC: bracing weight is not added
        ld["DC_deck"] = ld["dc_source"] - G.self_weight(top["P"], top["beams"], top["trusses"], S["A"], At)
    p["P"] = p["P_frac"] * ld["P_des"]; ev = M.evaluate(p, top, S, At, ld)
    out = M.build(S3.SEED, (p, top, ld, None, S, At, ev, dict(iterations=0)), "homog", dict(external=True, diag_variant=variant_full, scale=scale))
    assert out is not None; sample, meta = out
    d = os.path.join(DIAG, variant_full); os.makedirs(d, exist_ok=True); f = os.path.join(d, "truss_00000.npz"); np.savez_compressed(f, **sample)
    import eaai2_build_dev_L as BD, eaai2_loads_L as V2, ds2_hl93eval_L as HE
    HE.live_of = lambda z: ("girder", p, top, ld["live"])
    opts = types.SimpleNamespace(mag="design", dead="real", dead_supports="zero", groups="main,dead,dlsw,hl93", hl93_K=12, edit_pool="main", edit_w="sqrt2",
                                 main_rule="salted", case_salt=100, n_check=2)
    z = np.load(f); e = V2.edit_draw(np.random.default_rng(3), types.SimpleNamespace(beam_index=z["beam_index"]), opts, z["ds2_main_beam"])
    Gr = BD.job((f, 0, "girder", 0, e, opts)); Gr["set"], Gr["fam"] = "homog", "girder"
    pk = os.path.join(d, "ext_homog_girder.pkl"); pickle.dump(dict(meta=dict(set="extdiag", variant=variant), graphs=[Gr]), open(pk, "wb"))
    info = dict(variant=variant_full, n_truss=len(At), cross_Iy=float(S["Iy"][br == "cross"][0]), sup_Iy=float(S["Iy"][br == "sup_cross"][0]),
                cross_over_girder=float(S["Iy"][br == "cross"][0] / np.median(S["Iy"][g])), u_girder=float(meta["role_u"]["girder"]), case_hash=Gr["case_hash"])
    return pk, info


def predict(pk, d, labels):
    import eaai2_predict_L as PR, eaai2_evalcore_L as CC
    c = FN.Ctx(); c.F = json.load(open(FR.FREEZE_PATH)); assert c.F.get("approved"); c.sealed = False; c.rehearsal = True
    sel, PT = FN.selection(c); rows = FN.pick(sel, labels); res = {}
    for r in rows:
        key = f"{r['label']}_s{r['seed']}"; p = os.path.join(d, key + "__ext.npz"); t = os.path.join(d, key + ".pkl")
        if not os.path.exists(t):
            a = types.SimpleNamespace(kind=r["model"], ckpt=r["selected"]["ckpt"], data=[pk], out=p + ".tmp.npz", root=None, states="base", single=1, route="",
                                      util=r["util"], g_moment=r["g_moment"], threads=2, device="cpu", sealed=False, smoke=False, max_graphs=0)
            rr = CC.RunRecord(PR.__file__, a); CC.run_guarded(rr, lambda: PR.main(a, CC, rr, model=PT.build(r))); os.replace(p + ".tmp.npz", p)
            FN._table_job((key, [p], t, False))
        T = pickle.load(open(t, "rb")); pb = T["pb"]; e = pb["env"]["sw_both"][0]
        res[key] = dict(gn=e["gn"], rec50=e["govset50_recall"], Mtrue=e["Mmax_true"], Mpred=e["Mmax_pred"], dl_gn=pb["env"]["dl_sw_both"][0]["gn"],
                        dead=max(pb["case"]["dead"][0]["gn"]), hl93_strength=max(pb["case"]["hl93_strength"][0]["gn"]))
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--variants", default="base,brace,cross,both"); ap.add_argument("--labels", default="L_e150,N_e150")
    ap.add_argument("--scales", default=""); A = ap.parse_args()
    os.makedirs(DIAG, exist_ok=True); sf = os.path.join(DIAG, "summary.json"); summ = json.load(open(sf)) if os.path.exists(sf) else {}
    jobs = [(v, 1.0) for v in A.variants.split(",") if v] + [(f"crossK{float(s):g}", float(s)) for s in A.scales.split(",") if s]
    for v, sc in jobs:
        t0 = time.time(); pk, info = make(v, sc); res = predict(pk, os.path.join(DIAG, v), A.labels)
        summ[v] = dict(info=info, res=res); json.dump(summ, open(sf, "w"), indent=1, default=float)
        for lab in A.labels.split(","):
            g = [res[f"{lab}_s{s}"]["gn"] for s in (0, 1, 2)]; dd = [res[f"{lab}_s{s}"]["dead"] for s in (0, 1, 2)]; rc = [res[f"{lab}_s{s}"]["rec50"] for s in (0, 1, 2)]
            print(f"{v:10s} {lab:7s} env gn {g[0]:.3f} {g[1]:.3f} {g[2]:.3f} mean {np.mean(g):.3f} | dead {np.mean(dd):.3f} | recall50 {np.mean(rc):.2f} | "
                  f"cross/girder Iy {info['cross_over_girder']:.4f} trusses {info['n_truss']} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
