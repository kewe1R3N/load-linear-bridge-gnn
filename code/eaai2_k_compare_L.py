"""Post-freeze exploratory comparison of L and its controls (GNNLoadLinP, GNNLoadLinA, optionally K) under graph changes that
do not change the FE answer. New file. Metric = eaai2_validate_L: env_sw_both gn, edit state, main members, true utilisation.

Graph variants (FE reference identical in all of them):
  asis     the structure as stored
  nobrace  every truss removed (girder family: the deck-plane bracing, which carries no force under vertical loads; checked)
  bc       in-plane translations restrained at every bearing (never varied in training)
Data: --dir with test_*.pkl (development pickles or a directory of links to the FHWA Example 2 variants).

  python code/eaai2_k_compare_L.py --dir eaai_v2/data/dev --sets homog_girder,het_girder --models L=<ckpt>,LP=<run>,LA=<run> --out x.json
"""
import argparse, copy, importlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import eaai2_common_L as EC  # noqa: E402
import eaai2_evalcore_L as C  # noqa: E402
import eaai2_validate_L as EV  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--sets", default="homog_girder,het_girder")
ap.add_argument("--models", required=True); ap.add_argument("--out", required=True); ap.add_argument("--device", default="cuda")
ap.add_argument("--n_graphs", type=int, default=100); ap.add_argument("--variants", default="asis,nobrace,bc")
A = ap.parse_args()
ev = EV.Evaluator(A.device, 3, A.dir, A.n_graphs, "true", "main"); torch = C.torch
import models_loadlin_PA_L as PA  # noqa: E402


def load(spec):
    """spec = frozen checkpoint file (class L) or a checkpoints_k run directory (class from k_meta.json, selected checkpoint)."""
    if os.path.isdir(spec):
        meta = json.load(open(os.path.join(spec, "k_meta.json"))); mod, cls = meta["model_class"].rsplit(".", 1)
        m = getattr(importlib.import_module(mod), cls)(d=256); ck = json.load(open(os.path.join(spec, "validation.json")))["selected"]["ckpt"]
    else:
        kind, ck = spec.split(":", 1) if ":" in spec else ("L", spec)                # "N:<ckpt>" = another frozen direct-route model
        m = EC.build_model(kind, "sqrt_rin")
    m.load_state_dict(torch.load(ck, map_location="cpu")); return m.to(A.device).eval(), ck


def variant(s, v):
    if v == "asis": return s
    if v == "nobrace":
        Mt, Mb = s.member_index.shape[1], s.beam_index.shape[1]
        return PA._subset(s, torch.zeros(Mt, dtype=torch.bool), torch.ones(Mb, dtype=torch.bool))
    c = copy.copy(s); bc = s.bc_mask_dof.clone(); sup = bc[:, 2] > 0.5; bc[sup, 0] = 1; bc[sup, 1] = 1; c.bc_mask_dof = bc; return c


res = {}
for item in A.models.split(","):
    name, spec = item.split("=", 1); m, ck = load(spec)
    P = C.Predictor.__new__(C.Predictor); P.m = m; P.route = "direct"; P.device = A.device; res[name] = dict(ckpt=ck)
    for sname, G_ in ev.sets:
        if sname not in A.sets.split(","): continue
        rows = {v: [] for v in A.variants.split(",")}; chg = {v: [] for v in A.variants.split(",")}; tr_level = []
        for G in G_:
            s, uF, mk, kinds = G["s"], G["uF"], G["mask"], G["kinds"]; Mb, Mt = s.beam_index.shape[1], s.member_index.shape[1]
            ii = np.flatnonzero(np.isin(kinds, EV.SWEEP_KINDS)); EF = uF[ii].max(0).values; Mm = float((EF * mk).max()); base = None
            tr_level.append(float(uF[:, Mb:].max() / uF.max()) if Mt else 0.0)
            for v in rows:
                tN, qb = P.predict(variant(s, v), G["Fz"], G["ld"])
                if v == "nobrace": tN = torch.zeros(len(G["Fz"]), Mt, dtype=torch.float64)
                EP = C.util_batch(s, tN, qb)[ii].max(0).values; rows[v].append(C.gn(EP, EF, mk))
                if base is None: base = EP
                chg[v].append(float(((EP - base).abs() * mk)[:Mb].max() / Mm))
        res[name][sname] = dict(n=len(G_), truss_FE_level_max=max(tr_level),
                                **{v: dict(P90=float(np.quantile(r, .9)), median=float(np.median(r)), values=r if len(r) <= 3 else None,
                                           change_P90=float(np.quantile(chg[v], .9)), change_median=float(np.median(chg[v]))) for v, r in rows.items()})
        print(name, sname, {v: (round(x["P90"], 4), round(x["change_median"], 4)) for v, x in res[name][sname].items() if isinstance(x, dict)},
              "truss FE level", f"{max(tr_level):.1e}", flush=True)
    json.dump(res, open(A.out, "w"), indent=1)
