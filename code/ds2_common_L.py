"""ds2: shared definitions for the unified three-family candidate dataset (arch / girder / vierendeel). New file.

Neutral extra fields (identical names and meaning in all three families; the existing keys/dtypes are untouched):
  beam_Wy, beam_Wz (nb,) f4        elastic section moduli about local y / z (true thin-walled section)
  beam_sec (nb, 5) f4              [h, b, tf, tw, kind] h = extent along local z, b = along local y; kind 1 box, 2 I
  beam_vecxz (nb, 3) f4            OpenSees vecxz used (= gen_vierendeel._frame rule)
  ds2_P_des () f4                  unfactored HL-93 live load (LL + IM, m, full length, all design lanes) / n loadable nodes [N]
  ds2_dead_load_vec (N, 3) f4      unfactored DC + DW nodal load vector (vertical), all nodes (steel self-weight lumped)
  ds2_dead_dc_vec, ds2_dead_dw_vec (N, 3) f4   DC and DW parts
  ds2_dead_member_N (nt,), ds2_dead_beam_basic (nb, 6) f4   OpenSees linear labels of ds2_dead_load_vec
  ds2_util_true, ds2_util_code (nb + nt,) f4   utilisation of the STORED case, [beams, trusses]: true W_el / old formula
  ds2_beam_role (nb,), ds2_member_role (nt,) i8 index into ds2_meta['role_names'] = ROLES (global vocabulary)
  ds2_main_beam (nb,), ds2_main_member (nt,) i1 1 = member of the governing set (main load-carrying members)
  ds2_Mcorr (nb, 4, 3) f4          analytic own-span local My [N m] of transverse members at sections [i, mid, j], unfactored:
                                   comp 0 distributed steel self-weight correction, 1 deck DC, 2 deck DW, 3 HL-93 design live
  ds2_zone (nb,) i1                girder only: section zone of girder elements (0 none, 1 end, 2 span, 3 pier; +10 interior girder)
  ds2_meta () str                  JSON: family, version, seed, variant, params, design results, role_names, factors
Het files additionally carry the existing gen_het keys beam_role / member_role (gen_het.ROLE_IDS), as the old het files.
"""
from __future__ import annotations
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
Y2R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ROLES = ["rib", "tie", "cross", "end_cross", "rib_strut", "portal", "stringer",          # arch beams
         "girder", "gcross", "sup_cross",                                               # girder beams
         "chord_top", "chord_bot", "post", "end_post", "vcross", "vend_cross", "strut", "vportal",   # vierendeel beams
         "hanger", "rib_brace", "deck_brace", "lat_brace", "brace_bot", "brace_top"]    # trusses
RID = {r: i for i, r in enumerate(ROLES)}
# family role name -> global name (name clashes between families are disambiguated)
FAMMAP = {"arch": {}, "girder": {"cross": "gcross"}, "vierendeel": {"cross": "vcross", "end_cross": "vend_cross", "portal": "vportal"}}
MAIN = {"arch": ("rib", "tie", "hanger"), "girder": ("girder",), "vierendeel": ("chord_top", "chord_bot", "post", "end_post")}
TRANSVERSE = {"arch": ("cross", "end_cross", "rib_strut", "portal"), "girder": ("gcross", "sup_cross"),
              "vierendeel": ("vcross", "vend_cross", "strut", "vportal")}
GEN_HET = {"chord_bot": 0, "chord_top": 1, "post": 2, "end_post": 2, "vcross": 3, "vend_cross": 3, "strut": 4, "vportal": 4,
           "rib": 5, "tie": 6, "rib_strut": 7, "portal": 7, "cross": 8, "end_cross": 8, "stringer": 8,
           "girder": 9, "gcross": 10, "sup_cross": 10, "hanger": 12,
           "rib_brace": 11, "deck_brace": 11, "lat_brace": 11, "brace_bot": 11, "brace_top": 11}   # gen_het.ROLE_IDS
RENAME = {"arch2_P_des": "ds2_P_des", "beam_Mcorr": "ds2_Mcorr", "dead_load_vec": "ds2_dead_load_vec", "dead_dc_vec": "ds2_dead_dc_vec",
          "dead_dw_vec": "ds2_dead_dw_vec", "dead_member_N": "ds2_dead_member_N", "dead_beam_basic": "ds2_dead_beam_basic",
          "util_true": "ds2_util_true", "util_code": "ds2_util_code"}
DROP = ("arch2_beam_role", "arch2_member_role", "arch2_meta", "gv20_beam_role", "gv20_member_role", "gv20_main_beam", "gv20_main_member", "gv20_meta",
        "beam_role", "member_role")
SEED0 = {"arch": 9_300_000_000, "girder": 9_310_000_000, "vierendeel": 9_320_000_000}


def _js(o):
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, set): return sorted(o)
    return str(o)


def finalize(sample, meta, fam, broles, troles, variant, extra_meta=None, zone=None):
    """Existing-format sample from a family generator -> ds2 key set (rename / drop family-specific extra keys, add the global
    role fields, main masks, het gen_het roles, ds2_meta). broles / troles: family role names (mapped by FAMMAP)."""
    out = {k: v for k, v in sample.items() if k not in DROP and k not in RENAME}
    for a, b in RENAME.items():
        if a in sample: out[b] = sample[a]
    mp = FAMMAP[fam]; gb = [mp.get(r, r) for r in broles]; gt = [mp.get(r, r) for r in troles]
    out["ds2_beam_role"] = np.array([RID[r] for r in gb], np.int64); out["ds2_member_role"] = np.array([RID[r] for r in gt], np.int64)
    out["ds2_main_beam"] = np.array([r in MAIN[fam] for r in gb], np.int8); out["ds2_main_member"] = np.array([r in MAIN[fam] for r in gt], np.int8)
    if zone is not None: out["ds2_zone"] = np.asarray(zone, np.int8)
    if variant == "het":
        out["beam_role"] = np.array([GEN_HET[r] for r in gb], np.int64); out["member_role"] = np.array([GEN_HET[r] for r in gt], np.int64)
    m = dict(meta); m.update(family=fam, dataset="ds2", variant=variant, role_names=ROLES, main_roles=list(MAIN[fam]), transverse_roles=list(TRANSVERSE[fam]))
    if extra_meta: m.update(extra_meta)
    out["ds2_meta"] = np.array(json.dumps(m, default=_js))
    return out, m
