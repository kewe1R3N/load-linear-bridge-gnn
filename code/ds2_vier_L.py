"""ds2 vierendeel: gv20_vier_L (vier2, imported unchanged: true-modulus sizing, HL-93 moving-load envelope, deflection,
alpha_cr >= 5 with deck-braced floor beams) with the ds2 neutral key set (ds2_common_L.finalize). New file."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gv20_vier_L as VV                                                    # noqa: E402
import ds2_common_L as D                                                    # noqa: E402

FAM = "vierendeel"


def design(seed):
    return VV._design(seed)


def _fin(r, top, variant):
    if r is None: return None
    s, m = r; m["version"] = "ds2"; return D.finalize(s, m, FAM, top["broles"], top["troles"], variant)


def build(seed, base, variant="homog"):
    return _fin(VV.build(seed, base, variant), base[1], variant)


def het(seed, base):
    r, att = VV.het(seed, base)
    return (_fin(r, base[1], "het") if r is not None else None), att
