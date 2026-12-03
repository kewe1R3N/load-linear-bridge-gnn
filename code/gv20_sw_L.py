"""gv20: LUMPED vs DISTRIBUTED steel self-weight by member type (arch19_sw_L method; 20 pilot structures per family =
first 10 homog + first 10 het). OpenSees linear, every beam split in 2 (sections i, mid, j), arch19_sw_L.solve imported.
  (a) lumped  : beam + truss self-weight at member ends (dataset / generator convention)
  (b) distrib.: beam self-weight as eleLoad beamUniform (local components of global -z); truss self-weight lumped in both
  deck DC / DW at the deck nodes in both. Weight / length = 77.0 kN/m3 x A x (1 + 0.20).
u_true (W_el) at sections i, mid, j: (a) ends only (what labels contain), (b) ends + mid. Factored: 1.25 DC + 1.5 DW + 1.75 LL
with the nl-check arrangement(s) (girder: all lanes, truck at mid first span; vierendeel: the four stability arrangements).
-> pilot_L/gv20/sw/<fam>_<variant>_<k>.pkl ; usage: gv20_sw_L.py fam [nproc=5]
"""
import json, os, pickle, sys
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arch19_check_L as K1
import arch19_sw_L as SW
import arch19_fe_L as F
import diag10_common_L as C
import gv20_common_L as G
import gv20_check_L as GC

OUTD = f"{G.Y2R}/pilot_L/gv20/sw"; FAM = sys.argv[1] if len(sys.argv) > 1 else "girder"


def sec_u(fe, fl, Nt, Aa, Wy, Wz, tA):
    q = np.abs(fl); e1 = np.arange(fe.nb0) * 2; e2 = e1 + 1
    def u(row, side): o = 6 * side; return row[:, o] / (F.FY * Aa) + row[:, o + 4] / (F.FY * Wy) + row[:, o + 5] / (F.FY * Wz)
    return np.stack([u(q[e1], 0), u(q[e1], 1), u(q[e2], 1)], 1), np.abs(Nt) / (F.FY * tA)


def run(job):
    fam, variant, k = job; tag = f"{fam}_{variant}_{k}"; out = f"{OUTD}/{tag}.pkl"
    if os.path.exists(out): return tag
    f = GC.files(fam, "new_" + variant)[k]; z = np.load(f); meta = json.loads(str(z["gv20_meta"])); b = C.load(f)
    M = GC.mod(fam); p, top = M._geometry(meta["seed"]); ld = M.design_loads(p, top); fe = K1.fe_of(b, 2)
    Aa, tA = b.beam_A.numpy(), b.member_A.numpy(); Wy, Wz = z["beam_Wy"].astype(float), z["beam_Wz"].astype(float)
    sw = G.self_weight(top["P"], top["beams"], top["trusses"], Aa, tA)
    swt = G.self_weight(top["P"], [], top["trusses"], Aa, tA)
    deck_dc, deck_dw = ld["DC_deck"], ld["DW"]
    wpl = G.RHO_STEEL * fe.A * (1 + G.KAPPA_B)
    loc = np.einsum("eij,j->ei", fe.R, np.array([0.0, 0.0, -1.0])) * wpl[:, None]; eleload = np.stack([loc[:, 1], loc[:, 2], loc[:, 0]], 1)
    if fam == "girder":
        lv = ld["live"]; xi = int(np.argmin(np.abs(lv["xpos"] - 0.5 * p["span_i"]))); LL = [lv["LANE"][ld["call"], 0] + lv["VEH"][ld["call"], 0, xi]]
    else:
        LL = list(ld["Q"])
    cases = [G.G_DC * (deck_dc + sw) + G.G_DW * deck_dw] + [G.G_LL * q for q in LL] + [G.G_DC * (deck_dc + swt) + G.G_DW * deck_dw]
    # last case gets eleload x 1.25 (eleload passed unfactored; scale here)
    R = SW.solve(fe, cases, G.G_DC * eleload)
    res = dict(tag=tag, roles=np.array([(M.BEAM_ROLES + M.TRUSS_ROLES)[i] for i in z["gv20_beam_role"]]), main=z["gv20_main_beam"].astype(bool), arr={})
    for c in range(len(LL)):
        fa = R[0][0] + R[1 + c][0]; na = R[0][1] + R[1 + c][1]; fb = R[-1][0] + R[1 + c][0]; nb_ = R[-1][1] + R[1 + c][1]
        res["arr"][c] = dict(a=sec_u(fe, fa, na, Aa, Wy, Wz, tA), b=sec_u(fe, fb, nb_, Aa, Wy, Wz, tA))
    res["dead_a"] = sec_u(fe, *R[0], Aa, Wy, Wz, tA); res["dead_b"] = sec_u(fe, *R[-1], Aa, Wy, Wz, tA)
    os.makedirs(OUTD, exist_ok=True); pickle.dump(res, open(out + ".tmp", "wb")); os.replace(out + ".tmp", out)
    print(tag, "ok", flush=True); return tag


if __name__ == "__main__":
    C.set_threads(1); npr = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    jobs = [(FAM, v, k) for v in ("homog", "het") for k in range(10)]
    with Pool(npr) as P:
        for _ in P.imap_unordered(run, jobs): pass
