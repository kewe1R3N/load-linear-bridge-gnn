"""ds2: LUMPED vs DISTRIBUTED steel self-weight by member type, all three families (gv20_sw_L / arch19_sw_L method; first 10
homog + first 10 het of each ds2 set). OpenSees linear, beams split in 2 (sections i, mid, j; arch19_sw_L.solve imported).
(a) lumped beam + truss self-weight at member ends (dataset convention); (b) beam self-weight as eleLoad beamUniform, trusses
lumped in both; deck DC / DW at the deck nodes in both. u_true (W_el); (a) ends only, (b) ends + mid. Strength I with the
nl-check arrangement(s) (girder: all lanes, truck at mid first span; arch / vierendeel: the four stability arrangements).
-> pilot_L/ds2/sw/<fam>_<set>_<k>.pkl ; usage: ds2_sw_L.py fam [nproc=5]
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
import ds2_common_L as D
import ds2_check_L as DC
import ds2_loads_L as DL

OUTD = f"{G.Y2R}/pilot_L/ds2/sw"; FAM = sys.argv[1] if len(sys.argv) > 1 else "girder"


def sec_u(fe, fl, Nt, Aa, Wy, Wz, tA):
    q = np.abs(fl); e1 = np.arange(fe.nb0) * 2; e2 = e1 + 1
    def u(row, side): o = 6 * side; return row[:, o] / (F.FY * Aa) + row[:, o + 4] / (F.FY * Wy) + row[:, o + 5] / (F.FY * Wz)
    return np.stack([u(q[e1], 0), u(q[e1], 1), u(q[e2], 1)], 1), np.abs(Nt) / (F.FY * tA)


def run(job):
    fam, st, k = job; tag = f"{fam}_{st}_{k}"; out = f"{OUTD}/{tag}.pkl"
    if os.path.exists(out): return tag
    f = DC.files(fam, st)[k]; z = np.load(f); meta = json.loads(str(z["ds2_meta"])); b = C.load(f); fe = K1.fe_of(b, 2)
    Aa, tA = b.beam_A.numpy(), b.member_A.numpy(); Wy, Wz = z["beam_Wy"].astype(float), z["beam_Wz"].astype(float)
    P = b.pos.numpy(); bi, mi = b.beam_index.numpy().T, b.member_index.numpy().T
    sw = G.self_weight(P, [tuple(x) for x in bi], [tuple(x) for x in mi], Aa, tA); swt = G.self_weight(P, [], [tuple(x) for x in mi], Aa, tA)
    dc, dw = DL.dead_parts(z); deck_dc = dc - sw                           # stored DC = lumped steel + deck DC
    if fam == "girder":
        import ds2_girder_L as M
        p, top = M._geometry(meta["seed"], meta["params"].get("zoned", False)); ld = M.design_loads(p, top); lv = ld["live"]
        xi = int(np.argmin(np.abs(lv["xpos"] - 0.5 * p["span_i"]))); LL = [lv["LANE"][ld["call"], 0] + lv["VEH"][ld["call"], 0, xi]]
    elif fam == "vierendeel":
        import gv20_vier_L as M
        p, top = M._geometry(meta["seed"]); LL = list(M.design_loads(p, top)["Q"])
    else:
        import ds2_arch_L as M, arch19_gen_L as A
        p, top = A._geometry(meta["seed"]); LL = list(M.design_loads(p, top)["LL"])
    wpl = G.RHO_STEEL * fe.A * (1 + G.KAPPA_B)
    loc = np.einsum("eij,j->ei", fe.R, np.array([0.0, 0.0, -1.0])) * wpl[:, None]; eleload = np.stack([loc[:, 1], loc[:, 2], loc[:, 0]], 1)
    cases = [G.G_DC * (deck_dc + sw) + G.G_DW * dw] + [G.G_LL * q for q in LL] + [G.G_DC * (deck_dc + swt) + G.G_DW * dw]
    R = SW.solve(fe, cases, G.G_DC * eleload)
    res = dict(tag=tag, roles=np.array([D.ROLES[i] for i in z["ds2_beam_role"]]), main=z["ds2_main_beam"].astype(bool),
               lumped_vs_stored_dc=float(np.abs(sw + deck_dc - dc).max()), arr={})
    for c in range(len(LL)):
        fa = R[0][0] + R[1 + c][0]; na = R[0][1] + R[1 + c][1]; fb = R[-1][0] + R[1 + c][0]; nb_ = R[-1][1] + R[1 + c][1]
        res["arr"][c] = dict(a=sec_u(fe, fa, na, Aa, Wy, Wz, tA), b=sec_u(fe, fb, nb_, Aa, Wy, Wz, tA))
    os.makedirs(OUTD, exist_ok=True); pickle.dump(res, open(out + ".tmp", "wb")); os.replace(out + ".tmp", out)
    print(tag, "ok", flush=True); return tag


if __name__ == "__main__":
    C.set_threads(1); npr = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    jobs = [(FAM, s, k) for s in DC.all_sets(FAM) if not s.startswith("old") for k in range(10)]
    with Pool(npr) as P:
        for _ in P.imap_unordered(run, jobs): pass
