"""arch19 v2 geometric-nonlinearity check (as arch19_nl_L for v1): first 10 homog + 10 het v2 structures, corotational,
n_sub 4; cases: four Strength I arrangements (1.25 DC + 1.5 DW + 1.75 (LL + IM)), stab18 patterns a / b1 at linear max
utilisation 1 (label formula), and dead (unfactored) + HL-93 full live (service-like, 1.0 / 1.0). Utilisation reported with the
true moduli (u_true) and the label formula (u_code). -> pilot_L/arch19/v2/nl/<tag>.pkl"""
import json, os, pickle, sys, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arch19v2_gen_L as V
import arch19_gen_L as A, arch19_fe_L as F, arch19_check_L as K1, arch19_nl_L as N1, arch19v2_check_L as K2
import diag10_common_L as C, diag11_common_L as D11, loadcases_L as LC

OUTD = f"{C.Y2R}/pilot_L/arch19/v2/nl"


def run(job):
    variant, k = job; tag = f"{variant}_{k}"; out = f"{OUTD}/{tag}.pkl"
    if os.path.exists(out): return tag
    f = K2.files(variant)[k]; z = np.load(f); meta = json.loads(str(z["arch2_meta"])); b = C.load(f); t0 = time.time()
    fe = K1.fe_of(b, 4); dk = LC.Deck(b.pos.numpy(), b.bc_mask_dof.numpy()); ld = np.flatnonzero(dk.loadable)
    p, top = A._geometry(meta["seed"]); ldd = V.design_loads(p, top)
    dc = z["dead_dc_vec"][:, 2].astype(float); dw = z["dead_dw_vec"][:, 2].astype(float)
    H = C.fe_unit(b, ld); fu = D11.util_w(b); pats = K1.patterns(b.pos.numpy(), ld)
    cases = {f"uls{c}": V.G_DC * dc + V.G_DW * dw + V.G_LL * ldd["LL"][c] for c in range(4)}
    cases["service"] = dc + dw + ldd["LL"][0]
    for nm, key in (("a1", "a"), ("b1_1", "b1")):
        v = np.zeros(fe.n0); v[ld] = -pats[key] / fu(pats[key] @ H).max(); cases[nm] = v
    Aa, Iy, Iz, tA = (getattr(b, x).numpy() for x in ("beam_A", "beam_Iy", "beam_Iz", "member_A"))
    Wy, Wz = z["beam_Wy"].astype(float), z["beam_Wz"].astype(float)
    res = dict(tag=tag, seed=meta["seed"], span=meta["params"]["span"], alpha=meta["alpha"], r={})
    for nm, fzv in cases.items():
        U = fe.solve(A.zvec(fe, fzv)); fl, Nt = fe.forces(U); qb = fe.basic_orig(fl)[0]
        ul = F.util_true(qb[None], Nt, Aa, Wy, Wz, tA)[0]; ulc = F.util_code(qb[None], Nt, Aa, Iy, Iz, tA)[0]
        q, reached = N1.nl_solve(fe, fzv, float(np.abs(U).max()))
        r = dict(u_lin_max=float(ul.max()), converged=q is not None, reached=reached)
        if q is not None:
            un = F.util_true(q[0][None], q[1][None], Aa, Wy, Wz, tA)[0]; unc = F.util_code(q[0][None], q[1][None], Aa, Iy, Iz, tA)[0]
            gov = un >= 0.5 * un.max(); govc = unc >= 0.5 * unc.max()
            r.update(u_nl_max=float(un.max()), amp=float(un.max() / ul.max()), gn=float(np.abs(ul - un)[gov].max() / un.max()),
                     amp_code=float(unc.max() / ulc.max()), gn_code=float(np.abs(ulc - unc)[govc].max() / unc.max()))
        res["r"][nm] = r
    res["time"] = time.time() - t0
    os.makedirs(OUTD, exist_ok=True); pickle.dump(res, open(out + ".tmp", "wb")); os.replace(out + ".tmp", out)
    print(tag, {k_: (round(v["amp"], 3) if v["converged"] else "fail") for k_, v in res["r"].items()}, f"{res['time']:.0f}s", flush=True)
    return tag


if __name__ == "__main__":
    C.set_threads(1); npr = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    with Pool(npr) as P:
        for _ in P.imap_unordered(run, [(v, k) for v in ("homog", "het") for k in range(10)]): pass
