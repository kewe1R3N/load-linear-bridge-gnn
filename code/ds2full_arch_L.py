"""ds2 FULL regeneration, arch: ds2_arch_L (imported unchanged; it re-points arch19_gen_L / arch19v2_gen_L hooks) plus the two
decisions taken after the pilot:
  1. steel-weight cap (rejects outlier designs): a seed is rejected if the homogeneous OR the heterogeneous design exceeds
       steel_kg_m2 > CAP_FACTOR * exp(CAP_C0 + CAP_C1 * span)
     with the log-linear fit of the pilot homogeneous designs (pilot_L/ds2, 100 arches): exp(5.245 + 0.00701 L) = 289 / 382 /
     543 kg/m2 at 60 / 100 / 150 m, CAP_FACTOR = 2.0 (pilot homog max ratio 1.44; het P90 1.61; the cap rejects 4 / 100 pilot
     seeds, all het outliers 2.1-6.3 x). Constants frozen here.
  2. het repair also restores the live-load deflection criterion (rib and tie plate thickness x f when defl > 1), in addition to
     strength, hanger limit and alpha_cr >= 5 (copy of arch19v2_gen_L.het with that one addition).
New file; no existing file modified.
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds2_arch_L as DA                                                     # noqa: E402  (patches first)
import arch19v2_gen_L as V                                                  # noqa: E402
import arch19_gen_L as A                                                    # noqa: E402

CAP_FACTOR, CAP_C0, CAP_C1 = 2.0, 5.24521765, 0.00701319


def steel_cap(span):
    return CAP_FACTOR * float(np.exp(CAP_C0 + CAP_C1 * span))


def design(seed):
    return DA.design(seed)


def build(seed, base, variant="homog"):
    r = DA.build(seed, base, variant)
    if r is None: return None
    s, m = r
    if m["steel_kg_m2"] > steel_cap(m["params"]["span"]): return "cap"
    return r


def het(seed, base, max_attempts=10, max_it=60):
    p, top, ld, st, S0, At0, ev0, info = base; nb = len(top["beams"])
    broles, troles = np.array(top["broles"]), np.array(top["troles"]); srng = np.random.default_rng([seed, A.SECTION_STREAM])
    for attempt in range(1, max_attempts + 1):
        H = V.het_factors(srng, top); ok = False; n_rep = 0
        for it in range(max_it):
            S, At = V.sections_het(p, top, st, H)
            At = np.where(troles == "hanger", At0 * H["afac"], At)
            ev = A.evaluate(p, top, S, At, ld)
            ub = ev["u_des"][:nb]; uh = ev["u_code"][nb:]; amin = float(ev["alpha"].min())
            bad_b = ub > 1.0; bad_h = (troles == "hanger") & (uh > A.U_HANGER)
            if not bad_b.any() and not bad_h.any() and amin >= A.ALPHA_T * 0.999 and ev["defl"] <= 1.0005: ok = True; break
            n_rep += 1
            H["tfac"][bad_b] *= np.minimum(1.6, ub[bad_b] ** 0.9 * 1.02); H["afac"][bad_h] *= np.minimum(1.6, uh[bad_h] / A.U_HANGER * 1.02)
            if amin < A.ALPHA_T * 0.999:
                f = min(1.15, (A.ALPHA_T / max(amin, 0.05)) ** 0.5 * 1.01); ty = ev["types"][int(np.argmin(ev["alpha"]))]
                grp = ("rib", "portal", "rib_strut") if ty.startswith("OOP") else ("rib", "tie")
                H["tfac"][np.isin(broles, grp)] *= f
                if ty.startswith("OOP"): H["afac"][troles == "rib_brace"] *= f
            if ev["defl"] > 1.0005:                                            # ds2 full: deflection restored by the repair
                H["tfac"][np.isin(broles, ("rib", "tie"))] *= min(1.15, ev["defl"] ** 0.5 * 1.01)
        if ok: break
    else:
        return None, attempt
    lr = {r_: float(np.std(np.log(S["A"][broles == r_]))) for r_ in A.BEAM_ROLES if (broles == r_).sum() > 1}
    lt = {r_: float(np.std(np.log(At[troles == r_]))) for r_ in A.TRUSS_ROLES if (troles == r_).sum() > 1}
    base2 = (p, top, ld, st, S, At, ev, info)
    r = V.build(seed, base2, "het", dict(section_attempts=attempt, repair_iterations=n_rep, s_r=H["s_r"], logA_std_within_role=lr, logA_std_truss_role=lt,
                                        logratio_std_beams=float(np.std(np.log(S["A"] / S0["A"]))), logratio_std_truss=float(np.std(np.log(At / At0))),
                                        defl_ratio=ev["defl"]))
    if r is None: return None, attempt
    out = DA.finalize(r, top, "het", seed)
    if out[1]["steel_kg_m2"] > steel_cap(p["span"]): return "cap", attempt
    return out, attempt
