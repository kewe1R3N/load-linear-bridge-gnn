"""ds2 FULL regeneration, girder: ds2_girder_L (zoned) with ONE bug fix found in the full-run checks (new file; ds2_girder_L is
imported unchanged and its rho_flb is re-pointed in this process).
Bug: ds2_girder_L.rho_flb = 1 - 0.3 (lambda_f - lambda_pf) / (lambda_rf - lambda_pf) has no lower bound. Homogeneous designs keep
bf / 2tf <= 12 < lambda_rf = 15.9 (rho >= 0.86), but heterogeneous plate scatter can thin a flange beyond lambda_rf, where the formula
becomes small or NEGATIVE, so that the design utilisation of that member was understated (found: true u up to 2.2 under the
generator's own HL-93 envelope in 9 / 400 het development girders). Fix: the AASHTO noncompact formula up to lambda_rf (unchanged),
and beyond it the elastic continuation rho = 0.7 (lambda_rf / lambda_f)^2 (continuous at lambda_rf; plate-buckling ~ 1/lambda^2).
Homogeneous designs are bit-identical to ds2_girder_L (their flanges never exceed lambda_rf).
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds2_girder_L as M                                                    # noqa: E402


def rho_flb(top, S):
    r = np.ones(len(top["beams"]))
    for e, ro in enumerate(top["broles"]):
        if ro != "girder" or S["kind"][e] != 2: continue
        lf = S["b"][e] / (2 * S["tf"][e])
        if lf > M.LAMRF: r[e] = 0.7 * (M.LAMRF / lf) ** 2
        elif lf > M.LAMPF: r[e] = 1 - 0.3 * (lf - M.LAMPF) / (M.LAMRF - M.LAMPF)
    return r


M.rho_flb = rho_flb


def design(seed):
    return M._design(seed, zoned=True)


build = M.build
het = M.het
