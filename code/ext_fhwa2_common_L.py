"""External check, FHWA-HIF-18-046 Example 2 (three-span continuous steel I-girder bridge): data and helpers. New file.

POST HOC (after the v2 freeze); plan: eaai_v2/external/fhwa_ex2/PLAN_20261124.md. No frozen file is imported for writing; only
arch19_fe_L (FE class) is reused read-only. All source values are in US units as printed and converted here.
Source pages: section 9.2 (printed pp. 311-), Figures 193-195, Tables 28, 35, 36, 38, 39, 40, 44, 45.
"""
from __future__ import annotations
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arch19_fe_L as F                                                     # noqa: E402

FT, IN, KIP = 0.3048, 0.0254, 4448.2216152605
KSI = KIP / IN ** 2
E_S = 29000.0 * KSI; NU = 0.3; G_S = E_S / (2 * (1 + NU))
E_XF = 0.65 * E_S                                                           # Table 40: cross-frame modulus reduced to 65 %

SPANS_FT = (160.0, 210.0, 160.0); L_FT = 530.0
XS_FT = np.r_[np.arange(0, 161, 20.0), 160 + 21.0 * np.arange(1, 11), 370 + 20.0 * np.arange(1, 9)]   # 27 cross-frame stations
PIERS_FT = (0.0, 160.0, 370.0, 530.0)
N_G = 4; SPACING_FT = 11.0; OVERHANG_FT = 3.75; WIDTH_FT = 40.5; ROADWAY_FT = 37.5; BARRIER_FT = 1.5
YS_FT = (np.arange(N_G) - (N_G - 1) / 2) * SPACING_FT

WEB = (92.0, 0.625)                                                         # in
# section name -> (top flange b, t, bottom flange b, t) in inches (Figure 195; C-C thickness fixed by Table 28 area)
FLANGES = {"A": (18.0, 1.0, 18.0, 1.0), "B": (20.0, 1.25, 22.0, 1.375), "C": (20.0, 2.5, 22.0, 2.75)}
# section layout from the centre line of the end bearing (ft)
LAYOUT_FT = [(0.0, 109.75, "A"), (109.75, 134.25, "B"), (134.25, 185.75, "C"), (185.75, 207.25, "B"), (207.25, 322.75, "A"),
             (322.75, 344.25, "B"), (344.25, 395.75, "C"), (395.75, 420.25, "B"), (420.25, 530.0, "A")]
CHANGES_FT = sorted({a for a, _, _ in LAYOUT_FT[1:]})
TABLE28 = {"A": (93.50, 118401.0), "B": (112.75, 160309.0), "C": (168.00, 286524.0)}       # A in2, I in4
TABLE36_FT = {"A": (0.649, 5.710, 0.047, 0.933e-3), "B": (0.783, 7.731, 0.100, 1.873e-3), "C": (1.167, 13.818, 0.198, 0.012)}  # A, Iyy, Izz, J
# equivalent cross-frame beams (Tables 38, 39), ft units: A, I strong, shear area
XF_INT_FT = dict(A=1.540, I=1.061, Av=0.024); XF_PIER_FT = dict(A=0.232, I=1.323, Av=0.025)
# Table 35, per girder, k/ft (cross-frames in k per cross-frame line)
DEAD = dict(sw={"A": 0.319, "B": 0.384, "C": 0.575}, xf=(1.25, 0.63), sip=(0.17, 0.083), deck=(1.31, 1.10),
            haunch_int={"A": 0.075, "B": 0.078, "C": 0.053}, haunch_ext={"A": 0.155, "B": 0.152, "C": 0.103}, barrier=0.20, fws=(0.33, 0.23))
REACT_1D_DECK_INT = (71.15, 276.0, 276.0, 71.15)                            # k, interior girder, deck slab 1.31 k/ft (section 9.2.1.4)


def section_at(x_ft):
    for a, b, s in LAYOUT_FT:
        if a - 1e-9 <= x_ft <= b + 1e-9: return s
    raise ValueError(x_ft)


def isec(name):
    """Unsymmetric welded I: properties in SI. Iy = strong axis (vertical bending), Iz = weak axis, J = sum b t^3 / 3."""
    bt, tt, bb, tb = FLANGES[name]; hw, tw = WEB
    parts = [(bb * tb, tb / 2, bb * tb ** 3 / 12), (hw * tw, tb + hw / 2, tw * hw ** 3 / 12), (bt * tt, tb + hw + tt / 2, bt * tt ** 3 / 12)]
    A = sum(a for a, _, _ in parts); zc = sum(a * z for a, z, _ in parts) / A
    Iy = sum(i + a * (z - zc) ** 2 for a, z, i in parts)
    Iz = (tt * bt ** 3 + tb * bb ** 3 + hw * tw ** 3) / 12
    J = (bt * tt ** 3 + bb * tb ** 3 + hw * tw ** 3) / 3
    h = tb + hw + tt
    return dict(A=A * IN ** 2, Iy=Iy * IN ** 4, Iz=Iz * IN ** 4, J=J * IN ** 4, h=h * IN, zc=zc * IN, A_in2=A, Iy_in4=Iy,
                Wy_top=Iy / (h - zc) * IN ** 3, Wy_bot=Iy / zc * IN ** 3, Wz=Iz / (max(bt, bb) / 2) * IN ** 3,
                b=max(bt, bb) * IN, tf=0.5 * (tt + tb) * IN, tw=tw * IN)


def timoshenko_bend(k, L, EI, GAv, v1, r1, v2, r2, s):
    """Overwrite the bending block of local stiffness k (n,12,12) with the shear-flexible (Timoshenko) one."""
    phi = 12 * EI / (GAv * L ** 2); a = 12 * EI / L ** 3 / (1 + phi); b = 6 * EI / L ** 2 / (1 + phi)
    c = (4 + phi) * EI / L / (1 + phi); d = (2 - phi) * EI / L / (1 + phi)
    for (i, j, x) in ((v1, v1, a), (v2, v2, a), (v1, v2, -a), (r1, r1, c), (r2, r2, c), (r1, r2, d),
                      (v1, r1, s * b), (v1, r2, s * b), (v2, r1, -s * b), (v2, r2, -s * b)):
        k[:, i, j] = x; k[:, j, i] = x


def make_fe(P, beams, bc, timo=None):
    """beams: (i, j, A, E, G, J, Iy, Iz). timo: {beam index: G*Av} -> vertical-plane bending (Iy block) made shear-flexible."""
    fe = F.FE(np.asarray(P, float), beams, [], bc, 1)
    if timo:
        idx = np.array(sorted(timo)); gav = np.array([timo[i] for i in idx])
        kk = fe.kl[idx].copy(); timoshenko_bend(kk, fe.L[idx], fe.E[idx] * fe.Iy[idx], gav, 2, 4, 8, 10, -1.0)
        fe.kl[idx] = kk; fe.KT = fe.kl @ fe.T
    return fe


def reactions(fe, U, Fext):
    fe.factor(); R = (fe._K @ U.T).T - Fext
    return R
