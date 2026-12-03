"""Y2R data X: heterogeneous per-member sections on top of the ORIGINAL generators (PREREG_Y2R "Models and data").

Pairing: for generator seed s, geometry, loads, E, A_ch, I_ch and the truss role areas come from the unchanged
original `_build_topology(default_rng(s))` (imported, not copied). Acceptance of a seed is decided by the unchanged
original `generate_one(s)`, so file truss_k.npz of split X has exactly the geometry/loads of file truss_k.npz of the
original corpus. Per-member sections come from a SEPARATE stream `default_rng([s, 7])`:
    beams : A_m = A_ch  * exp(s_r + s_m),  I_m = A_m^2/12 * k_m,  k_m ~ U(generator I/A^2 range),  Iy = Iz = J = I_m
    trusses: A_m = A_role * exp(s_r + s_m)  (A_role = generator area of that truss role: A_br, A_h)
    s_r ~ N(0, 0.30) per role and graph, s_m ~ N(0, 0.25) per member.
Draw order on the section stream: s_r (sorted role names), s_m (beams then trusses, generator order), k_m (beams).
If the heterogeneous model fails the original gates (analysis failure, rel_resid > 1e-3, |u| > 10 m), the sections
are redrawn by continuing the same section stream (geometry never resampled); attempts are recorded.
Node inputs: node A = mean incident member area (trusses + beams), node I = mean incident beam I (fallback I_ch for
nodes without beams), node E = graph E -- identical to y2_scale/run_scale.py::rebuild_inputs.
Copied/adapted from structfm/physics/gen_vierendeel.py (_solve, generate_one); originals untouched.
"""
from __future__ import annotations
import sys
import numpy as np

sys.path.insert(0, "/home/kewei/GeoPhysicsMAE/structfm/physics")
import openseespy.opensees as ops                                     # noqa: E402
import gen_vierendeel as GV                                            # noqa: E402
import gen_arch as GA                                                  # noqa: E402
import gen_girder as GG                                                # noqa: E402
from gen_vierendeel import _frame, _nodal_residual, basic_from_local, NU  # noqa: E402

MODS = {"vierendeel": GV, "arch": GA, "girder": GG}
KRANGE = {"vierendeel": (1.0, 3.0), "arch": (1.0, 3.0), "girder": (1.5, 4.0)}   # k = 12 I / A^2 (generator)
SIG_ROLE, SIG_MEMBER = 0.30, 0.25
SECTION_STREAM = 7
MAX_SECTION_ATTEMPTS = 50
ROLE_IDS = {r: i for i, r in enumerate(
    ["chord_bot", "chord_top", "post", "floor", "strut_top",            # vierendeel beams
     "rib", "tie", "rib_strut", "tie_strut",                           # arch beams
     "girder", "floor_beam",                                           # girder beams
     "bracing", "hanger"])}                                            # trusses


def beam_role(fam, pi, pj):
    d = np.asarray(pj) - np.asarray(pi); L = np.linalg.norm(d)
    zi, zj = pi[2], pj[2]
    if fam == "vierendeel":
        if abs(d[0]) > 0.99 * L:
            return "chord_top" if min(zi, zj) > 1e-6 else "chord_bot"
        if abs(d[2]) > 0.99 * L:
            return "post"
        return "strut_top" if min(zi, zj) > 1e-6 else "floor"
    if fam == "arch":
        if abs(d[1]) > 0.99 * L:
            return "rib_strut" if min(zi, zj) > 1e-6 else "tie_strut"
        return "rib" if max(zi, zj) > 1e-6 else "tie"
    return "girder" if abs(d[0]) > 0.99 * L else "floor_beam"


def truss_role(fam, pi, pj):
    d = np.asarray(pj) - np.asarray(pi); L = np.linalg.norm(d)
    if fam == "arch" and abs(d[2]) > 0.99 * L:
        return "hanger"
    return "bracing"


def draw_sections(fam, srng, nodes, beams, trusses, sec):
    broles = [beam_role(fam, nodes[i], nodes[j]) for (i, j) in beams]
    troles = [truss_role(fam, nodes[i], nodes[j]) for (i, j, _a) in trusses]
    roles = sorted(set(broles) | set(troles))
    s_r = dict(zip(roles, srng.normal(0.0, SIG_ROLE, len(roles))))
    s_m = srng.normal(0.0, SIG_MEMBER, len(beams) + len(trusses))
    lo, hi = KRANGE[fam]
    k = srng.uniform(lo, hi, len(beams))
    A_b = np.array([sec["A_ch"] * np.exp(s_r[r] + s_m[n]) for n, r in enumerate(broles)])
    I_b = A_b ** 2 / 12.0 * k
    A_t = np.array([a * np.exp(s_r[r] + s_m[len(beams) + n]) for n, ((_i, _j, a), r) in enumerate(zip(trusses, troles))])
    return dict(A_b=A_b, I_b=I_b, k=k, A_t=A_t, broles=broles, troles=troles,
                s_r={r: float(v) for r, v in s_r.items()})


def solve_het(nodes, beams, trusses, A_t, supports, loads, E, G, A_b, I_b):
    """gen_vierendeel._solve with per-beam (A, Iy=Iz=J=I) and per-truss areas."""
    ops.wipe()
    try:
        ops.logFile("/dev/null", "-noEcho")
    except Exception:
        pass
    ops.model("basic", "-ndm", 3, "-ndf", 6)
    for k, (x, y, z) in enumerate(nodes):
        ops.node(k + 1, float(x), float(y), float(z))
    for n, fx in supports.items():
        ops.fix(n + 1, *[int(v) for v in fx])
    ops.uniaxialMaterial("Elastic", 1, float(E))
    etag = 1; frames = {}
    for b, (i, j) in enumerate(beams):
        R, vecxz = _frame(nodes[i], nodes[j]); ops.geomTransf("Linear", etag, *[float(v) for v in vecxz])
        ops.element("elasticBeamColumn", etag, i + 1, j + 1, float(A_b[b]), float(E), float(G),
                    float(I_b[b]), float(I_b[b]), float(I_b[b]), etag)
        frames[etag] = R; etag += 1
    beam_tags = list(range(1, etag))
    for t, (i, j, _a) in enumerate(trusses):
        ops.element("Truss", etag, i + 1, j + 1, float(A_t[t]), 1); etag += 1
    truss_tags = list(range(len(beams) + 1, etag))
    ops.timeSeries("Linear", 1); ops.pattern("Plain", 1, 1)
    for n, (Fx, Fy, Fz) in loads.items():
        ops.load(n + 1, float(Fx), float(Fy), float(Fz), 0.0, 0.0, 0.0)
    ops.system("BandGeneral"); ops.numberer("RCM"); ops.constraints("Plain")
    ops.integrator("LoadControl", 1.0); ops.algorithm("Linear"); ops.analysis("Static")
    if ops.analyze(1) != 0:
        return None
    N = len(nodes); u = np.zeros((N, 3)); th = np.zeros((N, 3))
    for k in range(N):
        d = ops.nodeDisp(k + 1); u[k] = d[:3]; th[k] = d[3:6]
    Mb = len(beams)
    bef_g = np.zeros((Mb, 2, 6)); bef_l = np.zeros((Mb, 2, 6)); Rs = np.zeros((Mb, 3, 3))
    for bi, t in enumerate(beam_tags):
        fg = np.array(ops.eleResponse(t, "force")); fl = np.array(ops.eleResponse(t, "localForce"))
        bef_g[bi, 0] = fg[:6]; bef_g[bi, 1] = fg[6:]; bef_l[bi, 0] = fl[:6]; bef_l[bi, 1] = fl[6:]
        Rs[bi] = frames[t]
    Nax = np.zeros(len(trusses))
    for ti, t in enumerate(truss_tags):
        try:
            sig = ops.eleResponse(t, "material", "stress")[0]
        except Exception:
            sig = ops.eleResponse(t, "axialForce")[0] / A_t[ti]
        Nax[ti] = sig * A_t[ti]
    return u, th, bef_g, bef_l, Rs, Nax


def generate_one_het(fam, seed, tol=1e-3):
    """Returns (sample, meta) or None if the ORIGINAL generator rejects this seed (pairing preserved)."""
    mod = MODS[fam]
    if mod.generate_one(seed) is None:                       # original acceptance decides the seed
        return None
    rng = np.random.default_rng(seed)
    nodes, node_type, beams, trusses, supports, loads, E, G, sec, meta = mod._build_topology(rng)
    srng = np.random.default_rng([seed, SECTION_STREAM])
    for attempt in range(1, MAX_SECTION_ATTEMPTS + 1):
        S = draw_sections(fam, srng, nodes, beams, trusses, sec)
        trusses_h = [(i, j, float(a)) for (i, j, _a0), a in zip(trusses, S["A_t"])]
        out = solve_het(nodes, beams, trusses, S["A_t"], supports, loads, E, G, S["A_b"], S["I_b"])
        if out is None:
            continue
        u, th, bef_g, bef_l, Rs, Nax = out
        rel, dof_free = _nodal_residual(nodes, beams, trusses_h, supports, loads, bef_g, Nax)
        if np.isfinite(rel) and rel <= tol and np.abs(u).max() <= 10.0:
            break
    else:
        raise RuntimeError(f"{fam} seed {seed}: no admissible section draw in {MAX_SECTION_ATTEMPTS} attempts")
    pos = np.array(nodes, dtype=np.float32); Nn = pos.shape[0]
    nt = np.array(node_type, dtype=np.float32)
    x = np.concatenate([pos, nt[:, None]], axis=1).astype(np.float32)
    bc_mask = np.zeros(Nn, dtype=np.float32)
    for n in supports:
        bc_mask[n] = 1.0
    load_vec = np.zeros((Nn, 3), dtype=np.float32)
    for n, (Fx, Fy, Fz) in loads.items():
        load_vec[n] = [Fx, Fy, Fz]
    mi = (np.array([[t[0] for t in trusses], [t[1] for t in trusses]], dtype=np.int64)
          if trusses else np.zeros((2, 0), np.int64))
    mA = S["A_t"].astype(np.float32) if trusses else np.zeros(0, np.float32)
    bi = np.array([[b[0] for b in beams], [b[1] for b in beams]], dtype=np.int64)
    bL = np.array([np.linalg.norm(pos[b[1]] - pos[b[0]]) for b in beams], dtype=np.float32)
    q_basic = np.zeros((len(beams), 6), dtype=np.float32)
    for b in range(len(beams)):
        q_basic[b] = basic_from_local(np.concatenate([bef_l[b, 0], bef_l[b, 1]]), bL[b])
    allm = np.concatenate([mi, bi], axis=1)
    et = np.concatenate([np.full(mi.shape[1], 2), np.full(bi.shape[1], 1)]).astype(np.int64)
    ei = np.concatenate([allm, allm[::-1]], axis=1).astype(np.int64)
    edge_type = np.concatenate([et, et]).astype(np.int64)
    A_b32 = S["A_b"].astype(np.float32); I_b32 = S["I_b"].astype(np.float32)
    # node fields from the STORED (float32) member values, as y2_scale rebuild_inputs does
    sA = np.zeros(Nn); cA = np.zeros(Nn); sI = np.zeros(Nn); cI = np.zeros(Nn)
    for (i, j), a in zip(mi.T, mA):
        sA[[i, j]] += a; cA[[i, j]] += 1
    for (i, j), a, I in zip(bi.T, A_b32, I_b32):
        sA[[i, j]] += a; cA[[i, j]] += 1; sI[[i, j]] += I; cI[[i, j]] += 1
    matsec = np.zeros((Nn, 7), dtype=np.float32)
    matsec[:, 0] = E; matsec[:, 1] = NU
    matsec[:, 2] = sA / np.maximum(cA, 1)
    matsec[:, 3] = np.where(cI > 0, sI / np.maximum(cI, 1), sec["I_ch"])
    sample = {
        "pos": pos, "x": x, "y": u.astype(np.float32), "theta": th.astype(np.float32),
        "edge_index": ei, "edge_type": edge_type, "bc_mask": bc_mask,
        "bc_mask_dof": (~dof_free).astype(np.float32), "load_vec": load_vec, "material_section": matsec,
        "member_index": mi, "member_A": mA, "member_E": np.full(mi.shape[1], E, dtype=np.float32),
        "member_N": Nax.astype(np.float32),
        "beam_index": bi, "beam_basic": q_basic, "beam_L": bL,
        "beam_endpoint_forces": bef_g.astype(np.float32),
        "beam_endpoint_forces_local": bef_l.astype(np.float32), "beam_local_frame": Rs.astype(np.float32),
        "beam_A": A_b32, "beam_E": np.full(bi.shape[1], E, dtype=np.float32),
        "beam_G": np.full(bi.shape[1], G, dtype=np.float32),
        "beam_Iy": I_b32, "beam_Iz": I_b32.copy(), "beam_J": I_b32.copy(),
        "beam_role": np.array([ROLE_IDS[r] for r in S["broles"]], dtype=np.int64),
        "member_role": np.array([ROLE_IDS[r] for r in S["troles"]], dtype=np.int64),
    }
    meta = dict(seed=int(seed), section_attempts=attempt, rel_resid=float(rel), A_ch=float(sec["A_ch"]),
                I_ch=float(sec["I_ch"]), span=float(meta["span"]), E=float(E), s_r=S["s_r"],
                n_nodes_without_beam=int((cI == 0).sum()), umax=float(np.abs(u).max()))
    return sample, meta
