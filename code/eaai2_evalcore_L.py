"""EAAI v2 shared evaluation core (new file; eaai_evalcore_L.py is NOT edited; same structure).

* init(util, device): executes the helper prefix of code/real_force2_L.py (text up to 't0 = time.time(); train') with
  --util code|true, so load / fe / util / collate are the v2 pipeline's own functions (with --util code and v1 files they are
  byte-for-byte v1's: the v2 additions are attribute-only or behind the switch).
* Predictor: route 'direct' (one batched forward over the cases) for L, N, F, G, S; 'super' for U, J: unit responses at
  eaai2_loads_L.eval_unit_nodes(...) = the v1 loadable deck nodes (same order) + every further node that carries load in
  some case (ds2 dead load on rib / top-chord nodes), then q = sum_j (-f_j) q(-e_j) in float64. For v1 data the node set is
  exactly v1's.
* Masks: gn(uP, uF, mask): with mask None identical to v1; with a 0/1 mask the non-member columns are zeroed in BOTH arrays,
  i.e. the governing set, the normaliser and the error are restricted to the masked members (main members).
* Sealing: every data path passes eaai2_common_L.guard_v2 (refuses final-test / calibration splits unless sealed=True).
* RunRecord: eaai_v2/logs/runs/<script>_<utc>.json (code SHA-256, command, data files + hashes, status).
"""
import datetime, hashlib, json, os, sys, time, traceback, types
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); Y2R = os.path.dirname(HERE); sys.path.insert(0, HERE)
import eaai2_common_L as EC  # noqa: E402
import eaai_common_L as EC1  # noqa: E402

RF = None
torch = L = BL = FM = util = collate = load_npz = fe = FY = None
DEFAULT_FEA = "/home/kewei/FEA"


def init(util_mode="code", device="cpu", threads=4):
    """Exec real_force2_L's prefix once (module globals torch, util, collate, load_npz, fe, ...)."""
    global RF, torch, L, BL, FM, util, collate, load_npz, fe, FY
    if RF is not None:
        assert RF["a"].util == util_mode, "eaai2_evalcore_L already initialised with another --util"
        return RF
    if device == "cpu": os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    src = open(f"{HERE}/real_force2_L.py").read().split("\n")
    defs = "\n".join(src[:next(i for i, l in enumerate(src) if l.startswith("t0 = time.time(); train"))])
    assert defs.count('dev = "cuda"') == 1; defs = defs.replace('dev = "cuda"', f'dev = "{device}"')
    argv = sys.argv; sys.argv = ["real_force2_L.py", "--out", "/tmp", "--arm", "F0", "--train", "_het", "--d", "256", "--util", util_mode]
    g = {"__file__": f"{HERE}/real_force2_L.py", "__name__": "rfl2"}; exec(compile(defs, f"{HERE}/real_force2_L.py", "exec"), g); sys.argv = argv
    RF = g; torch, L, BL, FM, util, collate, load_npz, fe, FY = (g[k] for k in ("torch", "L", "BL", "FM", "util", "collate", "load", "fe", "FY"))
    torch.set_num_threads(threads)
    return RF


def guard(path, sealed=False):
    return EC.guard_v2(path, sealed)


def resolve_file(f, root, sealed=False):
    if root and f.startswith(DEFAULT_FEA + "/") and os.path.normpath(root) != DEFAULT_FEA:
        f = os.path.join(root, f[len(DEFAULT_FEA) + 1:])
    elif root and not os.path.isabs(f):
        f = os.path.join(root, f)
    guard(os.path.realpath(f), sealed); return guard(f, sealed)


def sha256_file(p):
    return EC.sha256_file(p)


import re as _re  # noqa: E402
_PK = _re.compile(r"(?:^|_)(homog|het)_([A-Za-z0-9]+)\.pkl$")
_NP = _re.compile(r"sprint_x_([A-Za-z0-9]+?)(_het)?/")


def set_fam(G, pkl_path):
    """Identical to eaai_evalcore_L.set_fam."""
    if "set" in G and "fam" in G: return str(G["set"]), str(G["fam"])
    m = _PK.search(os.path.basename(pkl_path))
    if m: return m.group(1), m.group(2)
    m = _NP.search(G["file"])
    if m: return ("het" if m.group(2) else "homog"), m.group(1)
    return "unknown", "unknown"


def ghash(f):
    """Identical to eaai_evalcore_L.ghash (md5 of rounded pos + beam_index)."""
    z = np.load(f); return hashlib.md5(np.round(z["pos"], 5).tobytes() + z["beam_index"].tobytes()).hexdigest()


def edited(b, e, edit_w="sqrt2"):
    """v1 edit (beam e: I_y, I_z, J x 2, A kept) + the W convention of eaai2_loads_L.edit_w (only if the file has W)."""
    import eaai2_loads_L as V2
    be = types.SimpleNamespace(**vars(b))
    for k in ("beam_Iy", "beam_Iz", "beam_J"):
        v = getattr(b, k).clone(); v[e] *= 2.0; setattr(be, k, v)
    V2.edit_w(b, be, e, types.SimpleNamespace(edit_w=edit_w))
    return be


def deck(b):
    import loadcases_L as LC
    return LC.Deck(b.pos.numpy(), b.bc_mask_dof.numpy())


def gn(uP, uF, mask=None):
    """Normalised governing error (v1 eaai_validate_L.gn); mask (0/1, util order) restricts to the masked members."""
    if mask is not None: uP, uF = uP * mask, uF * mask
    M = uF.max(); gov = uF >= 0.5 * M; return float((uP - uF).abs()[gov].max() / M)


def util_batch(s, tN, qb):
    """real_force2_L.util for C cases at once: tN (C, Mt), qb (C, Mb, 6) -> (C, Mb + Mt). Same element-wise operations as
    util (identical values; checked in eaai2_checks_L / regression)."""
    A, Iy, Iz = s.beam_A, s.beam_Iy, s.beam_Iz
    if RF["UTIL_TRUE"] and getattr(s, "beam_Wy", None) is not None: Sy, Sz = s.beam_Wy, s.beam_Wz
    else: Sy, Sz = Iy / (0.5 * torch.sqrt(12 * Iy / A)), Iz / (0.5 * torch.sqrt(12 * Iz / A))
    q = qb.abs()
    ub = q[..., 0] / (FY * A) + torch.maximum(q[..., 2] / (FY * Sy) + q[..., 4] / (FY * Sz), q[..., 3] / (FY * Sy) + q[..., 5] / (FY * Sz))
    return torch.cat([ub, tN.abs() / (FY * s.member_A)], -1)


def gn_batch(uP, uF, mask=None):
    """gn per row (C, n) -> (C,) float64 numpy; identical to gn row by row."""
    if mask is not None: uP, uF = uP * mask, uF * mask
    M = uF.max(1, keepdim=True).values; gov = uF >= 0.5 * M
    return (torch.where(gov, (uP - uF).abs(), torch.full_like(uF, -1.0)).max(1).values / M[:, 0]).numpy()


def mcorr_du(b, s, fac):
    """Conservative own-span correction of transverse beams (ds2_check_L rule): + max over [i, mid, j] of |sum_c fac_c Mcorr_c|
    / (fy W_y) added to the beam utilisation; zero elsewhere. Returns (Mb + Mt,) float64 torch or None."""
    if getattr(b, "Mcorr", None) is None or not any(fac): return None
    dM = np.abs(np.einsum("c,ecs->es", np.asarray(fac, float), b.Mcorr[:, :4, :])).max(1)
    W = s.beam_Wy if (RF["UTIL_TRUE"] and getattr(s, "beam_Wy", None) is not None) else s.beam_Iy / (0.5 * torch.sqrt(12 * s.beam_Iy / s.beam_A))
    du = torch.zeros(s.beam_index.shape[1] + s.member_index.shape[1], dtype=torch.float64)
    du[:s.beam_index.shape[1]] = torch.tensor(dM) / (FY * W.double())
    return du * b.trans


class Predictor:
    def __init__(self, kind, ckpt, route=None, device="cpu", g_moment="sqrt_rin", model=None):
        self.kind = kind; self.route = route or ("super" if EC.MODELS[kind]["superpose"] else "direct"); self.device = device
        if device != "cpu": RF["dev"] = device
        if model is None:
            model = EC.build_model(kind, g_moment); model.load_state_dict(torch.load(ckpt, map_location="cpu"))
        self.m = model.to(device).eval()

    def forward(self, s, Fz):
        items = []
        for fz in Fz:
            c = types.SimpleNamespace(**vars(s)); X = np.zeros((len(fz), 3)); X[:, 2] = fz; c.load_vec = torch.tensor(X); items.append(c)
        with torch.no_grad():
            o = self.m.forward_all(collate(items))
        C, mt, mb = len(items), s.member_index.shape[1], s.beam_index.shape[1]
        return o["truss"].double().cpu().reshape(C, mt), o["beam"].double().cpu().reshape(C, mb, 6)

    def predict(self, s, Fz, ld=None):
        if self.route == "direct": return self.forward(s, Fz)
        U = np.zeros((len(ld), s.pos.shape[0])); U[np.arange(len(ld)), ld] = -1.0
        H = self.forward(s, U); Fz = np.asarray(Fz, dtype=np.float64)
        assert np.abs(np.delete(Fz, ld, axis=1)).max(initial=0) == 0 and Fz.max() <= 0
        c = torch.tensor(-Fz[:, ld])
        return c @ H[0], torch.einsum("ck,kbj->cbj", c, H[1])


class RunRecord:
    def __init__(self, script, args, data_files=()):
        self.t0 = time.time()
        self.rec = dict(script=os.path.basename(script), cmdline=" ".join([sys.executable] + sys.argv), args=vars(args) if hasattr(args, "__dict__") else args,
                        code_sha256=EC.code_hashes(), data_files={}, data_manifest_sha256=None,
                        start=datetime.datetime.now(datetime.timezone.utc).isoformat(), end=None, status="running", host=os.uname().nodename)
        self.set_data(data_files)
        d = os.path.join(EC.EAAI2, "logs", "runs"); os.makedirs(d, exist_ok=True)
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%f")
        self.path = os.path.join(d, f"{os.path.splitext(os.path.basename(script))[0]}_{stamp}.json"); self.write()

    def set_data(self, files):
        for f in files: self.rec["data_files"][f] = sha256_file(f)
        if self.rec["data_files"]:
            self.rec["data_manifest_sha256"] = hashlib.sha256(json.dumps(sorted(self.rec["data_files"].items())).encode()).hexdigest()

    def write(self):
        json.dump(self.rec, open(self.path, "w"), indent=1, default=str)

    def finish(self, status="completed", **kw):
        self.rec.update(kw); self.rec["status"] = status; self.rec["end"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        self.rec["wall_s"] = time.time() - self.t0; self.write()


def run_guarded(rr, fn):
    try:
        out = fn(); rr.finish("completed"); return out
    except BaseException as ex:
        rr.finish("failed", error=repr(ex), traceback=traceback.format_exc()); raise
