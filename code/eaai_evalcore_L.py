"""EAAI v1, work package E: shared evaluation core (new file; nothing existing is modified).

* Executes the helper prefix of code/real_force_L.py exactly as code/eval_multiload_*_L.py do (text up to the anchor
  line 't0 = time.time(); train', 'dev = "cuda"' -> 'dev = "cpu"'), so load / fe / util / collate / label_loss are the
  evaluation's own functions.
* Model registry (spec v1.1 sec. 2): kind -> (builder, default route).
      L  GNNLoadLin                         direct      (code/eval_multiload_loadlin_L.py)
      N  GNNLoadLin(nonlin=True)            direct      (code/eval_multiload_loadlin_L.py --nonlin 1)
      F  GNNForceL d256 vnode               direct      (code/eval_multiload_L.py)
      U  GNNForceL d256 vnode               super       (code/eval_multiload_super_L.py)
      J  GNNForceL d256 vnode (plain dict)  super       (code/eval_multiload_super_L.py)
      G  GNNGreenNGO                        direct      (code/eval_multiload_ngo_L.py; launched config r64 spline a_hid8)
      S  StructGNN                          EXTENSION POINT (package T): register_model("S", builder, route)
  route 'super' = q(f) = sum_j (-f_j) q(-e_j) over the loadable deck nodes (eval_multiload_super_L.unit_responses /
  superpose, identical code), 'direct' = one batched forward_all over the cases.
* Sealing: every data path goes through guard() = eaai_seal_L.guard_path (package D's helper), which raises unless
  eaai_v1/protocol/FREEZE.json exists when the path lies under eaai_v1/data/sealed/.
* Run records (spec sec. 1): RunRecord writes eaai_v1/logs/runs/<script>_<utc>.json with code SHA-256, command line,
  data-manifest hash, seeds, start / end time and status (completed / failed); failed runs keep their record.
"""
import hashlib, json, os, re, sys, time, types, datetime, traceback
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); Y2R = os.path.dirname(HERE)
sys.path.insert(0, HERE)
EAAI = os.path.join(Y2R, "eaai_v1")
DEFAULT_FEA = "/home/kewei/FEA"           # the root recorded inside the existing pickles (G['file']); remapped by --root

_src = open(f"{HERE}/real_force_L.py").read().split("\n")
_anchor = next(i for i, l in enumerate(_src) if l.startswith("t0 = time.time(); train"))
_defs = "\n".join(_src[:_anchor])
assert _defs.count('dev = "cuda"') == 1, "anchor changed in real_force_L.py"
_defs = _defs.replace('dev = "cuda"', 'dev = "cpu"')
_argv = sys.argv; sys.argv = ["real_force_L.py", "--out", "/tmp", "--arm", "F0", "--train", "_het", "--d", "256"]
RF = {"__file__": f"{HERE}/real_force_L.py", "__name__": "rfl"}; exec(compile(_defs, f"{HERE}/real_force_L.py", "exec"), RF)
sys.argv = _argv
torch, L, BL, FM, util, collate, load_npz, fe, FY = (RF[k] for k in ("torch", "L", "BL", "FM", "util", "collate", "load", "fe", "FY"))
import loadcases_L as LC  # noqa: E402
import eaai_seal_L as SEAL  # noqa: E402


# ------------------------------------------------------------------ sealing / paths
def guard(path):
    """eaai_seal_L.guard_path: raises SealedAccessError for sealed paths unless FREEZE.json exists."""
    return SEAL.guard_path(path)


def resolve_file(f, root):
    """Structure file recorded in a data pickle -> path under --root (pickles store absolute paths under DEFAULT_FEA)."""
    if root and f.startswith(DEFAULT_FEA + "/") and os.path.normpath(root) != DEFAULT_FEA:
        f = os.path.join(root, f[len(DEFAULT_FEA) + 1:])
    elif root and not os.path.isabs(f):
        f = os.path.join(root, f)
    return guard(f)


def sha256_file(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""): h.update(b)
    return h.hexdigest()


def ghash(f):
    """Base-geometry id, identical to code/diag8_newmodels_compute_L.ghash (homog / het pairs share it)."""
    z = np.load(f); return hashlib.md5(np.round(z["pos"], 5).tobytes() + z["beam_index"].tobytes()).hexdigest()


_PK = re.compile(r"(?:^|_)(homog|het)_([A-Za-z0-9]+)\.pkl$")
_NP = re.compile(r"sprint_x_([A-Za-z0-9]+?)(_het)?/")


def set_fam(G, pkl_path):
    """(set, family) of a structure record: explicit fields G['set'] / G['fam'] if present (sealed / external data),
    else the pickle name '*_{homog|het}_{fam}.pkl', else the structure path 'sprint_x_{fam}[_het]/'. Families are
    never assumed; unknown -> 'unknown'."""
    if "set" in G and "fam" in G: return str(G["set"]), str(G["fam"])
    m = _PK.search(os.path.basename(pkl_path))
    if m: return m.group(1), m.group(2)
    m = _NP.search(G["file"])
    if m: return ("het" if m.group(2) else "homog"), m.group(1)
    return "unknown", "unknown"


# ------------------------------------------------------------------ structures
def edited(b, e):
    """Identical to eval_multiload_*_L.edited: one beam I_y, I_z, J x 2."""
    be = types.SimpleNamespace(**vars(b))
    for k in ("beam_Iy", "beam_Iz", "beam_J"):
        v = getattr(b, k).clone(); v[e] *= 2.0; setattr(be, k, v)
    return be


def loadable(b):
    return np.flatnonzero(LC.Deck(b.pos.numpy(), b.bc_mask_dof.numpy()).loadable)


def gn(uP, uF):
    """Normalised governing error, identical to eval_multiload_*_L.gn."""
    M = uF.max(); gov = uF >= 0.5 * M; return float((uP - uF).abs()[gov].max() / M)


# ------------------------------------------------------------------ models
NGO_CFG = dict(r=64, d_t=128, a_hid=8, psi="spline", A_mode="mlp", out="direct")   # launched config (pilot_L/NGO_NOTES.md sec. 5)


def _build_L(sd, o):
    import models_loadlin_L as LL; assert "lift.weight" in sd and "nl_bias" not in sd, "not a linear GNNLoadLin checkpoint"
    return LL.GNNLoadLin(d=o.get("d", 256))


def _build_N(sd, o):
    import models_loadlin_L as LL; assert "nl_bias" in sd, "not a nonlinear-twin checkpoint"
    return LL.GNNLoadLin(d=o.get("d", 256), nonlin=True, nl_norm=o.get("nl_norm", "none"))


def _build_F(sd, o):
    assert "lift.weight" not in sd and not any(k.startswith("phi_t") for k in sd), "not a GNNForceL checkpoint"
    return L.GNNForceL(d=o.get("d", 256), global_mode="vnode")


def _build_G(sd, o):
    import models_ngo_L as NG
    cfg = dict(NGO_CFG); cfg.update({k: v for k, v in o.items() if k in NGO_CFG})
    return NG.GNNGreenNGO(d=o.get("d", 256), **cfg)


def _build_S(sd, o):
    # ====================== EXTENSION POINT (package T) ======================
    # StructGNN baseline loader. Package T should call
    #     eaai_evalcore_L.register_model("S", builder(state_dict, opts) -> nn.Module with .forward_all(collate(items))
    #                                         returning {"truss": (sum Mt,), "beam": (sum Mb, 6)}, route="direct")
    # from its own module, or supply such a module and import it here. Until then 'S' is refused.
    raise NotImplementedError("model kind S (StructGNN) has no loader yet: package T must register one "
                              "(eaai_evalcore_L.register_model)")


MODELS = {"L": (_build_L, "direct"), "N": (_build_N, "direct"), "F": (_build_F, "direct"),
          "U": (_build_F, "super"), "J": (_build_F, "super"), "G": (_build_G, "direct"), "S": (_build_S, "direct")}


def register_model(kind, builder, route):
    assert route in ("direct", "super"); MODELS[kind] = (builder, route)


def load_model(kind, ckpt, opts=None, device="cpu"):
    opts = opts or {}; sd = torch.load(ckpt, map_location="cpu")
    m = MODELS[kind][0](sd, opts); m.load_state_dict(sd); m.eval(); m.to(device)
    return m


class Predictor:
    """Wraps a model and a route. predict(s, Fz) -> (tN (C, Mt), qb (C, Mb, 6)) float64 torch tensors."""

    def __init__(self, kind, ckpt, opts=None, route=None, device="cpu"):
        self.kind, self.ckpt = kind, ckpt; self.route = route or MODELS[kind][1]; self.device = device
        if device != "cpu":
            RF["dev"] = device                                          # collate() reads the module-level dev
        self.m = load_model(kind, ckpt, opts, device)

    def forward(self, s, Fz):
        """eval_multiload_super_L.forward: one batched forward_all for every row of Fz."""
        items = []
        for fz in Fz:
            c = types.SimpleNamespace(**vars(s)); X = np.zeros((len(fz), 3)); X[:, 2] = fz; c.load_vec = torch.tensor(X); items.append(c)
        with torch.no_grad():
            o = self.m.forward_all(collate(items))
        C, mt, mb = len(items), s.member_index.shape[1], s.beam_index.shape[1]
        return o["truss"].double().cpu().reshape(C, mt), o["beam"].double().cpu().reshape(C, mb, 6)

    def unit_responses(self, s, ld):
        U = np.zeros((len(ld), s.pos.shape[0])); U[np.arange(len(ld)), ld] = -1.0
        return self.forward(s, U)

    @staticmethod
    def superpose(H, ld, Fz):
        Fz = np.asarray(Fz, dtype=np.float64); off = np.delete(Fz, ld, axis=1)
        assert np.abs(off).max(initial=0) == 0 and Fz.max() <= 0, "loads must be downward and on loadable deck nodes only"
        c = torch.tensor(-Fz[:, ld])
        return c @ H[0], torch.einsum("ck,kbj->cbj", c, H[1])

    def predict(self, s, Fz, ld=None, H=None):
        if self.route == "direct":
            return self.forward(s, Fz)
        if H is None: H = self.unit_responses(s, ld)
        return self.superpose(H, ld, Fz)


# ------------------------------------------------------------------ run records
CODE_FILES_BASE = ("eaai_evalcore_L.py", "eaai_seal_L.py", "real_force_L.py", "models_L.py", "models_loadlin_L.py",
                   "models_ngo_L.py", "loadcases_L.py", "baselines_L.py")


class RunRecord:
    def __init__(self, script, args, data_files=(), seeds=None, extra_code=()):
        self.path = None; self.t0 = time.time()
        files = (os.path.basename(script),) + CODE_FILES_BASE + tuple(extra_code)
        self.rec = dict(script=os.path.basename(script), cmdline=" ".join([sys.executable] + sys.argv), args=vars(args) if hasattr(args, "__dict__") else args,
                        code_sha256={f: sha256_file(os.path.join(HERE, f)) for f in dict.fromkeys(files) if os.path.exists(os.path.join(HERE, f))},
                        data_files={}, data_manifest_sha256=None, seeds=seeds or {}, optimisation_steps=None,
                        start=datetime.datetime.now(datetime.timezone.utc).isoformat(), end=None, status="running", host=os.uname().nodename)
        self.set_data(data_files)
        d = os.path.join(EAAI, "logs", "runs"); os.makedirs(d, exist_ok=True)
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
    """Run fn(); on exception mark the record failed (with traceback) and re-raise."""
    try:
        out = fn(); rr.finish("completed"); return out
    except BaseException as ex:
        rr.finish("failed", error=repr(ex), traceback=traceback.format_exc()); raise


def data_files(specs):
    """--data entries (files, directories -> sorted *.pkl, or globs) -> sorted list, each passed through guard()."""
    import glob
    out = []
    for s in specs:
        guard(s)
        if os.path.isdir(s): out += sorted(glob.glob(os.path.join(s, "*.pkl")))
        elif any(ch in s for ch in "*?["): out += sorted(glob.glob(s))
        else: out.append(s)
    for f in out: guard(f)
    assert out, f"no data files in {specs}"
    return out
