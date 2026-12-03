"""Shared helpers of work package T (EAAI v1.1): model table, code hashes, run records, NGO load-moment option,
validation-side model construction. New file; nothing existing is modified.

Model identifiers (spec section 2) -> existing training entry point and its fixed arguments:
  L  real_loadlin_L.py --arm LOADLIN                       GNNLoadLin (exactly load-linear)
  N  real_loadlin_L.py --arm LOADNL --ll_nonlin 1          nonlinear twin
  F  real_force_L.py --arm F0                              F0, loads as ordinary input (--loadaug 1 mixture)
  U  real_force_L.py --arm F0 --loadmix unit               F0 on single-node unit loads (halfdeck scale), superposed afterwards
  J  real_unitsuper_L.py --us_ckpt_every 0                 F0 through unit-response superposition, loss on the superposed case
  G  real_ngo_L.py --arm NGO (spline psi, r 64, a_hid 8, A mlp, direct)   [launched NGO configuration]
  S  real_pub_L.py --model SG --variant aligned --sg_hidden 900           StructGNN, aligned variant (loss B, AdamW, cosine)
Common: --train _het --d 256 --aug 3 --loadaug 1 (batch 16, AdamW wd 1e-4, clip 1.0, cosine: fixed inside the scripts).

NGO load-moment scaling (spec 3.6 group 6; option --g_moment, applied by an asserted-anchor patch of models_ngo_L.py):
  sqrt_rin (default = existing code): a = A(G) d_G / sqrt(r_in), d_G = sum_i psi_i f_i / s_F    ([NGF] 1/sqrt(D) normalisation)
  lumped  : d_G,b <- d_G,b / M_b with M_b = sum_{i in G} psi_b(x_i) (lumped nodal-quadrature mass of test function b), i.e. the
            diagonal-mass approximation of the L2-projection coefficients M^-1 d used by [NGO]; the /sqrt(r_in) is kept.
"""
import hashlib, json, os, socket, subprocess, sys, time, types

HERE = os.path.dirname(os.path.abspath(__file__))
Y2R = os.path.dirname(HERE)
EAAI = os.path.join(Y2R, "eaai_v1")
COMMON = ["--train", "_het", "--d", "256", "--aug", "3", "--loadaug", "1"]
NGO_ARGS = ["--ngo_r", "64", "--ngo_dt", "128", "--ngo_psi", "spline", "--ngo_ahid", "8", "--ngo_A", "mlp", "--ngo_out", "direct"]
MODELS = {
    "L": dict(script="real_loadlin_L.py", args=["--arm", "LOADLIN"], arm="LOADLIN", superpose=False),
    "N": dict(script="real_loadlin_L.py", args=["--arm", "LOADNL", "--ll_nonlin", "1"], arm="LOADNL", superpose=False),
    "F": dict(script="real_force_L.py", args=["--arm", "F0"], arm="F0", superpose=False),
    "U": dict(script="real_force_L.py", args=["--arm", "F0", "--loadmix", "unit"], arm="F0", superpose=True),
    "J": dict(script="real_unitsuper_L.py", args=["--us_ckpt_every", "0"], arm="UNITSUPER", superpose=True),
    "G": dict(script="real_ngo_L.py", args=["--arm", "NGO"] + NGO_ARGS, arm="NGO", superpose=False),
    "S": dict(script="real_pub_L.py", args=["--model", "SG", "--variant", "aligned", "--sg_hidden", "900"], arm="SG-aligned", superpose=False),
}
CODE_FILES = ("real_force_L.py", "real_loadlin_L.py", "real_unitsuper_L.py", "real_ngo_L.py", "real_pub_L.py", "models_L.py",
              "models_loadlin_L.py", "models_ngo_L.py", "baselines_L.py", "baselines_pub_L.py", "forcemethod_L.py",
              "unitsuper_core_L.py", "loadcases_L.py", "eaai_loads_L.py", "eaai_common_L.py", "eaai_train_L.py",
              "eaai_validate_L.py", "eaai_sg_L.py")

NGO_ANCHOR = "            dG = _scatter_sum(dn, batch, G, 1)                               # (C, G, r_in')  test moments\n"
NGO_PATCH = ("            if MOMENT_NORM == 'lumped' and self.psi_mode == 'spline':   # EAAI option: lumped-mass moments\n"
             "                _Mb = _scatter_sum(S['Psi_s'], batch, G, 0)             # (G, nb) sum_i psi_b(x_i)\n"
             "                dG = dG / _Mb.repeat_interleave(3, dim=-1).clamp(min=1e-6).unsqueeze(0)\n")


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""): h.update(blk)
    return h.hexdigest()


def code_hashes():
    return {f: sha256_file(os.path.join(HERE, f)) for f in CODE_FILES if os.path.exists(os.path.join(HERE, f))}


def install_ngo(moment_norm="sqrt_rin"):
    """Install a (possibly patched) models_ngo_L into sys.modules. sqrt_rin leaves the computation unchanged."""
    assert moment_norm in ("sqrt_rin", "lumped")
    sys.path.insert(0, HERE)
    p = os.path.join(HERE, "models_ngo_L.py"); src = open(p).read()
    assert src.count(NGO_ANCHOR) == 1, "anchor changed in models_ngo_L.py"
    src = src.replace(NGO_ANCHOR, NGO_ANCHOR + NGO_PATCH)
    mod = types.ModuleType("models_ngo_L"); mod.__file__ = p; mod.MOMENT_NORM = moment_norm
    sys.modules["models_ngo_L"] = mod
    exec(compile(src, p, "exec"), mod.__dict__)
    return mod


def build_model(model, g_moment="sqrt_rin", d=256):
    """Validation-side construction of the network of a model identifier (CPU, eval mode not set)."""
    sys.path.insert(0, HERE)
    import models_L as L
    if model in ("F", "U", "J"):
        return L.GNNForceL(d=d, global_mode="vnode")
    if model in ("L", "N"):
        import models_loadlin_L as LL
        return LL.GNNLoadLin(d=d, **(dict(nonlin=True, nl_norm="none") if model == "N" else {}))
    if model == "G":
        NG = install_ngo(g_moment)
        return NG.GNNGreenNGO(d=d, r=64, d_t=128, a_hid=8, psi="spline", A_mode="mlp", out="direct")
    if model == "S":
        import baselines_pub_L as PUB
        return PUB.StructGNNPub(hidden=900)
    raise ValueError(model)


def train_file_list_hash(root, train="_het", n_train=1500):
    import glob
    names = []
    for fam in ("vierendeel", "arch", "girder"):
        names += [f"sprint_x_{fam}{train}/truss_train/" + os.path.basename(f) for f in sorted(glob.glob(f"{root}/sprint_x_{fam}{train}/truss_train/*.npz"))[:n_train]]
    return hashlib.sha256("\n".join(names).encode()).hexdigest(), len(names)


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def git_free_env():
    return dict(host=socket.gethostname(), python=sys.version.split()[0], pid=os.getpid())


def update_record(path, attempt):
    """run_record.json: {'attempts': [...], 'status': last status}. Earlier (failed) attempts are never removed."""
    rec = json.load(open(path)) if os.path.exists(path) else dict(attempts=[])
    if rec["attempts"] and rec["attempts"][-1].get("attempt_id") == attempt.get("attempt_id"):
        rec["attempts"][-1] = attempt
    else:
        rec["attempts"].append(attempt)
    rec["status"] = attempt.get("status"); rec["last_update"] = now()
    tmp = path + ".tmp"; json.dump(rec, open(tmp, "w"), indent=1, default=str); os.replace(tmp, path)
    return rec


def gpu_name():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ""
