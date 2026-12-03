"""EAAI v2 shared helpers (new file; eaai_common_L is imported, NOT edited).

Model table, architectures, common arguments, NGO option, validation-side model construction: IDENTICAL to v1
(eaai_common_L.MODELS / COMMON / build_model / install_ngo are re-exported). New here:
  * the v2 switch set (V2_SWITCHES) with the v1 values and the ds2 profile values, resolve_switches();
  * code hashes over the v1 AND v2 files (the v2 path execs v1 wrappers and models);
  * paths: eaai_v2/ (checkpoints, results, logs, protocol, data).
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eaai_common_L as EC  # noqa: E402

Y2R = EC.Y2R
EAAI2 = os.path.join(Y2R, "eaai_v2")
MODELS, COMMON, NGO_ARGS = EC.MODELS, EC.COMMON, EC.NGO_ARGS
install_ngo, build_model, sha256_file, now, git_free_env, update_record, gpu_name = (
    EC.install_ngo, EC.build_model, EC.sha256_file, EC.now, EC.git_free_env, EC.update_record, EC.gpu_name)
DS2_ROOT = "/home/kewei/FEA_ds2"
V1_ROOT = "/home/kewei/FEA"
V1_DEV = os.path.join(Y2R, "pilot_L", "multiload")
V2_DEV = os.path.join(EAAI2, "data", "dev")

CODE_FILES = EC.CODE_FILES + ("real_force2_L.py", "eaai2_loads_L.py", "eaai2_common_L.py", "eaai2_train_L.py", "eaai2_validate_L.py",
                              "eaai2_evalcore_L.py", "eaai2_predict_L.py", "eaai2_metrics_L.py", "eaai2_build_dev_L.py", "ds2_loads_L.py",
                              "ds2_hl93eval_L.py", "eaai_loads_L.py", "abl14_models_L.py", "abl14m_models_L.py", "eaai2_abl_train_L.py")

# switch -> (v1 value, ds2-profile value). Every v1 value is real_force2_L's default.
V2_SWITCHES = {
    "util": ("code", "true"),
    "mag": ("family", "design"),
    "dead": ("none", "real"),
    "p_dead": (0.25, 0.25),
    "dead_supports": ("zero", "zero"),
    "unit_nodes": ("deck", "deck_dead"),
    "p_lines": (0.15, 0.15),
    "loss_members": ("all", "all"),
    "loss_nonmain_w": (0.1, 0.1),
    "loss_weight": ("v1", "v1"),
    "metric_members": ("all", "main"),
    "edit_pool": ("all", "main"),
    "edit_w": ("sqrt2", "sqrt2"),
    "aug_w": ("similarity", "similarity"),
}


def resolve_switches(A):
    """Profile defaults, then explicit options. Returns dict switch -> value."""
    k = 0 if A.profile == "v1" else 1
    return {s: (getattr(A, s) if getattr(A, s, None) is not None else v[k]) for s, v in V2_SWITCHES.items()}


def is_v1(sw):
    return all(sw[s] == v[0] for s, v in V2_SWITCHES.items())


def switch_argv(sw):
    out = []
    for s, v in sw.items(): out += [f"--{s}", str(v)]
    return out


def code_hashes():
    return {f: sha256_file(os.path.join(HERE, f)) for f in dict.fromkeys(CODE_FILES) if os.path.exists(os.path.join(HERE, f))}


def train_file_list_hash(root, train="_het", n_train=1500):
    return EC.train_file_list_hash(root, train, n_train)


SEALED_MARKERS = ("truss_test_final", "final_test", "final_cal", "eaai_final_", "/sealed/", "_final/", "test_final", "calib")


class SealedAccessError(RuntimeError):
    pass


def guard_v2(path, sealed=False):
    """Refuse any path that looks like a sealed final-test / calibration split (v1 or ds2) unless sealed=True."""
    p = os.path.abspath(str(path)) + "/"
    if not sealed and any(m in p for m in SEALED_MARKERS):
        raise SealedAccessError(f"refused (sealed / calibration split): {path}; only an explicit --sealed run may read it")
    return path
