"""EAAI v2 batch-3 training entry (new file; no existing file is edited). Runs the UNCHANGED code/eaai2_train_L.py with
in-process rebindings, as eaai2_abl_train_L.py / eaai2_gt_train_L.py do. Options of this wrapper (removed before eaai2_train_L
parses; everything else is passed through unchanged):

  --holdout FAM        leave-one-family-out (FAM = vierendeel | arch | girder): the training-file loop of real_force2_L skips
                       FAM (text anchor, asserted); the in-training test sets (end-of-training evaluation) keep all families.
                       data_record's train_file_list_sha256 / n_train_files cover the two training families only.
                       Steps: 2 x 1500 x (1 + aug 3) = 12,000 items -> 750 steps / epoch; set --epochs yourself
                       (113 epochs = 84,750 steps ~ standard 84,375; see pilot_L/code3/CODE3_BATCH3_NOTES.md).
  --tors_w W           torsion up-weighting in loss B (default 1 = off = unchanged code path). The smooth-L1 force term of
                       every beam torsion component T / s (s = s_F L_ref, the loss's own scaling; torsion is on T / s in both
                       --loss_weight v1 and util) is multiplied by W: loss = eaai2_loads_L.loss_b(...) (unchanged)
                       + (W - 1) x [sum over torsion entries of w_member x smoothL1(T_pred / s, T_FE / s)] / [same
                       denominator as loss_b's force term]. With W = 1 this is exactly loss B. Forces real_force2_L's V2LOSS
                       flag to True (anchor) so that loss_b is used also with --loss_members all --loss_weight v1, where it
                       equals the v1 expression.
  --sampler R3         R3 = 0.85 x R2 + 0.15 x 'single' (one downward nodal force on exactly one loadable deck node,
                       loadcases_L.Deck.loadable = deck level and uz free). Draw order per case on the existing per-structure
                       stream rs_l (default_rng([n_s, fam, 4243, seed])): u = rs.random(); u < --r3_p -> P = rs.uniform(prange),
                       node = loadable[rs.integers(n_loadable)], fz[node] = -kappa P; otherwise the UNCHANGED
                       eaai2_loads_L.draw_train with sampler R2 (which then draws its own rs.random() for 'lines').
                       prange = the run's magnitude range (ds2: (0.3, 1.3) x P_des), i.e. the per-node intensity of full /
                       patch and the per-axle-node load of 'axles'. kappa = 1 (--r3_mag node, default) or 0.5 n_loadable
                       (--r3_mag halfdeck, the U model's unit-load scale). R0 / R1 / R2 are untouched (this rebinding exists
                       only in this process; eaai2_train_L is called with --sampler R2 and the record is set to R3).
  --r3_p P             probability of the single-node kind in R3 (default 0.15)
  --r3_mag node|halfdeck
  --device cpu         SMOKE TESTS ONLY: the hard-coded dev = "cuda" of the training source becomes "cpu" (as eaai2_gt_train_L).

Records: <out>/b3_meta.json (options, code hashes); run_record.json attempts carry b3 = {...}; sampler "R3" for R3 runs.
Validation: code/eaai2_b3_validate_L.py --run <out> (training-family VAL for --holdout runs; otherwise = eaai2_validate_L).

  python code/eaai2_b3_train_L.py --model L --sampler R2 --profile ds2 --seed 0 --epochs 113 --lr 0.0003 --root /home/kewei/FEA_ds2 \
         --out eaai_v2/checkpoints/L_R2_e113_lr0.0003_lofoarch_s0 --tag _eaai --resume --holdout arch
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
argv = sys.argv[1:]
FAMS = ("vierendeel", "arch", "girder")


def _pop(name, typ, default):
    if name in argv:
        i = argv.index(name); v = typ(argv[i + 1]); del argv[i:i + 2]; return v
    return default


HOLDOUT = _pop("--holdout", str, "")
TORS_W = _pop("--tors_w", float, 1.0)
R3_P = _pop("--r3_p", float, 0.15)
R3_MAG = _pop("--r3_mag", str, "node")
DEVICE = _pop("--device", str, "cuda")
assert DEVICE in ("cuda", "cpu") and R3_MAG in ("node", "halfdeck") and 0.0 < R3_P < 1.0 and TORS_W > 0
assert HOLDOUT in ("",) + FAMS, f"--holdout must be one of {FAMS}"
MODEL = argv[argv.index("--model") + 1] if "--model" in argv else None
assert MODEL in ("L", "N", "F"), "eaai2_b3_train_L wraps the direct-route models L, N, F only"
R3 = False
if "--sampler" in argv:
    i = argv.index("--sampler")
    if argv[i + 1] == "R3": R3 = True; argv[i + 1] = "R2"

import eaai2_common_L as EC  # noqa: E402
import eaai2_loads_L as V2  # noqa: E402
import eaai2_train_L as ET  # noqa: E402

# ------------------------------------------------------------------ source anchors of real_force2_L.py
A_TRAINLOOP = '    for f in sorted(glob.glob(f"{a.root}/sprint_x_{fam}{a.train}/truss_train/*.npz"))[:a.n_train]:\n'
A_V2LOSS = 'V2LOSS = a.loss_members != "all" or a.loss_weight != "v1"\n'
_tf = ET.Ctx.tf_force


def _tf_b3(self, src):
    out = _tf(self, src)
    if HOLDOUT:
        assert out.count(A_TRAINLOOP) == 1, "anchor changed in real_force2_L.py (training-file loop)"
        out = out.replace(A_TRAINLOOP, A_TRAINLOOP.replace("for f in sorted(", f"for f in [] if fam == {HOLDOUT!r} else sorted("))
    if TORS_W != 1.0:
        assert out.count(A_V2LOSS) == 1, "anchor changed in real_force2_L.py (V2LOSS)"
        out = out.replace(A_V2LOSS, "V2LOSS = True                     # batch 3: --tors_w (loss_b + torsion term)\n")
    if DEVICE == "cpu":                                                 # smoke tests only
        assert out.count('dev = "cuda"') == 1
        out = out.replace('dev = "cuda"', 'dev = "cpu"')
    return out


ET.Ctx.tf_force = _tf_b3

# ------------------------------------------------------------------ torsion weight and R3 sampler (eaai2_b3_lib_L)
import eaai2_b3_lib_L as B3L  # noqa: E402
if TORS_W != 1.0: V2.loss_b = B3L.make_loss_b_tors(V2.loss_b, TORS_W)
if R3: V2.draw_train = B3L.make_draw_train_r3(V2.draw_train, V2.prange, R3_P, R3_MAG)

# ------------------------------------------------------------------ records
if HOLDOUT:
    _flh = EC.train_file_list_hash

    def train_file_list_hash(root, train="_het", n_train=1500):
        import glob, hashlib
        names = []
        for fam in FAMS:
            if fam == HOLDOUT: continue
            names += [f"sprint_x_{fam}{train}/truss_train/" + os.path.basename(f) for f in sorted(glob.glob(f"{root}/sprint_x_{fam}{train}/truss_train/*.npz"))[:n_train]]
        return hashlib.sha256("\n".join(names).encode()).hexdigest(), len(names)
    EC.train_file_list_hash = train_file_list_hash

CODE = ("eaai2_b3_train_L.py", "eaai2_b3_lib_L.py", "eaai2_train_L.py", "real_force2_L.py", "eaai2_loads_L.py")
B3 = dict(holdout=HOLDOUT or None, train_families=[f for f in FAMS if f != HOLDOUT], tors_w=TORS_W, sampler="R3" if R3 else None,
          r3_p=R3_P if R3 else None, r3_mag=R3_MAG if R3 else None, device=DEVICE,
          code_sha256={f: EC.sha256_file(os.path.join(HERE, f)) for f in CODE})
_upd = EC.update_record


def _update_record(path, attempt):
    attempt.update(b3=B3)
    if R3: attempt.update(sampler="R3")
    return _upd(path, attempt)


EC.update_record = _update_record
out = argv[argv.index("--out") + 1]; os.makedirs(out, exist_ok=True)
json.dump(dict(B3, model=MODEL, entry="code/eaai2_train_L.py (in-process rebinding)", argv=argv,
               r3_definition=("u = rs.random() < r3_p -> P ~ U(prange), node ~ U(loadable deck nodes), fz[node] = -kappa P; else R2" if R3 else None),
               tors_definition=("loss_b + (W-1) x torsion smooth-L1 on T/s, same denominator" if TORS_W != 1.0 else None)),
          open(os.path.join(out, "b3_meta.json"), "w"), indent=1)
sys.argv = [os.path.join(HERE, "eaai2_train_L.py")] + argv
ET.main()
