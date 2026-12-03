"""EAAI v2 'loads per frame' training entry (new file, 2026-12-03; eaai2_train_L.py and real_force2_L.py are NOT edited).

Controlled mechanism experiment: at an UNCHANGED number of labelled items per epoch (3 families x 1500 x (1 + aug) = 18,000 with
the default options) and an unchanged training budget (same steps per epoch, epochs, schedule, batch order generator), every
distinct frame (structure + section assignment) carries K different load cases from the training sampler (R2), each with its own
FE solution, and the number of distinct frames is divided by K.

  --loads_per_frame K   (default 1 = eaai2_train_L.py unchanged: no source patch, no option change; same data hash)
  --lpf_distinct iid|redraw   (K > 1 only; default iid)
        iid    = the K loads of a frame are K consecutive draws of the frame's unchanged sampler stream (exactly the sampler R2;
                 the deterministic kinds 'orig' (stored load) and 'dead' (own dead load alone) can occur twice in one frame)
        redraw = a draw whose load vector (or 'orig') already occurs in the same frame is redrawn from the same stream (all K loads
                 distinct; slightly lowers the share of 'orig' / 'dead' versus the sampler)

How "fewer frames" is made (K > 1), two textual changes of the training source, applied only for K > 1:
  1. base geometries: only every K-th file of the sorted per-family training list ([:n_train][::K]); the --aug section copies of
     each kept base are made exactly as before (1 + aug frames per base geometry);
  2. load cases: the existing switch --loadaug of real_force2_L (one factorisation per frame, K back-substitutions) is set to K
     instead of 1 (COMMON '--loadaug 1').
Consequences (checked by the smoke test, see data_record.json / lpf_record.json):
  * items = 3 x (n_train / K) x (1 + aug) x K = unchanged; frames = 1/K of the K = 1 frames;
  * the frames of the K run are an EXACT SUBSET of the K = 1 frames: the section-copy generator is
    default_rng(len(train) + 77777 seed), and len(train) when base g is appended is 4 g + 1 in both runs (4 K items per base,
    K times fewer bases), so a kept base gets the same section copies as in the K = 1 run;
  * the load stream of a frame is the K = 1 stream of its structure (default_rng([n_s, fam, 4243, load_seed])); frame r of a base
    takes draws r K + 1 .. r K + K (the K = 1 run took draw r + 1), so loads are not nested across K;
  * FE labels: computed on the fly exactly as in the K = 1 path (scipy splu of the frame's stiffness, one solve per load case;
    'orig' keeps the stored load and the frame's stored / resample_fe labels).
n_train must be divisible by K (1500: K in 1, 2, 3, 4, 5, ...).

Everything else is eaai2_train_L.py (imported; its Ctx / script_argv / reference_hash are wrapped in this process only):
  python code/eaai2_train_mlpf_L.py --loads_per_frame 2 --model L --sampler R2 --profile ds2 --epochs 150 --lr 0.0003 \
         --root /home/kewei/FEA_ds2 --tag _eaai --resume --seed 0 --out eaai_v2/checkpoints_x/L_R2_e150_lr0.0003_lpf2_s0
--hashcheck (CPU) with K = 1 is eaai2_train_L's regression check; with K > 1 it stops after the data (no reference comparison;
reference_sha256 = null) and is used for the frame / load statistics.
Extra record: <out>/lpf_record.json (frames, items per frame, distinct loads per frame, kinds), also in run_record.json.
"""
import argparse, hashlib, json, os, sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eaai2_train_L as T  # noqa: E402
import eaai2_common_L as EC  # noqa: E402

GLOB_LINE = '    for f in sorted(glob.glob(f"{a.root}/sprint_x_{fam}{a.train}/truss_train/*.npz"))[:a.n_train]:\n'
MIX_LINE = "                            fz, meta = V2.draw_train(dk, rs_l, b, fam, a)\n"
LPF = dict(K=1, distinct="iid")


def _sig(fz):
    import numpy as np
    return "orig" if fz is None else hashlib.sha256(np.ascontiguousarray(np.asarray(fz, dtype=np.float64)).tobytes()).hexdigest()


class Ctx(T.Ctx):
    def __init__(self, A, out, rec_path, attempt):
        super().__init__(A, out, rec_path, attempt)
        self.K, self.distinct = LPF["K"], LPF["distinct"]; self._seen = {}; self.n_redraw = 0
        attempt.update(loads_per_frame=self.K, lpf_distinct=self.distinct if self.K > 1 else None,
                       lpf_entry_sha256=EC.sha256_file(os.path.abspath(__file__)))
        EC.update_record(rec_path, attempt)

    def tf_force(self, src):
        src = super().tf_force(src)
        if self.K == 1: return src                                       # K = 1: source exactly as eaai2_train_L
        for x in (GLOB_LINE, MIX_LINE): assert src.count(x) == 1, ("anchor changed in real_force2_L.py", x)
        src = src.replace(GLOB_LINE, GLOB_LINE.replace("[:a.n_train]:", "[:a.n_train][::_EA.K]:"))
        if self.distinct == "redraw":
            src = src.replace(MIX_LINE, MIX_LINE.replace("V2.draw_train(dk, rs_l, b, fam, a)", "_EA.draw_lpf(V2, dk, rs_l, b, fam, a, it)"))
        return src

    def draw_lpf(self, V2, dk, rs, b, fam, a, it):
        """Draw from the unchanged sampler; redraw (same stream) while the load already occurs in this frame."""
        seen = self._seen.setdefault(id(it), (it, set()))[1]             # it kept referenced: id not reused
        for _ in range(200):
            fz, meta = V2.draw_train(dk, rs, b, fam, a); s = _sig(fz)
            if s not in seen: seen.add(s); return fz, meta
            self.n_redraw += 1
        raise RuntimeError("lpf redraw: no distinct load after 200 draws")

    def after_data(self, g):
        train, a = g["train"], g["a"]
        frames = {}
        for it in train:                                                  # a frame's K items share the section tensors (vars copy)
            frames.setdefault((id(it.beam_Iy), id(it.member_A), id(it.pos)), []).append(it)
        nper = Counter(len(v) for v in frames.values())
        ndist = Counter(len({_sig(None) if getattr(i, "load_kind", "") == "orig" else
                             hashlib.sha256(i.load_vec.detach().cpu().numpy().tobytes()).hexdigest() for i in v}) for v in frames.values())
        bases = {id(it.pos) for it in train}
        rec = dict(loads_per_frame=self.K, lpf_distinct=self.distinct if self.K > 1 else None, n_items=len(train), n_frames=len(frames),
                   n_base_geometries=len(bases), items_per_frame_hist={str(k): v for k, v in sorted(nper.items())},
                   distinct_loads_per_frame_hist={str(k): v for k, v in sorted(ndist.items())},
                   n_distinct_labelled_cases=int(sum(k * v for k, v in ndist.items())), n_redraws=self.n_redraw,
                   load_kinds=dict(Counter(getattr(it, "load_kind", "stored") for it in train)), n_train_per_family_option=a.n_train,
                   loadaug=a.loadaug, aug=a.aug)
        json.dump(rec, open(os.path.join(self.out, "lpf_record.json"), "w"), indent=1)
        print("LPF " + json.dumps(rec), flush=True)
        self.attempt["lpf"] = rec; self._seen.clear()
        super().after_data(g)


_script_argv = T.script_argv
_reference_hash = T.reference_hash


def script_argv(A):
    sp, argv = _script_argv(A)
    if LPF["K"] > 1:
        i = argv.index("--loadaug"); assert argv[i + 1] == "1", argv; argv = list(argv); argv[i + 1] = str(LPF["K"])
        assert "--loadmix" not in argv, "loads_per_frame: models with --loadmix (U) not supported"
    return sp, argv


def reference_hash(A):
    if LPF["K"] == 1: return _reference_hash(A)
    return None, None, "none (loads_per_frame > 1: no unpatched reference)"


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--loads_per_frame", type=int, default=1); p.add_argument("--lpf_distinct", default="iid", choices=["iid", "redraw"])
    o, rest = p.parse_known_args(sys.argv[1:])
    assert o.loads_per_frame >= 1
    if "-h" in rest or "--help" in rest: print(__doc__)
    LPF.update(K=o.loads_per_frame, distinct=o.lpf_distinct)
    if o.loads_per_frame > 1:
        nt = None
        for i, x in enumerate(rest):
            if x == "--n_train": nt = int(rest[i + 1])
        nt = nt or (20 if "--smoke" in rest else 1500)
        assert nt % o.loads_per_frame == 0, f"n_train ({nt}) must be divisible by loads_per_frame ({o.loads_per_frame})"
    sys.argv = [sys.argv[0]] + rest
    T.Ctx, T.script_argv, T.reference_hash = Ctx, script_argv, reference_hash
    T.main()


if __name__ == "__main__":
    main()
