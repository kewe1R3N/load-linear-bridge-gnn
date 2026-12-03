"""Data-efficiency option: train any of the four models on a fixed random fraction of the BASE training structures.

  python code/real_dataeff_L.py --base force   --geomfrac 0.25 --geomseed 0 [real_force_L.py options]      (F0, mixture or unit)
  python code/real_dataeff_L.py --base loadlin --geomfrac 0.25 --geomseed 0 [real_loadlin_L.py options]   (LOADLIN / LOADNL twin)

real_force_L.py (directly, or through real_loadlin_L.py, which itself execs real_force_L.py) is executed with these textual
changes at asserted anchors (no existing file is edited):
  * the training-file loop iterates over the same sorted(glob(truss_train))[:n_train] list but skips (`continue`, before
    load) every structure not in the kept set; a skipped structure contributes none of its items (base + --aug copies +
    --loadaug cases);
  * the --aug section-resampling stream `default_rng(len(train) + 77777 * seed)` is evaluated with len(train) + _de_skip,
    where _de_skip = number of items the skipped structures would have contributed ((1 + aug) * max(loadaug, 1) each).
    Every kept structure therefore receives bit-identically the same items (sections, load cases, FE labels, sc) as in the
    full-data run. The --loadaug / --loadmix streams are keyed by file number and family and are unchanged anyway;
  * nothing else (tests, loss, optimiser, schedule, batch size 16, epoch permutation stream, output format). With
    --geomfrac 1.0 _de_skip stays 0 and the training list is identical to the full-data path (checked by
    code/check_dataeff_L.py).
Kept set (nested): per family, perm = default_rng([geomseed, family index, 25031]).permutation(N) over the sorted list of
ALL N truss_train files of that family (before [:n_train]); the files at perm[:round_half_up(geomfrac * N)] are kept. For a
fixed geomseed, a smaller fraction is a prefix of a larger one, so 12.5 % c 25 % c 50 % c 100 %. The set does not depend on
the model, arm, seed or any other option. Kept file list -> <out>/dataeff_kept_<arm><train><tag>_seed<s>.json.
"""
import glob, hashlib, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FAMS = ("vierendeel", "arch", "girder")
ROOT_DEFAULT = "/home/kewei/FEA"


def all_train_files(root, fam, train):
    return sorted(glob.glob(f"{root}/sprint_x_{fam}{train}/truss_train/*.npz"))


def n_keep(frac, N):
    return int(np.floor(frac * N + 0.5))


def kept_files(root, fam, train, frac, gseed):
    """Kept truss_train files of one family (ordered by rank = position in the fixed permutation)."""
    fs = all_train_files(root, fam, train); N = len(fs)
    perm = np.random.default_rng([gseed, FAMS.index(fam), 25031]).permutation(N)
    return [fs[i] for i in perm[:n_keep(frac, N)]]


def kept_hash(paths):
    return hashlib.sha256("\n".join(os.path.basename(os.path.dirname(os.path.dirname(p))) + "/" + os.path.basename(p) for p in sorted(paths)).encode()).hexdigest()


A_INIT = "t0 = time.time(); train, tests = [], {}\n"
A_LOOP = '    for f in sorted(glob.glob(f"{a.root}/sprint_x_{fam}{a.train}/truss_train/*.npz"))[:a.n_train]:\n'
A_RSA = "rs_a = np.random.default_rng(len(train) + 77777 * a.seed)"
A_FAMPRINT = "    print(f\"{fam}: train {sum(x.fam == fam for x in train)}"
A_MODEL_F = 'm = L.GNNForceL(d=a.d, global_mode="vnode").to(dev)'
A_OPT = "opt = torch.optim.AdamW("
A_JSON = "json.dump(dict(args=vars(a), results=res)"
A_STEP = "        opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); tot += float(l)\n"
A_SAVE = "m.eval(); torch.save(m.state_dict(), os.path.join(a.out, f\"model_{a.arm}{a.train}{a.tag}_seed{a.seed}.pt\"))"


def patch(src, frac, gseed, check=False):
    for x in (A_INIT, A_LOOP, A_RSA, A_FAMPRINT, A_OPT, A_JSON, A_STEP, A_SAVE):
        assert src.count(x) == 1, ("anchor changed in real_force_L.py", x)
    init = (A_INIT + "import real_dataeff_L as _DE; _de_skip = 0; _DE_KEPT = {}\n"
            f"_DE_FRAC, _DE_GSEED = {float(frac)!r}, {int(gseed)!r}\n"
            "_de_per = (1 + a.aug) * (a.loadaug if a.loadaug else 1)   # items one structure contributes in the full-data path\n")
    loop = ('    _de_keep = set(_DE.kept_files(a.root, fam, a.train, _DE_FRAC, _DE_GSEED)); _DE_KEPT[fam] = []\n' + A_LOOP +
            '        if f not in _de_keep: _de_skip += _de_per; continue\n'
            '        _DE_KEPT[fam].append(f)\n')
    rsa = "rs_a = np.random.default_rng(len(train) + _de_skip + 77777 * a.seed)"
    famprint = ('    print(f"dataeff: {fam} kept {len(_DE_KEPT[fam])} base structures of the first {min(a.n_train, len(_DE.all_train_files(a.root, fam, a.train)))} '
                '(geomfrac {_DE_FRAC}, geomseed {_DE_GSEED}); skipped items so far {_de_skip}", flush=True)\n' + A_FAMPRINT)
    src = src.replace(A_INIT, init).replace(A_LOOP, loop).replace(A_RSA, rsa).replace(A_FAMPRINT, famprint)
    # budget bookkeeping: optimiser steps per epoch = ceil(items / 16) (range(0, len(train), 16), no drop_last); every item
    # carries ONE fixed load case and label drawn at data preparation (not resampled across epochs), so the number of
    # distinct (item, load case) FE responses seen = number of items; split by load_kind (orig = stored dataset label).
    post = (f"_de_steps = -(-len(train) // 16); _de_total = _de_steps * a.epochs\n"
            "_de_all = [f for fam in FAMS for f in _DE_KEPT[fam]]\n"
            "from collections import Counter as _DeC; _de_kinds = dict(_DeC(getattr(it, 'load_kind', 'stored') for it in train))\n"
            "print(f'dataeff: geomfrac {_DE_FRAC} geomseed {_DE_GSEED}: {len(_de_all)} base structures, {len(train)} training items '\n"
            "      f'(= distinct FE response labels; load kinds {_de_kinds}), {_de_steps} steps/epoch x {a.epochs} epochs = {_de_total} optimiser steps; '\n"
            "      f'kept-list sha256 {_DE.kept_hash(_de_all)}', flush=True)\n"
            "_de_ck = {int(np.floor(k * _de_total / 10 + 0.5)): 10 * k for k in range(1, 10)}; _de_step = 0\n"
            "os.makedirs(a.out, exist_ok=True)\n"
            "_de_meta = dict(geomfrac=_DE_FRAC, geomseed=_DE_GSEED, n_base=len(_de_all), n_base_per_family={fam: len(_DE_KEPT[fam]) for fam in FAMS},\n"
            "                n_items=len(train), load_kinds=_de_kinds, steps_per_epoch=_de_steps, epochs=a.epochs, total_steps=_de_total,\n"
            "                ckpt_steps=sorted(_de_ck), sha256=_DE.kept_hash(_de_all), kept={fam: [os.path.basename(f) for f in _DE_KEPT[fam]] for fam in FAMS})\n"
            "_de_meta_path = os.path.join(a.out, f'dataeff_kept_{a.arm}{a.train}{a.tag}_seed{a.seed}.json')\n"
            "json.dump(_de_meta, open(_de_meta_path, 'w'), indent=0)\n")
    if check:     # CPU, stop before the optimiser (model is constructed); used by check_dataeff_L.py
        src = src.replace('dev = "cuda"', 'dev = "cpu"')
        return src[:src.index(A_OPT)] + post
    step = (A_STEP + "        _de_step += 1\n"
            "        if _de_step in _de_ck:\n"
            "            torch.save(m.state_dict(), os.path.join(a.out, f'ckpt_{a.arm}{a.train}{a.tag}_seed{a.seed}_pct{_de_ck[_de_step]:02d}_step{_de_step}.pt'))\n"
            "            print(f'dataeff: checkpoint {_de_ck[_de_step]} % at step {_de_step} (epoch {ep + 1}, lr {sched.get_last_lr()[0]:.3e}, {time.time() - t1:.0f}s)', flush=True)\n")
    save = ("_de_wall = time.time() - t1; _de_meta.update(train_wall_s=_de_wall, steps_done=_de_step)\n"
            "json.dump(_de_meta, open(_de_meta_path, 'w'), indent=0)\n"
            "print(f'dataeff: training done, {_de_step} optimiser steps, wall {_de_wall:.0f}s ({_de_wall / 3600:.2f} h), data prep {t1 - t0:.0f}s', flush=True)\n" + A_SAVE)
    src = src.replace(A_OPT, post + A_OPT).replace(A_STEP, step).replace(A_SAVE, save)
    return src.replace(A_JSON, "a.geomfrac, a.geomseed = _DE_FRAC, _DE_GSEED\n" + A_JSON)


def identity_check_src(src):
    """Reference (unpatched) source, same CPU/truncation as patch(check=True), for the flag-off comparison."""
    return src.replace('dev = "cuda"', 'dev = "cpu"')[:src.replace('dev = "cuda"', 'dev = "cpu"').index(A_OPT)]


def run(argv, check=False, reference=False):
    """Execute the patched pipeline; returns the exec namespace (check=True: CPU, stops before the optimiser)."""
    argv = list(argv)

    def pop(name, default, typ):
        if name in argv:
            i = argv.index(name); v = typ(argv[i + 1]); del argv[i:i + 2]; return v
        return default
    base = pop("--base", "force", str); frac = pop("--geomfrac", 1.0, float); gseed = pop("--geomseed", 0, int)
    assert base in ("force", "loadlin") and 0.0 < frac <= 1.0
    fn = (lambda s: identity_check_src(s)) if reference else (lambda s: patch(s, frac, gseed, check))
    sys.path.insert(0, HERE)
    if base == "force":
        sp = os.path.join(HERE, "real_force_L.py"); sys.argv = [sp] + argv
        g = {"__file__": sp, "__name__": "__main__"}
        exec(compile(fn(open(sp).read()), sp, "exec"), g)
    else:
        sp = os.path.join(HERE, "real_loadlin_L.py"); src = open(sp).read()
        AX = 'exec(compile(src, SRC_PATH, "exec"))'
        assert src.count(AX) == 1, "anchor changed in real_loadlin_L.py"
        src = src.replace(AX, 'exec(compile(_DE_FN(src), SRC_PATH, "exec"))')
        sys.argv = [sp] + argv
        g = {"__file__": sp, "__name__": "__main__", "_DE_FN": fn}
        exec(compile(src, sp, "exec"), g)
    return g


if __name__ == "__main__":
    run(sys.argv[1:])
