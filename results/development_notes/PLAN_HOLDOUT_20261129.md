# Plan: held-out test from the extended generator (written 2026-11-29 BEFORE generation and evaluation)

Approved by the author on 2026-11-29 ("2 做留出生成器测试"). Status: post-freeze, no training, no sealed data; the models are the
existing Lx and Nx runs (three seeds each, checkpoints already selected on the ORIGINAL development set).

Why: the comparison of Lx and Nx on the extended distribution used `eaai_v2/data/dev_ds3`, the 200 bridges that were also
used while the extension was developed. A set that nobody has looked at is needed for the statement that the advantage of
the constrained model holds on the extended distribution.

Data: 300 girder bridges from the unchanged extended generator `code/ds3_girder_L.py`, seeds 9_730_000_000 + k (offset
30_000_000; training used offset 0, the development set offset 10_000_000, so no seed is shared), homogeneous and
heterogeneous versions paired by seed, new root /home/kewei/FEA_ds3h (driver `code/ds3h_gen_L.py`, new file). Accepted in
seed order by the generator's own acceptance rule; nothing is selected or removed afterwards. Evaluation pickles built
with `code/eaai2_build_dev_L.py` and the arguments of dev_ds3 (edit state, same case groups) into `eaai_v2/data/holdout_ds3`.

Evaluation: ONE run of `code/eaai2_x_eval_L.py --dir eaai_v2/data/holdout_ds3 --n 300` for Lx s0-2 and Nx s0-2. No rerun
with other settings, no change of checkpoints after seeing the result. Metric: P90 of the envelope error (edit state, main
members, 40 sweep positions), as everywhere.

Reading rule (fixed now), mean over seeds, groups homog and het:
- "holds on held-out extended data" if Lx is below Nx in both groups and the seed ranges do not overlap;
- otherwise the result is reported as it is, in the main text, and the sentence on the extended data is limited to dev_ds3.
Also reported: the strata of the generator (bracing present / absent, panel-length ratio class, number of spans) and the
values on dev_ds3 for comparison. Whatever the outcome, this set is used once and is then no longer untouched.
Limit known in advance: it is a hold-out of the SAME extended generator, not an independently specified bridge.
