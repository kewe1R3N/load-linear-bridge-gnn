# Plan: linear fit to N with fitting loads that span all loadable nodes (written 2026-11-29 BEFORE the run)

Approved by the author on 2026-11-29 ("第2项先做"). Exploratory, development structures 100-199, existing checkpoints of L and N
(three seeds), no training, no sealed data. Script: code/eaai2_opeval2_L.py (new; eaai2_opeval_L.py with a choice of fitting loads).

Why: with the fitting loads used so far (axles, patches, full-deck patterns loading all deck lines), the matrix of fitting loads
is rank-deficient for 74 of 100 girders per group. A reviewer will ask whether a fit whose loads span every loadable node
recovers the accuracy of L. Same query budget of 5 n model evaluations per frame for every set.

Fitting-load sets:
  mixed    the set used so far (reference; identical loads and seed);
  R2       5 n draws from the full training mixture R2 without dead load (stored-pattern draws skipped): it contains the
           one-sided and offset patches and the loads along single deck lines, i.e. loads of the training distribution
           that distinguish the deck lines;
  unitR2   the n unit loads (one per loadable node, each once) + 4 n draws of R2: full rank by construction; the unit
           loads are outside the training load kinds.
Each load is scaled to unit maximum, as before. Rank and condition number are reported for each set.

Scores against FE (as in eaai2_opeval_L.py and eaai2_linwrap_fit_L.py): P90 envelope error of the fitted operator over the 40
sweep cases; member-force error (P90 over frames of the per-frame median) on the test sets in, deadlive, axle1 and unit,
none of which is used in a fit (own random stream).

Reading rule (fixed now), mean over seeds, groups homog and het:
- the fit with full-rank fitting loads is a "sufficient substitute" if the envelope P90 of the fitted operator is within 10 %
  of that of L in both groups (the rule used for the first fit);
- separately reported whatever the outcome: whether the unit-load error of the fitted operator falls to the level of L, and
  whether the force error on in / deadlive / axle1 changes.
If the full-rank fit is a sufficient substitute, the paper says so and limits its statement on the fitted operator to the
fitting loads used; if not, the statement is extended to fitting loads that span all loadable nodes.
