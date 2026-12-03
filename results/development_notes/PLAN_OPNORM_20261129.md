# Plan: worst-case force error of the operators over the probe-spanned load subspace (written 2026-11-29 BEFORE the run)

Status: exploratory, development structures 100-199, existing checkpoints, no training, no sealed data.
Script: code/eaai2_opnorm_L.py. Models: L, N, Ns (lambda 0.1), Ns (lambda 10), three seeds each.

Per structure (edit state, n = loadable deck nodes, coefficient vector c = nodal load amplitudes):
  H_FE   FE influence operator (unit vertical load at every loadable node);
  H_L    operator of L = its answers to the n unit loads (L is exactly linear, one batched forward);
  H_fit  least-squares operator fitted to a non-linear model on the 5 n probes of eaai2_linwrap_fit_L.py (same probes);
  Q      orthonormal basis of the row space of the probe matrix (the load subspace the fit is determined on; directions
         the probes do not span are excluded by construction, for every model alike);
  W      fixed linear member-force scaling = the resistances of the true utilisation (axial / (fy A), bending / (fy W)),
         main members only; the same W for every model.
Statistics per structure and model:
  r_max = sigma_max( Q^T (H - H_FE) W ) / sigma_max( Q^T H_FE W )   largest scaled force error over unit-norm load
          combinations in the subspace, relative to the largest FE response over the same subspace;
  r_rms = Frobenius-norm version of the same ratio (root-mean-square over the subspace).
The maximising load is a signed combination of nodal loads: it measures operator sensitivity, not a truck position.

Reading rule (fixed now), statistic P90 over structures of r_max, mean of seeds, groups homog and het:
- "Worst-case advantage supported" if L is below the fitted operator of N in both groups and the seed ranges do not overlap.
  Then the claim may read "smaller worst-case force error over the load subspace spanned by the fitting probes".
- Otherwise the advantage of L is stated as holding for the evaluated load distributions only (section 7 of
  RESULTS_Y_20261128.md), and this result is reported as it is.
Also reported: r_rms, medians, and the share of structures where L is below fitted N (paired by seed index).
