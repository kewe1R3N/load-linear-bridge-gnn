# Plan: FE-referenced accuracy of the reusable operator (written 2026-11-28 BEFORE the run)

Status: exploratory, development structures 100-199 (not used for checkpoint selection), existing checkpoints, no training,
no sealed data. Script: code/eaai2_opeval_L.py (definitions of load sets, wrapper and metrics are in its header).
Models: L, N, Ns (lambda 0.1), three seeds each; Ns (lambda 10) is added when its training has finished.
Predictors compared against FE: L direct (its operator is exact, so direct = operator); N direct (not an operator);
N + least-squares operator; the same for Ns.

Question: is the operator of L more accurate against FE than the operator fitted to N, on loads that were not used in the
fit and are scored case by case (member forces, no maximum over load positions)?

Reading rule (fixed now). Statistic: P90 over structures of the per-structure median force error f_med, mean over seeds.
- "Supported on set X" if L is below fitted N AND below direct N in both homog and het.
- Main statement uses the three sets inside the training load kinds: in, deadlive, axle1. If L is not below fitted N on any
  of them in either group, that is reported as it is, in the main text.
- Set "unit" (operator columns) lies outside the training load kinds for every model; it is reported separately and is not
  part of the main statement. Set "sweep" is the reference of the endpoint.
- Probe coverage (rank, condition number, share of each test set inside the probe row space) is reported with the result;
  a test set with low coverage is a test of extrapolation of the fitted operator and is labelled so.
Not covered: horizontal or non-deck loads; other fitting sets or regularisation of the wrapper; linear alternatives G / U.
