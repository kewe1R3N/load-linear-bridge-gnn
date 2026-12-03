# Decision-level measures (sealed final test set)

Definitions: `code/eaai2_decision_L.py`. Means over the seeds available; rates in %. Edit state, main members.

### Check: P90 env_sw_both gn

| model | n seeds | gn P90 homog | gn P90 het |
|---|---|---|---|
| L_e150 | 5 | 0.029 | 0.038 |
| N_e150 | 5 | 0.048 | 0.060 |

### Governing-member miss rate (%), env_sw_both

| model | n seeds | strict homog | tol 0.1% homog | tol 1% homog | tol 5% homog | strict het | tol 0.1% het | tol 1% het | tol 5% het |
|---|---|---|---|---|---|---|---|---|---|
| L_e150 | 5 | 42.9 | 27.5 | 4.0 | 0.0 | 9.2 | 8.8 | 3.2 | 0.3 |
| N_e150 | 5 | 47.6 | 34.4 | 10.2 | 0.2 | 15.6 | 15.2 | 8.7 | 1.0 |

### Signed error of the structure maximum utilisation, env_sw_both

| model | n seeds | med homog | P10 homog | P90 homog | <-5% homog | <-10% homog | >+5% homog | >+10% homog | med het | P10 het | P90 het | <-5% het | <-10% het | >+5% het | >+10% het |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L_e150 | 5 | 0.004 | -0.006 | 0.015 | 0.0 | 0.0 | 0.1 | 0.0 | 0.000 | -0.015 | 0.015 | 0.1 | 0.0 | 0.1 | 0.0 |
| N_e150 | 5 | 0.003 | -0.015 | 0.020 | 0.4 | 0.0 | 0.3 | 0.0 | -0.001 | -0.024 | 0.020 | 1.3 | 0.0 | 0.8 | 0.0 |

### Check flip at u = 1.0, env_sw_both

| model | n seeds | FE max med homog | n |maxFE-1|<=0.1 homog | flip % homog | flip % of near-limit homog | unsafe flip % homog | FE max med het | n |maxFE-1|<=0.1 het | flip % het | flip % of near-limit het | unsafe flip % het |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L_e150 | 5 | 0.067 | 0 | 0.0 | – | 0.0 | 0.072 | 0 | 0.0 | – | 0.0 |
| N_e150 | 5 | 0.067 | 0 | 0.0 | – | 0.0 | 0.072 | 0 | 0.0 | – | 0.0 |

### Governing-member miss rate (%), ch_oneside

| model | n seeds | strict homog | tol 0.1% homog | tol 1% homog | tol 5% homog | strict het | tol 0.1% het | tol 1% het | tol 5% het |
|---|---|---|---|---|---|---|---|---|---|
| L_e150 | 5 | 18.5 | 9.0 | 2.5 | 0.2 | 10.5 | 9.1 | 4.5 | 0.1 |
| N_e150 | 5 | 20.6 | 11.3 | 4.8 | 0.6 | 13.3 | 11.9 | 7.0 | 0.6 |

### Signed error of the structure maximum utilisation, ch_oneside

| model | n seeds | med homog | P10 homog | P90 homog | <-5% homog | <-10% homog | >+5% homog | >+10% homog | med het | P10 het | P90 het | <-5% het | <-10% het | >+5% het | >+10% het |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L_e150 | 5 | 0.001 | -0.011 | 0.012 | 0.1 | 0.0 | 0.3 | 0.0 | -0.001 | -0.019 | 0.014 | 0.9 | 0.0 | 0.3 | 0.0 |
| N_e150 | 5 | -0.000 | -0.019 | 0.014 | 0.6 | 0.0 | 0.3 | 0.0 | -0.002 | -0.026 | 0.017 | 2.4 | 0.2 | 0.7 | 0.0 |

### Check flip at u = 1.0, ch_oneside

| model | n seeds | FE max med homog | n |maxFE-1|<=0.1 homog | flip % homog | flip % of near-limit homog | unsafe flip % homog | FE max med het | n |maxFE-1|<=0.1 het | flip % het | flip % of near-limit het | unsafe flip % het |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L_e150 | 5 | 0.133 | 0 | 0.0 | – | 0.0 | 0.125 | 0 | 0.0 | – | 0.0 |
| N_e150 | 5 | 0.133 | 0 | 0.0 | – | 0.0 | 0.125 | 0 | 0.0 | – | 0.0 |

### Governing-member miss rate (%), ch_offset

| model | n seeds | strict homog | tol 0.1% homog | tol 1% homog | tol 5% homog | strict het | tol 0.1% het | tol 1% het | tol 5% het |
|---|---|---|---|---|---|---|---|---|---|
| L_e150 | 5 | 14.1 | 7.1 | 2.0 | 0.4 | 9.3 | 8.8 | 5.0 | 1.0 |
| N_e150 | 5 | 17.7 | 10.2 | 4.2 | 0.7 | 12.8 | 12.3 | 8.4 | 2.1 |

### Signed error of the structure maximum utilisation, ch_offset

| model | n seeds | med homog | P10 homog | P90 homog | <-5% homog | <-10% homog | >+5% homog | >+10% homog | med het | P10 het | P90 het | <-5% het | <-10% het | >+5% het | >+10% het |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L_e150 | 5 | -0.000 | -0.016 | 0.014 | 1.1 | 0.1 | 0.7 | 0.1 | -0.000 | -0.024 | 0.019 | 2.4 | 0.2 | 1.8 | 0.4 |
| N_e150 | 5 | -0.003 | -0.025 | 0.018 | 2.8 | 0.5 | 2.2 | 0.3 | -0.003 | -0.034 | 0.025 | 4.8 | 0.7 | 3.7 | 0.9 |

### Check flip at u = 1.0, ch_offset

| model | n seeds | FE max med homog | n |maxFE-1|<=0.1 homog | flip % homog | flip % of near-limit homog | unsafe flip % homog | FE max med het | n |maxFE-1|<=0.1 het | flip % het | flip % of near-limit het | unsafe flip % het |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L_e150 | 5 | 0.122 | 0 | 0.0 | – | 0.0 | 0.115 | 0 | 0.0 | – | 0.0 |
| N_e150 | 5 | 0.122 | 0 | 0.0 | – | 0.0 | 0.115 | 0 | 0.0 | – | 0.0 |

### Governing-member miss rate (%), hl93_strength

| model | n seeds | strict homog | tol 0.1% homog | tol 1% homog | tol 5% homog | strict het | tol 0.1% het | tol 1% het | tol 5% het |
|---|---|---|---|---|---|---|---|---|---|
| L_e150 | 5 | 32.8 | 19.8 | 1.0 | 0.0 | 26.5 | 23.0 | 5.3 | 0.0 |
| N_e150 | 5 | 36.0 | 25.0 | 3.2 | 0.0 | 34.2 | 30.8 | 9.5 | 0.2 |

### Signed error of the structure maximum utilisation, hl93_strength

| model | n seeds | med homog | P10 homog | P90 homog | <-5% homog | <-10% homog | >+5% homog | >+10% homog | med het | P10 het | P90 het | <-5% het | <-10% het | >+5% het | >+10% het |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L_e150 | 5 | 0.001 | -0.005 | 0.008 | 0.0 | 0.0 | 0.0 | 0.0 | 0.002 | -0.008 | 0.011 | 0.0 | 0.0 | 0.1 | 0.0 |
| N_e150 | 5 | -0.001 | -0.013 | 0.010 | 0.0 | 0.0 | 0.0 | 0.0 | 0.000 | -0.014 | 0.014 | 0.3 | 0.0 | 0.3 | 0.0 |

### Check flip at u = 1.0, hl93_strength

| model | n seeds | FE max med homog | n |maxFE-1|<=0.1 homog | flip % homog | flip % of near-limit homog | unsafe flip % homog | FE max med het | n |maxFE-1|<=0.1 het | flip % het | flip % of near-limit het | unsafe flip % het |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L_e150 | 5 | 0.966 | 498 | 2.9 | 3.5 | 1.0 | 0.976 | 523 | 7.4 | 8.5 | 1.8 |
| N_e150 | 5 | 0.966 | 498 | 4.4 | 5.3 | 2.6 | 0.976 | 523 | 9.4 | 10.8 | 3.6 |

