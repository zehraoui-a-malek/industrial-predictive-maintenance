# Error Analysis — AI4I 2020 Predictive Maintenance

Final model: unweighted Random Forest pipeline (`models/pipeline.joblib`), evaluated on the fixed stratified 20% test split (2,000 rows; 68 confirmed failures) at the cost-selected threshold **0.167** (ASSUMED FN:FP cost ratio 10:1).

## Aggregate error picture

- True positives: **57** / 68 failures detected
- False negatives (missed failures): **11**
- False positives (false alarms): **52**
- Precision = 0.5229, Recall = 0.8382, F1 = 0.6441, PR-AUC = 0.8345

## Errors by failure type

| Failure mode | Confirmed failures with mode | Detected (TP) | Missed (FN) | Recall | Mean predicted prob |
|---|---:|---:|---:|---:|---:|
| TWF | 10 | 2 | 8 | 0.200 | 0.154 |
| HDF | 29 | 28 | 1 | 0.966 | 0.633 |
| PWF | 13 | 13 | 0 | 1.000 | 0.815 |
| OSF | 16 | 16 | 0 | 1.000 | 0.720 |
| RNF | 0 | 0 | 0 | n/a | n/a |

Note: mode counts overlap because some rows carry multiple mode flags (in the test split: one HDF+PWF and one TWF+OSF). Four test rows have `RNF=1` while `Machine failure=0`; they are excluded from confirmed-failure counts above and listed in the raw-file quirks below. Two test failures have no active mode flag at all.

## Concrete example 1 — False negative: UDI 9175 (TWF)

- **Actual / predicted:** failure (1) / no failure (0), predicted probability **0.0000** (below threshold 0.167)
- **Row values:** Type L, air 297.8 K, process 308.9 K, 1871 rpm, torque 25.6 Nm, tool wear 200 min
- **Active mode:** TWF
- **Derived quantities:** temperature gap 11.1 K, power 5015.8 W, torque × wear 5120.0 minNm
- **What is distinctive:** tool wear (200 min) sits in the documented 200–240 min TWF replacement window, but every other signal is benign relative to the test medians (torque 40.0 Nm, wear 112.0 min, power 6263.8 W): the temperature gap is 11.1 K (not below 8.6 K), power is 5015.8 W (within 3500–9000 W), and torque × wear is 5120.0 minNm (far below 11,000 for Type L). Per the dataset documentation, TWF in the 200–240 min window is randomly assigned as failure vs. replacement, so sensor readings alone cannot separate this failure from safe rows with similar wear. The model therefore assigns a very low risk score. This explains why TWF dominates the false negatives (8 of 11 FNs carry TWF; TWF-only recall is 1/9 = 0.111).

## Concrete example 2 — False negative: UDI 8507 (no failure-mode flag)

- **Actual / predicted:** failure (1) / no failure (0), predicted probability **0.0000**
- **Row values:** Type L, air 298.4 K, process 309.6 K, 1710 rpm, torque 27.3 Nm, tool wear 163 min
- **Active mode:** no mode flag
- **Derived quantities:** temperature gap 11.2 K, power 4888.6 W, torque × wear 4449.9 minNm
- **What is distinctive:** this row is labeled `Machine failure=1` but has **all five failure-mode flags equal to 0** and no sensor value near any documented deterministic failure rule (temperature gap 11.2 K > 8.6 K; power 4888.6 W inside 3500–9000 W; torque × wear 4449.9 minNm ≪ 11,000; tool wear 163 min away from the 200–240 TWF window). The model scores it near zero, which is reasonable given the inputs; this is a raw-label anomaly rather than a learnable sensor pattern. There are 9 such no-mode-flag failures in the full file (2 in the test split).

## Concrete example 3 — False positive: UDI 7678 (false alarm near the OSF boundary)

- **Actual / predicted:** no failure (0) / failure (1), predicted probability **0.6680** (above threshold 0.167)
- **Row values:** Type L, air 300.6 K, process 311.7 K, 1428 rpm, torque 52.6 Nm, tool wear 208 min
- **Active mode:** no mode flag
- **Derived quantities:** temperature gap 11.1 K, power 7865.8 W, torque × wear 10940.8 minNm
- **What is distinctive:** torque (52.6 Nm) is well above the test median (40.0) and tool wear (208 min) is high, putting torque × wear at **10940.8 minNm** — only 59.2 minNm below the documented 11,000 minNm overstrain threshold for Type L, and tool wear is also inside the 200–240 TWF window. The row is labeled no-failure (no mode flag is set), so it likely stayed just under the synthetic rule boundary, but a tree model reasonably treats it as high-risk. This is the expected cost of lowering the threshold to catch more failures: the false alarm is a physically plausible near-miss rather than a random false positive. Another top FP, UDI 6613, is similarly close to the 9000 W upper power threshold (70.0 Nm × 1222 rpm ≈ 8957.7 W) yet labeled no-failure.

## Raw-file label quirks relevant to error analysis

- 18 rows in the full file have `RNF=1` with `Machine failure=0`; 4 fall in the test split. They are **not** missed failures and the model scores them low (mean predicted probability 0.065); they would become false alarms only if predicted positive.
- 9 rows in the full file have `Machine failure=1` with no active mode flag (2 in the test split, including UDI 8507 above).
- 23 rows have two active mode flags and 1 row has three in the full file; mode-level counts overlap accordingly.
- Because of these inconsistencies and the small test split (68 failures), per-mode recall estimates (especially TWF with 10 confirmed test rows carrying TWF) have wide uncertainty.

## Bottom line

The remaining errors are dominated by (a) **TWF failures** whose occurrence in the 200–240 min window is randomized and not recoverable from other sensors, and (b) **label anomalies** in the synthetic CSV where the target is 1 despite no active mode flag or near-threshold values. Most high-confidence **false positives** are physically plausible near-misses at the deterministic OSF/power/temperature thresholds, which is the deliberate trade-off of the low cost-optimal threshold (10:1 FN:FP assumption).
