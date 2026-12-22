# Industrial Predictive Maintenance — AI4I 2020

Project 3 of a 5-project ML portfolio: predict **machine failure** (binary target) from sensor/process readings, with a secondary breakdown by failure type and an explicit cost-based operating threshold.

> **Dataset disclaimer:** The AI4I 2020 Predictive Maintenance Dataset is **synthetic**. It was generated to resemble industrial predictive-maintenance data; it does **not** reflect readings from a real factory. The failure labels and sensor values are simulated. All statistics, column names and results in this repository were read from the actual downloaded CSV and real script outputs.

---

## Problem statement

Machine failure is rare in this dataset: **339 of 10,000 rows (3.39%)** are failures. Accuracy is therefore not an acceptable primary metric (predicting "no failure" everywhere is 96.6% accurate yet catches zero failures). The primary metrics are **PR-AUC** and **failure-class precision, recall, F1 and confusion-matrix counts (FP/FN/TP/TN)**. The model is a leakage-safe preprocessing + classifier `Pipeline`, the operating threshold is chosen from out-of-fold training predictions under an explicit assumed cost ratio, and errors are analysed both by actual failure mode and as concrete rows.

---

## Dataset source, license and download

- **Source:** UCI Machine Learning Repository, AI4I 2020 Predictive Maintenance Dataset, id 601 — <https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset>
- **DOI:** `10.24432/C5HS5C`
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Citation:** AI4I 2020 Predictive Maintenance Dataset [Dataset]. (2020). UCI Machine Learning Repository. <https://doi.org/10.24432/C5HS5C>.
- **Paper referenced by UCI:** S. Matzka, "Explainable Artificial Intelligence for Predictive Maintenance Applications," 2020.

Download and extract the raw file (raw data is gitignored):

```bash
mkdir -p data/raw
curl -L -o data/raw/ai4i.zip \
  "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"
unzip -o data/raw/ai4i.zip -d data/raw/
# Expected file: data/raw/ai4i2020.csv
md5sum data/raw/ai4i2020.csv
# f0adaa9c5e25366c6df1cc2684479871
```

### Actual schema and observed statistics (from `data/raw/ai4i2020.csv`)

- **10,000 rows × 14 columns, 0 missing cells.**
- Columns: `UDI`, `Product ID`, `Type`, `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`, `Machine failure`, `TWF`, `HDF`, `PWF`, `OSF`, `RNF`.
- **Target:** `Machine failure` = 1 in **339 / 10,000 rows (3.39%)**.
- **Failure-mode flags (full file):** TWF 46, HDF 115, PWF 95, OSF 98, RNF 19.
- **Product variants (`Type`):** L = 6,000 (60.00%), M = 2,997 (29.97%), H = 1,003 (10.03%). Failure rate: L 3.92%, M 2.77%, H 2.09%.
- **Documentation vs. actual CSV:** some UCI prose numbers differ from the actual file (e.g. UCI prose mentions 51 TWF failures and "only 5" RNF datapoints; the actual CSV has 46 TWF flags and 19 RNF flags, and `Type` is not exactly 50/30/20). We use the actual file. UCI prose also says the target is set if any mode is true, but in the CSV:
  - **18 rows have `RNF=1` and `Machine failure=0`**
  - **9 rows have `Machine failure=1` and all five mode flags = 0**
  - **1 row has `Machine failure=1` with `RNF=1`** (and TWF=1)
  - 23 rows have two active mode flags and 1 row has three active mode flags in the full file.

---

## Repository structure

```text
predictive-maintenance/
├── data/raw/                     # gitignored; download ai4i2020.csv here
├── notebooks/
│   ├── 01_eda.ipynb              # executed EDA notebook
│   ├── 02_modeling.ipynb         # executed modeling, threshold, SHAP notebook
│   └── 03_error_analysis.ipynb   # executed error analysis; writes reports/error_analysis.md
├── src/
│   ├── data.py                   # load_data(), get_feature_columns(), stratified split helpers
│   ├── pipeline.py               # build_pipeline(model) -> single ColumnTransformer + model Pipeline
│   ├── train.py                  # fit final pipeline, OOF threshold selection, joblib save
│   ├── evaluate.py               # metrics, PR-AUC, confusion matrix, threshold sweep, per-mode breakdown, plots
│   └── verify_serialization.py   # reload pipeline and compare predictions to saved reference
├── models/
│   ├── pipeline.joblib           # final fitted Pipeline (compressed joblib)
│   ├── metadata.json             # threshold, feature list, leakage list, metrics, checksum
│   └── reference_predictions.csv # test predictions saved at training time for reload check
├── reports/
│   ├── figures/                  # PR curve, confusion matrix, SHAP summary, EDA/threshold plots
│   ├── error_analysis.md         # 3 concrete FN/FP examples
│   ├── model_comparison.csv
│   ├── per_failure_type_breakdown.csv
│   ├── failure_signature_breakdown.csv
│   ├── shap_feature_importance.csv
│   ├── threshold_sweep_oof.csv
│   └── evaluation_summary.json
├── tests/
│   ├── test_data.py              # asserts leakage columns never enter features; no null labels
│   └── test_pipeline.py          # pipeline/ColumnTransformer contract and fit/predict check
├── requirements.txt
├── README.md
└── .gitignore
```

---

## EDA summary

Full detail and plots are in `notebooks/01_eda.ipynb`; figures are in `reports/figures/`.

- **Class imbalance:** 339 failures / 10,000 rows = 3.39%. Failure-mode flags: TWF 46, HDF 115, PWF 95, OSF 98, RNF 19.
- **Missing values:** none in any column.
- **Sensor distributions:** failure rows have higher mean torque (50.17 vs. 39.63 Nm), higher tool wear (143.78 vs. 106.69 min), higher air temperature (300.89 vs. 299.97 K), and lower rotational speed (1496 vs. 1540 rpm). Air vs. process temperature correlation is +0.876; torque vs. rotational speed correlation is −0.875.
- **Correlation with `Machine failure`:** strongest raw sensor correlations are torque (+0.191), tool wear (+0.105), air temperature (+0.083), rotational speed (−0.044), process temperature (+0.036). These modest linear correlations reflect threshold/interaction rules (torque × tool wear, torque × speed, temperature gap + speed), which tree models can capture.
- **Figures:** `eda_class_balance.png`, `eda_sensor_distributions.png`, `eda_correlation_heatmap.png`.

---

## Leakage-safe feature definition

The model uses **only the following 6 columns**:
`Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`, `Type`.

Every raw column is classified explicitly below (also enforced by `tests/test_data.py` and recorded in `models/metadata.json`):

| Column | Classification | Rationale |
|---|---|---|
| `UDI` | **Excluded — identifier/leaky** | Row identifier 1..10000; encodes row identity/order, not a physical sensor reading. |
| `Product ID` | **Excluded — identifier/leaky** | Product identifier composed of the `Type` letter plus a serial number; identifier leakage and redundant with `Type`. |
| `Type` | **Usable feature (categorical)** | Product quality variant L/M/H known before the process; one-hot encoded. |
| `Air temperature [K]` | **Usable feature (numeric)** | Process sensor reading available before failure. |
| `Process temperature [K]` | **Usable feature (numeric)** | Process sensor reading available before failure. |
| `Rotational speed [rpm]` | **Usable feature (numeric)** | Process sensor reading available before failure. |
| `Torque [Nm]` | **Usable feature (numeric)** | Process sensor reading available before failure. |
| `Tool wear [min]` | **Usable feature (numeric)** | Sensor reading available before failure. |
| `Machine failure` | **Target (not an input)** | Binary label to predict. |
| `TWF` | **Excluded — leaky failure-mode label** | Only non-zero at/after the tool-wear failure event; used only for per-failure-type evaluation. |
| `HDF` | **Excluded — leaky failure-mode label** | Only non-zero at/after the heat-dissipation failure event; used only for per-failure-type evaluation. |
| `PWF` | **Excluded — leaky failure-mode label** | Only non-zero at/after the power failure event; used only for per-failure-type evaluation. |
| `OSF` | **Excluded — leaky failure-mode label** | Only non-zero at/after the overstrain failure event; used only for per-failure-type evaluation. |
| `RNF` | **Excluded — leaky failure-mode label** | Event outcome for random failures, not an available sensor reading; used only for error analysis. |

**Why the failure-mode flags must not be inputs:** they are event outcomes that nearly determine `Machine failure` (a row with a mode flag is a failure, apart from the 18 `RNF` label quirks), so using them would be target leakage. They are retained only as evaluation ground truth for the per-failure-type breakdown.

---

## Methodology

- **Split:** stratified 80/20 train/test on `Machine failure`, `random_state=42`. Train: 8,000 rows (271 failures); test: 2,000 rows (68 failures).
- **Preprocessing + model:** one `sklearn.compose.ColumnTransformer` — `StandardScaler` on the 5 numeric sensor columns and `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` on `Type` (`remainder="drop"`) — wrapped with the classifier in one `sklearn.pipeline.Pipeline`. **This exact fitted Pipeline is the object saved to `models/pipeline.joblib`.**
- **Baseline:** majority-class classifier (predict all `0`) evaluated with failure-class precision/recall/F1/PR-AUC.
- **Models compared on identical split/metrics:**
  - Random Forest: `n_estimators=500`, `max_features=0.5`, `random_state=42`
  - XGBoost: `n_estimators=200`, `max_depth=4`, `learning_rate=0.05`, `subsample=0.9`, `colsample_bytree=0.9`, `random_state=42`
  - Each compared unweighted vs. weighted: RF `class_weight="balanced"`; XGBoost `scale_pos_weight = negatives/positives = 7729/271 ≈ 28.52`.
- **Model selection:** unweighted vs. balanced/weighted candidates are compared on out-of-fold (5-fold stratified on train) PR-AUC and test metrics. The final model is the unweighted Random Forest.
- **Threshold selection:** the test set is not used to pick the threshold. Out-of-fold predictions on the training split are swept over thresholds 0.001–0.999 and the threshold minimizing assumed expected cost (`10 × FN + 1 × FP`) is selected.
- **Metrics:** precision, recall, F1, PR-AUC, confusion matrix, and named FP/FN counts for the failure class. Accuracy appears only in the sklearn classification report for completeness, never as the headline.

---

## Results

### Majority-class baseline (test, 2,000 rows)

| Classifier | PR-AUC | Precision | Recall | F1 | FP | FN | TP | TN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Majority class (all 0) | 0.0340 | 0.0000 | 0.0000 | 0.0000 | 0 | 68 | 0 | 1932 |

The baseline PR-AUC equals the failure prevalence (0.034); any useful model must beat this substantially.

### Model comparison (identical train/test split, threshold 0.5 for default metrics)

| Model | OOF PR-AUC | Test PR-AUC | Precision@0.5 | Recall@0.5 | F1@0.5 | FP@0.5 | FN@0.5 | TP@0.5 | TN@0.5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Random Forest (unweighted) — final** | **0.8057** | 0.8345 | 0.8889 | 0.7059 | 0.7869 | 6 | 20 | 48 | 1926 |
| Random Forest (`class_weight=balanced`) | 0.7649 | 0.8084 | 0.7761 | 0.7647 | 0.7704 | 15 | 16 | 52 | 1917 |
| XGBoost (unweighted) | 0.7750 | **0.8383** | 0.9167 | 0.6471 | 0.7586 | 4 | 24 | 44 | 1928 |
| XGBoost (`scale_pos_weight=neg/pos`) | 0.7344 | 0.8091 | 0.4370 | 0.8676 | 0.5813 | 76 | 9 | 59 | 1856 |

**Class-imbalance choice justification:** The unweighted Random Forest is kept because it has the best out-of-fold PR-AUC (**0.8057**) and strong test PR-AUC (0.8345). `class_weight="balanced"` reduces ranking quality (OOF PR-AUC 0.7649; test 0.8084), and the weighted XGBoost variant reduces it further (OOF 0.7344), producing many more false alarms at a fixed threshold. XGBoost unweighted is essentially tied on test PR-AUC (0.8383 vs. 0.8345) but lower on OOF PR-AUC (0.7750 vs. 0.8057). Because the operating threshold is tuned separately for the asymmetric miss/false-alarm cost, keeping the model unweighted preserves the best probability ranking and lets threshold tuning handle recall explicitly. Optional resampling was not kept because inverse-frequency weighting already tested the rebalancing axis and threshold tuning targets the cost trade-off directly.

### Threshold tuning and cost assumption

**ASSUMPTION (not a measured fact):** a missed failure (false negative) costs **10×** a false alarm (false positive). In relative cost units:

```text
expected_cost = 10 × FN + 1 × FP
```

A missed failure is assumed to entail unplanned downtime/repair/scrap, while a false alarm triggers an inspection that is much cheaper. This ratio is an explicit assumption for illustration; a real plant should substitute its own maintenance/inspection costs.

Threshold selection on out-of-fold train predictions (5-fold) at cost ratio 10:1 chose **threshold = 0.167**:

- Chosen OOF row: TP=229, **FP=187**, **FN=42**, TN=7542, precision=0.5505, recall=0.8450, F1=0.6667, expected cost=607.
- Sensitivity of the OOF choice to the assumed ratio:

| Assumed FN:FP cost ratio | OOF threshold | OOF FP | OOF FN | OOF expected cost |
|---|---:|---:|---:|---:|
| 1:1 | 0.433 | 34 | 80 | 114 |
| 3:1 | 0.343 | 58 | 68 | 262 |
| 5:1 | 0.295 | 78 | 62 | 388 |
| **10:1 (chosen)** | **0.167** | **187** | **42** | **607** |
| 20:1 | 0.055 | 503 | 23 | 963 |

Test-set comparison of default 0.5 vs. the cost-selected threshold (test predictions only; threshold was chosen on OOF train):

| Operating point | PR-AUC | Precision | Recall | F1 | TP | **FP (false alarms)** | **FN (missed failures)** | TN | Predicted positives |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Default threshold 0.500 | 0.8345 | 0.8889 | 0.7059 | 0.7869 | 48 | **6** | **20** | 1926 | 54 |
| **Cost-selected threshold 0.167** | **0.8345** | 0.5229 | **0.8382** | 0.6441 | 57 | **52** | **11** | 1880 | 109 |

At the chosen threshold **0.167** on the test set:

- **False positives (FP) = 52**
- **False negatives (FN) = 11**
- True positives = 57, true negatives = 1880
- Failure-class precision = **0.5229**, recall = **0.8382**, F1 = **0.6441**, PR-AUC = **0.8345**

The lower threshold trades precision for recall: missed failures drop from 20 to 11 (recall 70.6% → 83.8%) while false alarms rise from 6 to 52. Under the assumed 10:1 cost, expected relative cost on the test set is `10×20 + 6 = 206` at 0.5 vs. `10×11 + 52 = 162` at 0.167. PR-AUC is threshold-invariant.

Figures: `reports/figures/pr_curve.png`, `reports/figures/threshold_sweep.png`, `reports/figures/confusion_matrix.png`, `reports/figures/pr_curve_model_comparison.png`.

### Per-failure-type evaluation (test, threshold 0.167)

Failures with multiple active flags are counted under each active mode, so mode counts overlap. Confirmed failures require `Machine failure=1`; flagged rows with `Machine failure=0` are reported separately.

| Failure mode | Confirmed test failures with mode | TP | FN | Recall | Mean predicted probability | Flagged rows labeled no failure |
|---|---:|---:|---:|---:|---:|---:|
| TWF | 10 | 2 | 8 | 0.200 | 0.154 | 0 |
| HDF | 29 | 28 | 1 | 0.966 | 0.633 | 0 |
| PWF | 13 | 13 | 0 | 1.000 | 0.815 | 0 |
| OSF | 16 | 16 | 0 | 1.000 | 0.720 | 0 |
| RNF | 0 | 0 | 0 | n/a | n/a | 4 |

Exact failure-signature breakdown of the 68 confirmed test failures:

| Failure signature | Rows | TP | FN | Recall | Mean prob |
|---|---:|---:|---:|---:|---:|
| HDF | 28 | 27 | 1 | 0.964 | 0.630 |
| OSF | 15 | 15 | 0 | 1.000 | 0.723 |
| PWF | 12 | 12 | 0 | 1.000 | 0.822 |
| TWF | 9 | 1 | 8 | 0.111 | 0.096 |
| no mode flag | 2 | 0 | 2 | 0.000 | 0.042 |
| HDF+PWF | 1 | 1 | 0 | 1.000 | 0.728 |
| TWF+OSF | 1 | 1 | 0 | 1.000 | 0.682 |

**Key finding:** deterministic rule-driven modes are detected almost perfectly (HDF 28/29, PWF 13/13, OSF 16/16), while **TWF dominates missed failures** (8 of 11 FNs carry TWF; TWF-only recall is 1/9). Per the dataset documentation, tool wear in the 200–240 min window randomly assigns failure vs. replacement, making TWF largely unlearnable from other sensors. The 2 no-mode-flag failures are raw-label anomalies.

### SHAP interpretation and plausibility check

SHAP `TreeExplainer` on the final Random Forest (test split, failure class, transformed features):

| Feature | Mean \|SHAP\| |
|---|---:|
| Torque [Nm] | 0.0270 |
| Rotational speed [rpm] | 0.0233 |
| Tool wear [min] | 0.0211 |
| Air temperature [K] | 0.0197 |
| Process temperature [K] | 0.0095 |
| Type_L | 0.0018 |
| Type_M | 0.0008 |
| Type_H | 0.0005 |

Direction check: higher torque, higher tool wear, higher air temperature, and **lower** rotational speed increase predicted failure risk (the one-hot `Type` columns have no continuous high/low split). **Plausibility:** this is mechanically plausible — the documented synthetic mechanisms include overstrain from **torque × tool wear**, power failure from **torque × rotational speed** (power outside 3500–9000 W), heat-dissipation failure from a small **air–process temperature gap + low speed**, and tool-wear failure at high tool wear. In particular, high torque combined with high tool wear is exactly the overstrain driver.

Figures: `reports/figures/shap_summary.png`, `reports/figures/shap_importance_bar.png`; table: `reports/shap_feature_importance.csv`.

### Error analysis

Full write-up with three concrete test-set examples is in [`reports/error_analysis.md`](reports/error_analysis.md) (generated from the actual model outputs by `notebooks/03_error_analysis.ipynb`):

- **False negative — UDI 9175 (TWF):** tool wear 200 min, torque 25.6 Nm, 1871 rpm, predicted probability **0.0000**; only the randomized TWF window is triggered, while temperature gap (11.1 K), power (5015.8 W) and torque×wear (5120.0 minNm) are benign.
- **False negative — UDI 8507 (no mode flag):** labeled failure but all five mode flags are 0 and no sensor value is near any documented deterministic rule; predicted probability **0.0000**. A raw-label anomaly, not a learnable pattern.
- **False positive — UDI 7678:** Type L, torque 52.6 Nm, tool wear 208 min → torque×wear **10,940.8 minNm**, just 59.2 below the documented 11,000 OSF boundary; predicted probability **0.6680**. A physically plausible near-miss false alarm, the expected cost of the low 10:1 threshold.

Raw-file label quirks (18 `RNF=1`/`Machine failure=0`; 9 `Machine failure=1` with no mode flag; 23 multi-flag rows) and the small test failure count (68) make some residual error irreducible.

---

## Serialization and reload verification

`python -m src.train` fits the final `Pipeline(preprocessor=ColumnTransformer(...), model=RandomForestClassifier(...))` and saves **that exact object** to `models/pipeline.joblib` (compressed joblib, ~2.6 MB). `models/metadata.json` stores the feature list, leakage exclusions, chosen threshold (0.167), cost assumption, checksum and test metrics.

`python -m src.verify_serialization` reloads `models/pipeline.joblib`, recomputes test predictions from the raw CSV and deterministic test split, and checks them against `models/reference_predictions.csv` saved at training time. Verified output:

```text
Reloaded pipeline steps: ['preprocessor', 'model']
Test rows compared: 2000
Max absolute probability difference: 0.000e+00
Probabilities match: True
Predictions at threshold 0.167 match: True
Default 0.5 predictions match: True
Serialization check PASSED.
```

---

## Limitations and what was not attempted

- **Synthetic data:** not real factory data; the results demonstrate methodology, not real plant performance. Real deployment requires recalibration on real maintenance logs and plant-specific cost figures.
- **Cost assumption:** the 10:1 FN:FP ratio is an explicit **assumption**, not derived from the dataset. The sensitivity table shows how the threshold shifts under other ratios.
- **Small failure test set:** only 68 failures in the 2,000-row test split; per-mode counts are even smaller (e.g. 10 TWF rows). Differences between RF and XGBoost test PR-AUC (0.8345 vs. 0.8383) are well within split noise; OOF PR-AUC was used as the tie-breaker.
- **Single split:** no repeated nested cross-validation for the final metrics; test metrics are reported on one fixed stratified split for reproducibility and direct comparison.
- **Label/mode inconsistencies:** 18 `RNF=1` rows labeled non-failure, 9 failures with no mode flag, and multiple-mode overlaps exist in the raw CSV. Near-threshold false positives reflect deterministic synthetic rule boundaries.
- **RUL / time-to-failure regression was NOT attempted and why:** the file has no machine/asset identifier, no timestamp, no run-to-failure trajectory and no censoring information; `UDI` is just a row number 1..10000. Air temperature was generated by a random walk, but each row is a point-in-time observation with a failure label, not a sequential degradation history. There is no genuine temporal structure to support remaining-useful-life regression; attempting it would require inventing asset trajectories/time ordering not present in the data.
- **Optional resampling** (e.g. SMOTE/oversampling) was not kept; class weighting vs. unweighted was compared and the unweighted model + threshold tuning was selected. The optional failure-mode-specific per-mode classifiers were also not built; per-mode errors are evaluated from the binary model's ground-truth mode flags as requested.

---

## Reproducing the main results

Versions are pinned in `requirements.txt` (tested with Python 3.14: pandas 3.1.2, numpy 2.5.5, scikit-learn 1.10.0, xgboost 3.5.0, matplotlib 3.11.2, seaborn 0.13.2, shap 0.54.1, joblib 1.6.0, pytest 9.2.0, nbconvert 7.18.0).

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 1. Download the raw file into data/raw/ (see commands above); data/raw/ is gitignored.
#    Verify md5: f0adaa9c5e25366c6df1cc2684479871

# 2. Fit final pipeline, select threshold on OOF train predictions, save joblib + metadata + reference predictions
python -m src.train

# 3. Confirm serialized pipeline reproduces predictions
python -m src.verify_serialization

# 4. Recompute evaluation tables/metrics from serialized pipeline
python -m src.evaluate

# 5. Run leakage/contract tests
python -m pytest -q

# 6. Regenerate executed notebooks, figures and reports/error_analysis.md
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_modeling.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_error_analysis.ipynb
```

Random seeds are fixed (`random_state=42`), so the split, models, threshold, metrics and figures are deterministic. The notebooks write all figures under `reports/figures/` and update `reports/error_analysis.md`; `python -m src.evaluate` updates the CSV/JSON summary tables.

---

## Deliverable checklist

- [x] Baseline reported (majority classifier with failure-class precision/recall/F1/PR-AUC)
- [x] Leakage exclusion list written down and justified for every raw column
- [x] Random Forest vs. XGBoost compared on identical split and metrics
- [x] Class imbalance handling choice justified (unweighted vs. balanced/weighted)
- [x] Precision, recall, F1, confusion matrix and PR-AUC reported for the failure class
- [x] FP and FN counts reported by name at the chosen threshold (FP=52, FN=11)
- [x] Threshold justified in explicit assumed cost terms (10:1 FN:FP ASSUMPTION)
- [x] Per-failure-type breakdown included (TWF, HDF, PWF, OSF, RNF)
- [x] SHAP/feature-importance plausibility check included
- [x] 2–3 concrete error-analysis examples written up (`reports/error_analysis.md`)
- [x] Pipeline serialized and reload-verified (`models/pipeline.joblib`, `src/verify_serialization.py`)
- [x] README allows a new developer to reproduce the main results
- [x] No raw data, checkpoints or secrets committed (`.gitignore` excludes `data/raw/`, checkpoints, venv)
