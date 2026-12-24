# RiskForge ML validation evidence

**Status:** imported evaluation evidence and source-level review. The figures below come from the committed RiskForge reports imported under `riskforge/`; they were not recomputed during this FraudPulse integration. Real-artifact loading, real API inference and streaming/offline parity remain unverified in FraudPulse.

## Dataset and temporal split

The imported RiskForge benchmark uses the IEEE-CIS Fraud Detection dataset and 28 model features. Its metadata records a chronological 70/15/15 split by distinct `TransactionDT` values, keeping timestamp ties together.

| Partition | Rows | Fraud cases |
|---|---:|---:|
| TRAIN | 414,446 | 14,588 |
| VALIDATION | 88,013 | 3,010 |
| TEST | 88,081 | 3,065 |
| Total | 590,540 | 20,663 |

Preprocessing and model fitting use TRAIN. Model/calibration/policy development consults VALIDATION. TEST is reserved for final reporting. VALIDATION has been reused for several development decisions and is not an independent generalization estimate.

## Committed benchmark metrics

The imported `riskforge/reports/model_benchmark/model_metrics.csv` records these TEST results:

| Model | Average Precision | ROC-AUC | Brier | Log loss |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.145789 | 0.780255 | 0.178173 | 0.538330 |
| Random Forest | 0.426033 | 0.861220 | 0.077925 | 0.296063 |
| XGBoost (xgb-001) | **0.449254** | **0.865318** | 0.101228 | 0.344462 |

Average Precision is the primary ranking metric because fraud is the minority class. Brier and log loss are probability-quality measures; the benchmark metadata cautions that class weighting affects their interpretation.

The committed paired, class-stratified bootstrap uses 500 replicates. For XGBoost on TEST, the recorded 95% intervals are:

- Average Precision: 0.430757–0.467033.
- ROC-AUC: 0.858336–0.872366.

The XGBoost-minus-Random-Forest Average Precision difference is 0.023220 (95% interval 0.015090–0.030551). These intervals quantify resampling uncertainty within this holdout; they do not establish live payment performance or future generalization.

## Calibration and decision policy

The imported RiskForge evaluation documentation records TEST raw-versus-isotonic results:

| Metric | Raw XGBoost | Isotonic calibrated |
|---|---:|---:|
| Average Precision | 0.449254 | 0.438919 |
| ROC-AUC | 0.865318 | 0.864850 |
| Brier | 0.101228 | 0.024204 |
| Log loss | 0.344462 | 0.102851 |
| ECE (10 bins) | 0.222200 | 0.003553 |

Calibration improves probability reliability in the reported holdout while slightly changing ranking metrics. The values above are historical committed evidence, not a fresh run performed as part of this integration.

The serving policy remains frozen at `policy-001`:

- ALLOW: (p < 0.075)
- REVIEW: (0.075 \le p < 0.110)
- BLOCK: (p \ge 0.110)

The repository records that the original rationale for these thresholds is unknown. A separate cost-search experiment produced a 0.050/0.110 candidate but did not replace the frozen policy; its costs are synthetic project assumptions, not measured payment-network losses.

## Temporal robustness evidence

The imported four-fold expanding-window walk-forward summary records XGBoost:

- Mean Average Precision: 0.494035.
- Standard deviation of Average Precision: 0.052370.
- Fold range: 0.424408–0.544917.
- Mean ROC-AUC: 0.888383.

These folds are repeated historical simulations, not independent datasets. They do not establish performance on future or live payment traffic.

## Evidence gaps

The imported benchmark files do not provide a single reproducible, current FraudPulse run containing all requested threshold-level precision, recall, F1 and confusion-matrix values. Those must be derived from the authorized predictions and the frozen policy without selecting thresholds on TEST.

The following checks are still required with the actual artifact at `artifacts/serving/riskforge_serving_artifact.joblib`:

1. Verify its SHA-256 against the installer pin.
2. Load the artifact through the actual container/API startup path.
3. Score real validation examples with the serving API.
4. Run `riskforge/scripts/verify_serving_parity.py` with the required authorized IEEE-CIS inputs and compare features, raw scores, calibrated scores, decisions and explanations.
5. Verify exact ALLOW/REVIEW/BLOCK boundary behavior using real calibrated outputs and controlled boundary tests.
6. Verify inference and scoring through the complete FraudPulse Kafka → Rust → Redis → RiskForge → Kafka path.

Until those checks pass, the ML results above describe the imported RiskForge research evidence only. They are not proof that FraudPulse has loaded or served the real model.
