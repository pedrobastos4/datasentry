# Monitoring, model and experiments

What is measured, on which data, and what the experiments showed. The full derivations are in
[methods.md](methods.md) and [experiments.md](experiments.md) (in Portuguese).

## What makes it different

- **Statistically honest drift detection.** A p-value alone is not enough: with large
  samples, tiny differences become "significant". Each feature needs a significant test
  (KS or chi-square, corrected with **Benjamini-Hochberg**) **and** a minimum effect size
  (normalized Wasserstein or **Cramér's V**).
- **Thresholds that depend on batch size.** Experiments showed that fixed PSI and AUC
  thresholds raised **37.5%** and **25.5%** false alarms on 100-row batches with no drift.
  With sample-size-aware thresholds, this dropped to **7.0%** and **4.0%**.
- **Drift is not degradation.** The four kinds of change (data drift, prediction drift,
  concept drift, performance degradation) are reported separately, and the AUC drop comes
  with its standard error (Hanley & McNeil), so a small batch cannot fake a regression.
- **Real drift, not only simulated.** The dataset covers the 2008–2010 financial crisis,
  so the "production" period has genuine drift.
- **Reproducible.** Every number in the README and in `docs/` comes from a script with
  fixed seeds, and training gives the same test ROC-AUC on Windows and in the Linux container.

## How monitoring works

```mermaid
flowchart LR
    A[Bank Marketing CSV<br/>UCI, 2008-2010] --> B[Temporal split]
    B -->|until 2009-06| C[Reference period]
    B -->|2009-07 to 2010-11| D[Production batches<br/>one per month]
    C --> E[Train 3 models<br/>select on validation]
    E --> F[Model + metadata<br/>+ reference sample]
    D --> G[Monitoring]
    F --> G
    G --> H[Data drift<br/>KS, chi², PSI, BH]
    G --> I[Prediction drift<br/>PSI on probabilities]
    G --> J[Performance<br/>only with labels]
    H --> K[YAML alert rules]
    I --> K
    J --> K
    K --> L[Alerts with evidence]
```

| Signal | Method | Alert rule (warning / critical) |
|---|---|---|
| Data drift, per feature | KS (numeric) or chi-square (categorical), Benjamini-Hochberg, effect size ≥ 0.1, missing-rate test | `feature_psi`: PSI 0.10 / 0.25, only for features with confirmed drift |
| Data drift, overall | Share of drifted features | `drifted_feature_share`: 20% / 50% |
| Prediction drift | PSI between predicted probabilities and the reference | `prediction_psi`: 0.10 / 0.25, raised for small batches to the 95th / 99th percentile of the no-drift distribution |
| Performance | ROC-AUC drop vs. the test set, with Hanley & McNeil standard error | `roc_auc_drop`: 0.05 / 0.10, also adjusted to batch size; **skipped when the batch has no labels** |

Why each threshold has its value: [configs/alerts.yaml](../configs/alerts.yaml) and
[docs/methods.md](methods.md).

## Dataset

[Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) (UCI),
`bank-additional-full.csv`: 41,188 phone calls of a Portuguese bank, May 2008 to
November 2010. The target `y` says whether the client subscribed to a term deposit.

- The file has no date column, but the rows are in chronological order, so the
  timeline is rebuilt from the `month` column (a new year starts when the month goes back).
- `duration` (call length) is **removed**: it is only known after the call ends, so it
  would leak the answer.
- The download is verified with SHA-256 (`python -m datasentry.data.download`).
- The production period spans the 2008–2010 crisis: the Euribor fell from ~4.9% to
  ~1.3%, so the macroeconomic features drift for real.

## Model

- **Temporal split.** Reference until 2009-06 (36,929 rows), production from 2009-07 to
  2010-11 (4,249 rows in 15 months). The cut-off was chosen by validation ROC-AUC among
  three candidates ([D2](decisions.md)).
- **No leakage.** Preprocessing is fit on the training split only; the test set is
  used once, for the selected model. Both rules have tests.
- **Selection.** Logistic Regression, Decision Tree and Random Forest tied within 0.004
  validation ROC-AUC (0.695, 0.692, 0.693). The selected Logistic Regression reached
  **ROC-AUC 0.671** on the held-out test set.
- **Versioned artifacts.** Each training run saves the pipeline, metadata (dataset
  SHA-256, seed, library versions, metrics) and the reference sample used by monitoring.

## Experiments

Reproducible studies with fixed seeds ([full write-up](experiments.md),
raw results in [experiments/results](../experiments/results)):

**Detection power by type of drift** (batches of 500 rows):

| Scenario | Detected by |
|---|---|
| `age` shifted by 0.25 standard deviations | data drift: 100% of batches |
| `euribor3m` shifted by 0.25 standard deviations | data drift and prediction drift: 100% |
| 10% of `age` values missing | data drift (missing-rate test): 100% |
| All labels shuffled (pure concept drift) | **only** the AUC alert: 91%; data drift: 1% |
| Positive rate raised from 7.3% to 50% (prior shift) | data drift 99%, prediction drift 83%, AUC alert 0% |

**False positives by batch size** (no drift, 200 batches each):

| Batch size | Prediction alert (fixed → calibrated) | AUC alert (fixed → calibrated) |
|---|---|---|
| 100 | 37.5% → **7.0%** | 25.5% → **4.0%** |
| 250 | 0% → 0% | 17.5% → **2.0%** |
| 500 | 0% → 0% | 6.5% → **1.0%** |

**Drift vs. AUC drop:** across the 15 real months, prediction PSI and the AUC drop had
Spearman ρ = −0.546; the number of drifted features had ρ = 0.115 (p = 0.68). The size
of the drift did not predict the size of the performance loss.
