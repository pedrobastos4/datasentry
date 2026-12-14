# DataSentry

**Monitoring for machine learning models in production: data drift, prediction drift and performance degradation, with configurable, evidence-backed alerts.**

[![CI](https://github.com/pedrobastos4/datasentry/actions/workflows/ci.yml/badge.svg)](https://github.com/pedrobastos4/datasentry/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-PostgreSQL-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Coverage](https://img.shields.io/badge/coverage-96%25%20monitoring%20%2B%20data-brightgreen)
![Types: mypy strict](https://img.shields.io/badge/types-mypy%20strict-2A6DB2)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

![DataSentry overview page](docs/images/overview.png)

## Contents

1. [Why this project](#1-why-this-project)
2. [What makes it different](#2-what-makes-it-different)
3. [Screenshots](#3-screenshots)
4. [Architecture](#4-architecture)
5. [How monitoring works](#5-how-monitoring-works)
6. [Dataset](#6-dataset)
7. [Model](#7-model)
8. [Results on real production data](#8-results-on-real-production-data)
9. [Experiments](#9-experiments)
10. [Quickstart with Docker](#10-quickstart-with-docker)
11. [Local development](#11-local-development)
12. [API](#12-api)
13. [Testing and quality](#13-testing-and-quality)
14. [Project structure](#14-project-structure)
15. [Limitations](#15-limitations)
16. [Documentation, roadmap and license](#16-documentation-roadmap-and-license)

## 1. Why this project

A model is trained on yesterday's data but makes predictions about today. When the
world changes, the model keeps answering with the same confidence, and nobody notices
that its answers got worse.

DataSentry watches a deployed model and answers three questions for every new batch
of data:

1. **Did the input data change?** (data drift)
2. **Did the model's predictions change?** (prediction drift)
3. **Did the model get worse?** This one is answered only when true labels exist.
   Without labels, the system says *"degradation not verifiable"* instead of guessing.

Every alert carries its evidence: the measured value, the thresholds, the adjusted
p-value, the effect size and the batch size.

## 2. What makes it different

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
- **Reproducible.** Every number in this README and in `docs/` comes from a script with
  fixed seeds, and training gives the same test ROC-AUC on Windows and in the Linux container.

## 3. Screenshots

| Batch report (2009-07) | Alerts |
|---|---|
| ![Batch report](docs/images/batch.png) | ![Alerts](docs/images/alerts.png) |

- **Overview** (top of this page): prediction PSI on a log scale, share of drifted
  features and ROC-AUC with ±1.96 standard-error bars; unlabeled months have no point.
- **Batch report:** KPIs, performance only when labels exist, the alerts with the
  threshold used, and drift per feature (filled = drift after correction + effect size).
- **Alerts:** filter by severity and status, mark as seen (history is kept), and the
  documented criteria for each severity.
- **Upload** ([screenshot](docs/images/upload.png)): send a CSV; the API validates it
  and returns clear errors.

Every chart has a "view as table" twin, and colors were checked for color-vision
deficiency and contrast. The dashboard text is in Portuguese.

## 4. Architecture

```mermaid
flowchart LR
    U([User]) --> D[Streamlit dashboard]
    S([Scripts / curl]) --> A
    D -- HTTP only --> A[FastAPI<br/>validation, Host/Origin check, size limit]
    A --> SV[Service layer]
    SV --> M[Monitoring core<br/>pure functions on DataFrames]
    SV --> DB[(PostgreSQL<br/>summary columns + JSONB)]
    SV --> R[configs/alerts.yaml<br/>alert rules]
    SV --> AR[(artifacts/<br/>model + reference sample)]
    T[Training CLI] --> AR
```

| Layer | Technology | Responsibility |
|---|---|---|
| Dashboard | Streamlit, Plotly | Pages for overview, batch, upload and alerts. Talks only to the API ([D7](docs/decisions.md)) |
| API | FastAPI, Pydantic | Upload validation, monitoring, alert rules, persistence. Synchronous: 0.3–1.5 s per batch ([D5](docs/decisions.md)) |
| Monitoring core | pandas, NumPy, SciPy | Drift tests, PSI, AUC with standard error, alert evaluation. No dependency on the API or the database |
| Storage | PostgreSQL 16, SQLAlchemy 2, Alembic | Models, batches, reports, per-feature drift and alerts ([D4](docs/decisions.md)) |
| Model | scikit-learn, Joblib | Versioned model directory with metadata and a reference sample |
| Delivery | Docker Compose, GitHub Actions | Three services bound to 127.0.0.1, non-root images, CI with a coverage gate |

## 5. How monitoring works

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

Why each threshold has its value: [configs/alerts.yaml](configs/alerts.yaml) and
[docs/methods.md](docs/methods.md).

## 6. Dataset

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

## 7. Model

- **Temporal split.** Reference until 2009-06 (36,929 rows), production from 2009-07 to
  2010-11 (4,249 rows in 15 months). The cut-off was chosen by validation ROC-AUC among
  three candidates ([D2](docs/decisions.md)).
- **No leakage.** Preprocessing is fit on the training split only; the test set is
  used once, for the selected model. Both rules have tests.
- **Selection.** Logistic Regression, Decision Tree and Random Forest tied within 0.004
  validation ROC-AUC (0.695, 0.692, 0.693). The selected Logistic Regression reached
  **ROC-AUC 0.671** on the held-out test set.
- **Versioned artifacts.** Each training run saves the pipeline, metadata (dataset
  SHA-256, seed, library versions, metrics) and the reference sample used by monitoring.

## 8. Results on real production data

Monitoring the 15 real production months (2009-07 to 2010-11):

- 9 to 14 of 18 features drift every month, led by the macroeconomic indicators.
- Prediction PSI between 1.23 and 8.28: the model's outputs moved a lot.
- Yet **ROC-AUC did not consistently drop**: it was higher than the reference in 9 of the 15 months.
- The real failure is elsewhere: at the 0.5 threshold, the model started to say
  "yes" to almost everyone (recall 1.000 in 7 months, precision equal to the base rate).

**Lesson:** drift is a signal to investigate, not a measure of performance. Strong drift
did not mean a lower AUC, and a stable AUC did not mean the model was still useful.
Details in [docs/methods.md](docs/methods.md#7-resultados-nos-meses-reais-de-produção).

## 9. Experiments

Reproducible studies with fixed seeds ([full write-up](docs/experiments.md),
raw results in [experiments/results](experiments/results)):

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

## 10. Quickstart with Docker

Requires only [Docker Desktop](https://www.docker.com/products/docker-desktop/) and Git.
Commands are for Windows PowerShell; on Linux/macOS use `cp` instead of `Copy-Item`.

```powershell
git clone https://github.com/pedrobastos4/datasentry.git
cd datasentry
Copy-Item .env.example .env        # then replace "troque-esta-senha" (3 places)
docker compose run --rm train      # download the dataset and train the model
docker compose up -d --build       # PostgreSQL, API and dashboard
docker compose run --rm demo       # send the 15 real months through the API
```

- Dashboard: http://127.0.0.1:8501
- API docs (try every route in the browser): http://127.0.0.1:8000/docs

`demo` sends 2010-07 onward without labels, to show the "degradation not verifiable"
state. Running it again replaces the batches. Stop with `docker compose down`
(data is kept) or `docker compose down -v` (data is deleted).

## 11. Local development

Python 3.11+ (developed on 3.12):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,dashboard]"
```

```powershell
python -m datasentry.data.download          # dataset (checksum verified)
python -m datasentry.models.train           # train, select and save the model
python experiments/monthly_monitoring.py    # monitor each production month
python experiments/drift_experiments.py     # rerun the experiments (~10 min)
```

API and dashboard outside Docker (the database still runs in Docker):

```powershell
docker compose up -d db
python -m alembic upgrade head
python -m uvicorn datasentry.api.main:app --reload
python -m streamlit run src/datasentry/dashboard/app.py
```

On Windows, run tools as `python -m <tool>`: some machines block the `.exe` launchers
that pip creates inside the virtual environment.

## 12. API

| Method | Route | What it does |
|---|---|---|
| GET | `/health` | API and database status (503 if the database is down) |
| POST | `/models/sync` | Register the trained models found in `artifacts/` |
| GET | `/models`, `/models/{id}` | Model versions with their reference metrics |
| POST | `/models/{id}/batches` | Upload a CSV batch: validate, monitor, alert, save |
| GET | `/models/{id}/batches` | Batch history with summary metrics |
| GET | `/batches/{id}`, `/batches/{id}/report` | Batch profile, schema check and full report |
| DELETE | `/batches/{id}` | Delete a batch and everything derived from it |
| GET | `/alerts`, `/alerts/counts` | Alerts with filters, and totals by severity |
| POST | `/alerts/{id}/acknowledge` | Mark an alert as seen (history is kept) |
| GET | `/alert-rules` | The alert rules and their documented rationale |

```powershell
curl.exe -F "file=@batch.csv" -F "label=2009-07" http://127.0.0.1:8000/models/1/batches
```

Uploads are checked for size (10 MB, rejected before the body is read), encoding,
separator, duplicate or missing columns, types and label values. Every rejection explains
what is wrong. Details and the database schema: [docs/api.md](docs/api.md).

## 13. Testing and quality

```powershell
python -m pytest --cov  # 168 tests (21 need PostgreSQL; skipped if it is not running)
python -m ruff check .
python -m mypy          # strict mode
```

- **Coverage:** 96% in `monitoring/` and `data/` (the statistics and the input
  validation), 84% overall. CI fails below 80% on those two packages.
- **Tests that guard the rules:** preprocessing fit on training data only, test set
  used once, no degradation claimed without labels, alert criteria, upload errors.
- **Reviews:** a code review and a security review before closing the quality phase;
  every finding and its fix is listed in [docs/quality.md](docs/quality.md).
- **CI** ([GitHub Actions](.github/workflows/ci.yml)): Ruff, mypy, all tests against a
  real PostgreSQL service, the coverage gate and both Docker image builds.
- **Security:** credentials only in `.env` (never in Git or in the images), every port
  bound to 127.0.0.1, non-root containers, Host/Origin check against CSRF and DNS
  rebinding, parameterized SQL only.

## 14. Project structure

```
datasentry/
├── src/datasentry/
│   ├── data/          # download, timeline reconstruction, upload validation
│   ├── models/        # pipelines, training, metrics, persistence
│   ├── monitoring/    # drift, prediction drift, performance, alerts, simulation
│   ├── db/            # SQLAlchemy tables and sessions
│   ├── api/           # FastAPI routes, schemas, service layer, middlewares
│   └── dashboard/     # Streamlit app, API client, Plotly charts
├── configs/alerts.yaml  # alert rules and the rationale for each threshold
├── migrations/          # Alembic database migrations
├── experiments/         # reproducible scripts + results/ (CSV)
├── scripts/             # load the real production months through the API
├── notebooks/           # exploratory data analysis
├── docker/              # Dockerfiles (slim, non-root) and database init
├── docker-compose.yml   # db, api, dashboard + train and demo setup tasks
├── .github/workflows/   # CI
├── docs/                # methods, experiments, decisions, API, dashboard, quality
├── tests/               # unit/ and integration/ (PostgreSQL)
└── data/                # not versioned; see data/README.md
```

## 15. Limitations

- **One dataset.** The monitoring core reads the features from the model metadata, but it
  was only exercised on Bank Marketing. Small monthly batches (128 to 770 rows) limit the
  power of the tests; the thresholds rise for small batches instead of hiding this.
- **Labels arrive with the batch.** Real systems often get labels weeks later; joining
  delayed labels to past batches is not implemented.
- **Performance means ROC-AUC.** The real failure in this dataset was the decision
  threshold (recall 1.000, precision at the base rate), which the AUC alert does not catch.
- **No authentication.** The API is meant for a local or internal network. It refuses
  cross-site requests and unknown hosts, but exposing it on the internet would need login
  and HTTPS ([D9](docs/decisions.md)).
- **Synchronous processing.** Fine up to a few thousand rows (1.2–1.5 s for 4,249 rows);
  much larger batches would need a task queue.
- **Dashboard in Portuguese**, and its page code is covered by smoke tests only
  (the logic it uses, `client.py` and `charts.py`, has its own tests).

## 16. Documentation, roadmap and license

| Document | Content |
|---|---|
| [docs/methods.md](docs/methods.md) | The drift types, every statistical method, severity criteria and results on real data |
| [docs/experiments.md](docs/experiments.md) | Detection power, false positives, threshold calibration, drift vs. AUC |
| [docs/decisions.md](docs/decisions.md) | Technical decisions (D1–D9) with the numbers behind them |
| [docs/api.md](docs/api.md) | How to run the API, routes, upload validation, database schema |
| [docs/dashboard.md](docs/dashboard.md) | Dashboard pages and the visualization decisions behind each chart |
| [docs/quality.md](docs/quality.md) | Coverage, code and security review results, CI and Docker |
| [notebooks/01_eda_bank_marketing.ipynb](notebooks/01_eda_bank_marketing.ipynb) | Exploratory analysis: timeline, class balance, leakage |

The documentation in `docs/` is written in Portuguese.

**Roadmap**

- [x] **Phase 1 — Foundation:** environment, packaging, dataset download, exploratory analysis
- [x] **Phase 2 — Machine learning:** temporal split, 3 models, metadata, leakage tests
- [x] **Phase 3 — Monitoring and experiments:** drift detection, alerts, simulation, calibration
- [x] **Phase 4 — Backend:** PostgreSQL (Docker), Alembic migrations, FastAPI, integration tests
- [x] **Phase 5 — Interface:** Streamlit dashboard (talks only to the API)
- [x] **Phase 6 — Quality:** coverage, code and security review, Docker images, CI on GitHub Actions
- [x] **Phase 7 — Publication:** this README, screenshots, architecture diagram and a technical presentation

**License**

- **Code:** [MIT License](LICENSE).
- **Dataset:** Bank Marketing, UCI Machine Learning Repository, CC BY 4.0.
  Moro, S., Rita, P. & Cortez, P. (2014). DOI: [10.24432/C5K306](https://doi.org/10.24432/C5K306).

**Author:** Pedro Bastos · [GitHub](https://github.com/pedrobastos4)
