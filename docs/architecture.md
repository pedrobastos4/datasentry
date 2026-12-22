# Architecture

How DataSentry is built: components, API, dashboard pages, code layout and known limits.

## Components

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
| Dashboard | Streamlit, Plotly | Pages for overview, batch, upload and alerts. Talks only to the API ([D7](decisions.md)) |
| API | FastAPI, Pydantic | Upload validation, monitoring, alert rules, persistence. Synchronous: 0.3–1.5 s per batch ([D5](decisions.md)) |
| Monitoring core | pandas, NumPy, SciPy | Drift tests, PSI, AUC with standard error, alert evaluation. No dependency on the API or the database |
| Storage | PostgreSQL 16, SQLAlchemy 2, Alembic | Models, batches, reports, per-feature drift and alerts ([D4](decisions.md)) |
| Model | scikit-learn, Joblib | Versioned model directory with metadata and a reference sample |
| Delivery | Docker Compose, GitHub Actions | Three services bound to 127.0.0.1, non-root images, CI with a coverage gate |

## API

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
what is wrong. Details and the database schema: [docs/api.md](api.md).

## Dashboard pages

| Batch report (2009-07) | Alerts |
|---|---|
| ![Batch report](images/batch.png) | ![Alerts](images/alerts.png) |

- **Overview** ([screenshot](images/overview.png)): prediction PSI on a log scale, share of drifted
  features and ROC-AUC with ±1.96 standard-error bars; unlabeled months have no point.
- **Batch report:** KPIs, performance only when labels exist, the alerts with the
  threshold used, and drift per feature (filled = drift after correction + effect size).
- **Alerts:** filter by severity and status, mark as seen (history is kept), and the
  documented criteria for each severity.
- **Upload** ([screenshot](images/upload.png)): send a CSV; the API validates it
  and returns clear errors.

Every chart has a "view as table" twin, and colors were checked for color-vision
deficiency and contrast. The dashboard text is in Portuguese.

## Project structure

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

## Limitations

- **One dataset.** The monitoring core reads the features from the model metadata, but it
  was only exercised on Bank Marketing. Small monthly batches (128 to 770 rows) limit the
  power of the tests; the thresholds rise for small batches instead of hiding this.
- **Labels arrive with the batch.** Real systems often get labels weeks later; joining
  delayed labels to past batches is not implemented.
- **Performance means ROC-AUC.** The real failure in this dataset was the decision
  threshold (recall 1.000, precision at the base rate), which the AUC alert does not catch.
- **No authentication.** The API is meant for a local or internal network. It refuses
  cross-site requests and unknown hosts, but exposing it on the internet would need login
  and HTTPS ([D9](decisions.md)).
- **Synchronous processing.** Fine up to a few thousand rows (1.2–1.5 s for 4,249 rows);
  much larger batches would need a task queue.
- **Dashboard in Portuguese**, and its page code is covered by smoke tests only
  (the logic it uses, `client.py` and `charts.py`, has its own tests).
