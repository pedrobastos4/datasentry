# DataSentry

**Monitoring for machine learning models in production: data drift, prediction drift and performance degradation, with evidence-backed alerts.**

[![CI](https://github.com/pedrobastos4/datasentry/actions/workflows/ci.yml/badge.svg)](https://github.com/pedrobastos4/datasentry/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![Coverage](https://img.shields.io/badge/coverage-96%25%20monitoring%20%2B%20data-brightgreen)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

## The problem

A model is trained on yesterday's data but makes predictions about today. When the
world changes, it keeps answering with the same confidence, and nobody notices that its
answers got worse.

For every new batch of data, DataSentry answers three questions:

1. **Did the input data change?** (data drift)
2. **Did the predictions change?** (prediction drift)
3. **Did the model get worse?** Answered only when true labels exist. Without them, the
   system says *"degradation not verifiable"* instead of guessing.

![DataSentry overview page: prediction drift by month and pending alerts](docs/images/overview.png)

Built with FastAPI, PostgreSQL, Streamlit, scikit-learn and Docker. The dashboard text is
in Portuguese.

## Results

Tested on 15 real production months of a Portuguese bank's phone campaign (2009-07 to
2010-11), in the middle of the financial crisis:

- **Drift was everywhere:** 9 to 14 of the 18 features drifted every month, and prediction
  PSI ranged from 1.23 to 8.28 (critical starts at 0.25).
- **ROC-AUC did not consistently drop:** it beat the reference (0.671) in 9 of the 15 months.
- **The real failure was the decision threshold:** at 0.5, the model started to say "yes"
  to almost everyone (recall 1.000 in 7 months, precision close to the base rate). The
  AUC alert does not catch this, which is the main [known limitation](docs/architecture.md#limitations).

**Lesson:** drift is a signal to investigate, not a measure of performance.

Fixed alert thresholds also failed on small batches, so DataSentry adjusts them to the
batch size. False alarms on 100-row batches with no drift:

| Alert | Fixed threshold | Adjusted to batch size |
|---|---|---|
| Prediction drift | 37.5% | **7.0%** |
| ROC-AUC drop | 25.5% | **4.0%** |

Every number comes from a script with fixed seeds:
[experiments and method](docs/monitoring.md).

## Run it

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
- API docs: http://127.0.0.1:8000/docs

`demo` sends 2010-07 onward without labels, to show the "degradation not verifiable"
state. Stop with `docker compose down` (data is kept) or `docker compose down -v` (data
is deleted).

## Documentation

| In English | |
|---|---|
| [Architecture](docs/architecture.md) | Components, API routes, dashboard pages, code layout, limitations |
| [Monitoring](docs/monitoring.md) | Statistical method, alert rules, dataset, model, experiments |
| [Development](docs/development.md) | Running without Docker, tests, CI, security |

In Portuguese, with more detail: [methods](docs/methods.md) ·
[experiments](docs/experiments.md) · [decisions](docs/decisions.md) · [API](docs/api.md) ·
[dashboard](docs/dashboard.md) · [quality](docs/quality.md) · [planning](docs/PLANNING.md) ·
[data analysis notebook](notebooks/01_eda_bank_marketing.ipynb)

## License

Code: [MIT](LICENSE). Dataset: Bank Marketing, UCI Machine Learning Repository, CC BY 4.0
(Moro, S., Rita, P. & Cortez, P., 2014, [10.24432/C5K306](https://doi.org/10.24432/C5K306)).

**Author:** Pedro Bastos · [GitHub](https://github.com/pedrobastos4)
