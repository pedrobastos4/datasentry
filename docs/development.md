# Development

Running the project outside Docker, and the checks it goes through.

## Local development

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

## Testing and quality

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
  every finding and its fix is listed in [docs/quality.md](quality.md).
- **CI** ([GitHub Actions](../.github/workflows/ci.yml)): Ruff, mypy, all tests against a
  real PostgreSQL service, the coverage gate and both Docker image builds.
- **Security:** credentials only in `.env` (never in Git or in the images), every port
  bound to 127.0.0.1, non-root containers, Host/Origin check against CSRF and DNS
  rebinding, parameterized SQL only.
