"""Envia cada mês real de produção (2009-07 a 2010-11) para a API, como lotes.

Serve para popular o dashboard com dados reais. Fala só com a API, como
um sistema de produção faria.

    python scripts/load_production_months.py
    python scripts/load_production_months.py --unlabeled-from 2010-07 --reset

`--unlabeled-from` remove a coluna `y` a partir do mês dado, para simular
meses em que os rótulos ainda não chegaram (o caso comum em produção).
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from datasentry.dashboard.client import ApiClient, ApiError
from datasentry.dashboard.settings import DashboardSettings
from datasentry.data.bank import (
    PERIOD_COLUMNS,
    TARGET_COLUMN,
    add_period_columns,
    load_bank_marketing,
)
from datasentry.data.download import DEFAULT_OUTPUT

logger = logging.getLogger("load_production_months")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--api-url", default=None, help="Padrão: DATASENTRY_API_URL")
    parser.add_argument("--data", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--unlabeled-from", default=None, help="Ex.: 2010-07")
    parser.add_argument("--reset", action="store_true", help="Apaga os lotes do modelo antes")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    logging.getLogger("httpx2").setLevel(logging.WARNING)  # uma linha por requisição

    api = ApiClient(args.api_url or DashboardSettings().api_url)
    models = api.sync_models()
    if not models:
        logger.error("Nenhum modelo com amostra de referência. Rode o treino primeiro.")
        return 1
    model = max(models, key=lambda m: m["version"])  # o mais recente
    logger.info("Modelo %s (id %s)", model["version"], model["id"])

    if args.reset:
        for batch in api.list_batches(model["id"]):
            api.delete_batch(batch["id"])
        logger.info("Lotes anteriores apagados.")

    data = add_period_columns(load_bank_marketing(args.data))
    production = data[data["period"] > model["reference_period_end"]]
    for period, month in production.groupby("period", sort=True):
        batch = month.drop(columns=list(PERIOD_COLUMNS))
        if args.unlabeled_from and period >= args.unlabeled_from:
            batch = batch.drop(columns=TARGET_COLUMN)
        content = batch.to_csv(sep=";", index=False).encode("utf-8")
        try:
            result = api.upload_batch(model["id"], f"{period}.csv", content, label=str(period))
        except ApiError as exc:
            logger.error("%s: %s %s", period, exc.detail, exc.errors)
            return 1
        report = result["report"]
        logger.info(
            "%s: %4d linhas, %2d features com drift, PSI %.2f, AUC %s, alertas %s",
            period,
            result["n_rows"],
            report["n_drifted_features"],
            report["prediction_psi"],
            "sem rótulos" if report["roc_auc"] is None else f"{report['roc_auc']:.3f}",
            result["alert_counts"],
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
