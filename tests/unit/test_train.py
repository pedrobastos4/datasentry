"""Testes do treino: vazamento de dados, uso do teste e reprodutibilidade."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from datasentry.data.bank import prepare_features
from datasentry.models.persistence import load_model, save_model
from datasentry.models.pipeline import build_pipeline, candidate_models
from datasentry.models.train import split_train_val_test, train

REFERENCE_END = "2008-12"


def test_splits_are_disjoint_and_stratified(bank_like: pd.DataFrame) -> None:
    x, y = prepare_features(bank_like.drop_duplicates())

    s = split_train_val_test(x, y, seed=0)

    train_idx, val_idx, test_idx = set(s.x_train.index), set(s.x_val.index), set(s.x_test.index)
    assert not train_idx & val_idx
    assert not train_idx & test_idx
    assert not val_idx & test_idx
    assert len(train_idx | val_idx | test_idx) == len(x)
    for part in (s.y_train, s.y_val, s.y_test):
        assert part.mean() == pytest.approx(y.mean(), abs=0.03)


def test_preprocessing_is_fitted_only_on_training_data(bank_like: pd.DataFrame) -> None:
    x, y = prepare_features(bank_like)
    s = split_train_val_test(x, y, seed=0)

    pipeline = build_pipeline(candidate_models(seed=0)["logistic_regression"])
    pipeline.fit(s.x_train, s.y_train)

    numeric = pipeline.named_steps["preprocess"].named_transformers_["numeric"]
    age_position = list(numeric.feature_names_in_).index("age")
    learned_mean = numeric.named_steps["scale"].mean_[age_position]
    assert learned_mean == pytest.approx(s.x_train["age"].mean())
    assert learned_mean != pytest.approx(x["age"].mean())


def test_training_never_sees_production_rows(bank_like: pd.DataFrame) -> None:
    result = train(bank_like, seed=0, reference_end=REFERENCE_END)

    meta = result.metadata
    assert meta["reference_period"]["end"] <= REFERENCE_END
    assert meta["production_period"]["start"] > REFERENCE_END
    split_total = sum(part["n_rows"] for part in meta["split"].values())
    assert split_total == meta["reference_period"]["n_rows"]


def test_duplicates_are_removed_before_splitting(bank_like: pd.DataFrame) -> None:
    with_dups = pd.concat([bank_like, bank_like.iloc[:5]]).sort_index(kind="stable")

    result = train(with_dups, seed=0, reference_end=REFERENCE_END)

    assert result.metadata["reference_period"]["n_duplicates_removed"] == 5


def test_leakage_columns_are_not_model_features(bank_like: pd.DataFrame) -> None:
    result = train(bank_like, seed=0, reference_end=REFERENCE_END)

    assert "duration" not in result.metadata["features"]
    assert "month" not in result.metadata["features"]
    assert "y" not in result.metadata["features"]


def test_test_set_is_evaluated_only_for_the_selected_model(bank_like: pd.DataFrame) -> None:
    result = train(bank_like, seed=0, reference_end=REFERENCE_END)

    meta = result.metadata
    assert set(meta["validation_metrics"]) == {
        "logistic_regression",
        "decision_tree",
        "random_forest",
    }
    assert "model" not in meta["test_metrics"]  # um único conjunto de métricas de teste
    best_auc = max(m["roc_auc"] for m in meta["validation_metrics"].values())
    assert meta["validation_metrics"][meta["model_name"]]["roc_auc"] == best_auc


def test_training_is_reproducible_with_same_seed(bank_like: pd.DataFrame) -> None:
    first = train(bank_like, seed=123, reference_end=REFERENCE_END)
    second = train(bank_like, seed=123, reference_end=REFERENCE_END)

    x, _ = prepare_features(bank_like)
    assert first.metadata == second.metadata
    # Tolerância mínima: a álgebra linear pode variar no último bit do float
    # (~1e-16) conforme a ordem das contas; isso não é um modelo diferente.
    np.testing.assert_allclose(
        first.model.predict_proba(x)[:, 1], second.model.predict_proba(x)[:, 1], rtol=1e-12
    )


def test_save_and_load_roundtrip(bank_like: pd.DataFrame, tmp_path: Path) -> None:
    result = train(bank_like, seed=0, reference_end=REFERENCE_END)
    x, _ = prepare_features(bank_like)

    save_model(result.model, result.metadata, tmp_path / "v1")
    loaded_model, loaded_meta = load_model(tmp_path / "v1")

    assert loaded_meta == result.metadata
    np.testing.assert_allclose(
        loaded_model.predict_proba(x)[:, 1], result.model.predict_proba(x)[:, 1], rtol=1e-12
    )


def test_main_fails_clearly_without_dataset(tmp_path: Path) -> None:
    from datasentry.models.train import main

    assert main(["--data", str(tmp_path / "nao_existe.csv")]) == 1


def test_run_saves_versioned_model_with_reference_and_metadata(
    bank_like: pd.DataFrame, tmp_path: Path
) -> None:
    from datasentry.models.persistence import load_reference_sample
    from datasentry.models.train import run

    data = tmp_path / "bank.csv"
    bank_like.to_csv(data, sep=";", index=False)

    directory = run(data, tmp_path / "artifacts", seed=0, reference_end="2008-12")

    _, metadata = load_model(directory)
    assert metadata["version"] == directory.name
    assert len(metadata["dataset"]["sha256"]) == 64
    assert metadata["dataset"]["n_rows"] == len(bank_like)
    assert "scikit-learn" in metadata["environment"]
    assert len(load_reference_sample(directory)) > 0
