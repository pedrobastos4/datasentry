"""Pipelines do scikit-learn: pré-processamento + modelo num objeto só.

Por que Pipeline: quando chamamos `pipeline.fit(X_train, y_train)`, o imputador,
o padronizador e o one-hot aprendem suas estatísticas (mediana, média, desvio,
categorias) **só com o treino**. Na validação, no teste e na produção, eles
apenas aplicam o que aprenderam. Isso impede o vazamento de dados por
pré-processamento.
"""

from __future__ import annotations

from sklearn.base import ClassifierMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


def build_preprocessor() -> ColumnTransformer:
    """Numéricas: mediana + indicador de ausente + padronização. Categóricas: one-hot."""
    numeric = Pipeline(
        [
            # add_indicator cria a coluna "estava ausente": para pdays, isso é
            # exatamente "nunca foi contatado antes".
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]
    )
    # handle_unknown="ignore": uma categoria nova na produção vira um vetor de
    # zeros em vez de quebrar a previsão.
    categorical = OneHotEncoder(handle_unknown="ignore")
    return ColumnTransformer(
        [
            ("numeric", numeric, make_column_selector(dtype_include="number")),
            ("categorical", categorical, make_column_selector(dtype_exclude="number")),
        ]
    )


def candidate_models(seed: int) -> dict[str, ClassifierMixin]:
    """Os três modelos comparados. `class_weight` compensa o desbalanceamento (~11% de "yes")."""
    return {
        "logistic_regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=seed
        ),
        "decision_tree": DecisionTreeClassifier(
            max_depth=6, min_samples_leaf=50, class_weight="balanced", random_state=seed
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        ),
    }


def build_pipeline(model: ClassifierMixin) -> Pipeline:
    return Pipeline([("preprocess", build_preprocessor()), ("model", model)])
