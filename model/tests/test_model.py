"""Testes do módulo de ML.

O treino completo é testado com uma amostra de 3 mil linhas, que roda em segundos.
O objetivo aqui não é medir a qualidade do modelo (isso é o relatório de treino),
e sim garantir que o fluxo não quebra e que as regras que eu defini continuam valendo.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from bankml.data import CATEGORICAL_COLUMNS, FEATURE_COLUMNS, clean, load_raw, split_xy
from bankml.features import build_preprocessor
from bankml.train import best_f1_threshold, lift_table, train

MODEL_DIR = Path(__file__).resolve().parents[1]
DATA = MODEL_DIR / "data" / "bank-additional-full.csv"


@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    return load_raw(DATA).head(2000)


# ------------------------------------------------------------------ dados
def test_columns_are_renamed_to_snake_case(raw):
    assert "emp_var_rate" in raw.columns
    assert not any("." in c for c in raw.columns)


def test_clean_drops_leakage_and_encodes_target(raw):
    df = clean(raw, drop_columns=["duration"])
    assert "duration" not in df.columns
    assert set(df["y"].unique()) <= {0, 1}


def test_clean_removes_duplicates():
    df = pd.DataFrame({"a": [1, 1, 2], "y": ["yes", "yes", "no"]})
    out = clean(df)
    assert len(out) == 2
    assert out["y"].tolist() == [1, 0]


def test_split_xy_complains_about_missing_columns(raw):
    with pytest.raises(ValueError, match="faltando"):
        split_xy(clean(raw).drop(columns=["age"]))


# --------------------------------------------------------------- features
def test_preprocessor_creates_never_contacted_flag(raw):
    X, _ = split_xy(clean(raw, ["duration"]))
    prep = build_preprocessor().fit(X)
    names = list(prep.get_feature_names_out())
    # O SimpleImputer(add_indicator=True) cria a coluna "missingindicator_pdays"
    assert any("missingindicator_pdays" in n for n in names)
    assert "pdays" in names


def test_preprocessor_ignores_unknown_categories(raw):
    X, _ = split_xy(clean(raw, ["duration"]))
    prep = build_preprocessor().fit(X)
    novo = X.head(1).copy()
    novo["job"] = "astronauta"
    out = prep.transform(novo)
    assert out.shape[1] == prep.transform(X.head(1)).shape[1]
    assert np.isfinite(out).all()


def test_all_categoricals_are_encoded(raw):
    X, _ = split_xy(clean(raw, ["duration"]))
    names = build_preprocessor().fit(X).get_feature_names_out()
    for col in CATEGORICAL_COLUMNS:
        assert any(n.startswith(f"{col}_") for n in names), col


# ----------------------------------------------------- threshold e lift
def test_best_f1_threshold_on_toy_example():
    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.35, 0.9])
    # Cortando em 0.35, eu acerto os dois positivos sem nenhum falso positivo
    assert best_f1_threshold(y, p) == pytest.approx(0.35)


def test_lift_table_perfect_model():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    p = np.linspace(1, 0, 10)  # os dois positivos têm os maiores scores
    top20 = lift_table(y, p, steps=(0.2,))[0]
    assert top20["positives_captured_pct"] == 100.0
    assert top20["conversion_rate_pct"] == 100.0


# ------------------------------------------------------------ treino e2e
def test_training_end_to_end(tmp_path):
    meta = train(MODEL_DIR / "config.yaml", output_dir=tmp_path, sample=3000)

    assert (tmp_path / "model.joblib").exists()
    saved = json.loads((tmp_path / "metadata.json").read_text(encoding="utf-8"))
    assert saved["model_name"] == meta["model_name"]
    assert saved["model_name"] in {"logistic_regression", "hist_gradient_boosting"}
    assert 0 < saved["threshold"] < 1
    assert "duration" not in saved["feature_schema"]["order"]

    # Mesmo com pouca amostra, o modelo tem que ser melhor que um chute
    assert saved["metrics_test"]["roc_auc"] > 0.6

    # O pipeline salvo funciona sozinho a partir do DataFrame cru
    pipe = joblib.load(tmp_path / "model.joblib")
    X, _ = split_xy(clean(load_raw(DATA).head(5), ["duration"]))
    proba = pipe.predict_proba(X[FEATURE_COLUMNS])[:, 1]
    assert ((proba >= 0) & (proba <= 1)).all()
