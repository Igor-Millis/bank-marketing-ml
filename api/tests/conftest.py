"""Fixtures da API.

Os testes precisam de um modelo de verdade. A ordem de busca é:
1. MODEL_DIR do ambiente (no Docker, o volume com o modelo treinado);
2. ../model/artifacts, se eu já treinei localmente;
3. se nenhum existir, treino um modelo pequeno (3 mil linhas) numa pasta temporária.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

API_DIR = Path(__file__).resolve().parents[1]
MODEL_PKG_DIR = API_DIR.parent / "model"


def _resolve_model_dir(tmp_factory) -> str:
    env_dir = os.getenv("MODEL_DIR")
    if env_dir and (Path(env_dir) / "model.joblib").exists():
        return env_dir

    local = MODEL_PKG_DIR / "artifacts"
    if (local / "model.joblib").exists():
        return str(local)

    sys.path.insert(0, str(MODEL_PKG_DIR))
    from bankml.train import train  # noqa: E402

    out = tmp_factory.mktemp("artifacts")
    train(MODEL_PKG_DIR / "config.yaml", output_dir=out, sample=3000)
    return str(out)


@pytest.fixture(scope="session")
def client(tmp_path_factory):
    os.environ["MODEL_DIR"] = _resolve_model_dir(tmp_path_factory)
    from app.main import app

    with TestClient(app) as c:  # o "with" dispara o lifespan (carrega o modelo)
        yield c


@pytest.fixture
def customer() -> dict:
    """Um cliente válido que eu reaproveito e vou alterando em cada teste."""
    return {
        "age": 35, "job": "admin.", "marital": "married", "education": "university.degree",
        "default": "no", "housing": "yes", "loan": "no", "contact": "cellular",
        "month": "may", "day_of_week": "thu", "campaign": 1, "pdays": 999, "previous": 0,
        "poutcome": "nonexistent", "emp_var_rate": -1.8, "cons_price_idx": 92.893,
        "cons_conf_idx": -46.2, "euribor3m": 1.299, "nr_employed": 5099.1,
    }
