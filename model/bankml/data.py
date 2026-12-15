"""Carregamento e limpeza da base Bank Marketing (UCI).

A base original usa ';' como separador e alguns nomes com ponto (emp.var.rate),
que são chatos de usar em Python e em JSON. Aqui eu padronizo tudo em snake_case,
e esses mesmos nomes são os campos que a API recebe.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# Renomeio só o que tem ponto. O resto da base já vem com nome decente.
COLUMN_RENAMES = {
    "emp.var.rate": "emp_var_rate",
    "cons.price.idx": "cons_price_idx",
    "cons.conf.idx": "cons_conf_idx",
    "nr.employed": "nr_employed",
}

CATEGORICAL_COLUMNS = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "day_of_week",
    "poutcome",
]

NUMERIC_COLUMNS = [
    "age",
    "campaign",
    "pdays",
    "previous",
    "emp_var_rate",
    "cons_price_idx",
    "cons_conf_idx",
    "euribor3m",
    "nr_employed",
]

FEATURE_COLUMNS = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS
TARGET = "y"


def load_raw(path: str | Path, sep: str = ";") -> pd.DataFrame:
    """Lê o CSV cru e já renomeia as colunas."""
    df = pd.read_csv(path, sep=sep)
    return df.rename(columns=COLUMN_RENAMES)


def clean(df: pd.DataFrame, drop_columns: list[str] | None = None) -> pd.DataFrame:
    """Limpeza mínima: removo colunas proibidas, duplicatas e converto o alvo pra 0/1.

    Os valores 'unknown' eu NÃO trato como faltante. Na EDA, "não sei se tem default"
    se comportou diferente de "não tem default", então mantenho como categoria própria.
    """
    out = df.drop(columns=[c for c in (drop_columns or []) if c in df.columns])
    out = out.drop_duplicates().reset_index(drop=True)

    if TARGET in out.columns:
        out[TARGET] = (out[TARGET].astype(str).str.strip().str.lower() == "yes").astype(int)

    return out


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separa features do alvo, garantindo a ordem das colunas."""
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Colunas faltando na base: {missing}")
    return df[FEATURE_COLUMNS].copy(), df[TARGET].copy()
