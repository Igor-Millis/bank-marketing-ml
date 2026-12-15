"""Pré-processamento e engenharia de atributos.

Uma decisão importante: aqui eu só uso transformadores nativos do scikit-learn.
Assim o pipeline salvo em .joblib pode ser carregado pela API sem ela precisar
importar nenhum código meu. A API só precisa do scikit-learn instalado.
"""

from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from bankml.data import CATEGORICAL_COLUMNS

# pdays = dias desde o último contato de uma campanha anterior.
# O valor 999 quer dizer "nunca foi contatado", ou seja, não é um número de verdade.
# Com o SimpleImputer eu troco o 999 por 0 e, com add_indicator=True, ganho de brinde
# uma coluna binária "nunca foi contatado antes". Uma linha resolve as duas coisas.
PDAYS_NEVER_CONTACTED = 999

# campaign (quantas ligações nesta campanha) tem cauda bem longa: tem cliente com 40+ ligações.
# O log1p achata essa cauda e ajuda principalmente a regressão logística.
LOG_COLUMNS = ["campaign", "previous"]

# Indicadores macroeconômicos e idade: só padronizo.
PLAIN_NUMERIC = ["age", "emp_var_rate", "cons_price_idx", "cons_conf_idx", "euribor3m", "nr_employed"]


def build_preprocessor() -> ColumnTransformer:
    pdays_pipe = Pipeline(
        steps=[
            (
                "never_contacted",
                SimpleImputer(
                    missing_values=PDAYS_NEVER_CONTACTED,
                    strategy="constant",
                    fill_value=0,
                    add_indicator=True,
                    # Sem isso, se a amostra de treino só tiver 999 (acontece nas
                    # primeiras linhas da base, todas de maio/2008), o imputer
                    # descarta a coluna e o pipeline muda de formato. Um teste me pegou nisso.
                    keep_empty_features=True,
                ),
            ),
            ("scale", StandardScaler()),
        ]
    )

    log_pipe = Pipeline(
        steps=[
            ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("pdays", pdays_pipe, ["pdays"]),
            ("log", log_pipe, LOG_COLUMNS),
            ("num", StandardScaler(), PLAIN_NUMERIC),
            # handle_unknown="ignore": se a API receber uma categoria que o modelo
            # nunca viu, ela vira um vetor de zeros em vez de quebrar a predição.
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_COLUMNS,
            ),
        ],
        verbose_feature_names_out=False,
    )
