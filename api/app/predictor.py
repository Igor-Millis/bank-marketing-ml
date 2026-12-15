"""Camada que conversa com o modelo.

As rotas não sabem que existe joblib nem pandas. Elas só chamam
`predictor.predict(...)`. Se um dia eu trocar o modelo por ONNX ou por um
endpoint externo, só este arquivo muda.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

logger = logging.getLogger("bankml.api")


class ModelNotLoadedError(RuntimeError):
    """A API subiu, mas o modelo não está disponível (ex.: artefato faltando)."""


class Predictor:
    def __init__(self) -> None:
        self._pipeline = None
        self._metadata: dict[str, Any] = {}

    # ------------------------------------------------------------------ load
    def load(self, model_dir: str | Path) -> None:
        model_dir = Path(model_dir)
        model_path = model_dir / "model.joblib"
        meta_path = model_dir / "metadata.json"

        if not model_path.exists():
            # Não derrubo a API: ela sobe "degradada" e o /health mostra o problema.
            # Assim fica mais fácil debugar no deploy do que com um container em loop.
            logger.error("Modelo não encontrado em %s", model_path)
            return

        self._pipeline = joblib.load(model_path)
        self._metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        logger.info(
            "Modelo carregado: %s v%s (threshold=%s)",
            self._metadata.get("model_name"),
            self._metadata.get("model_version"),
            self.threshold,
        )

    # ------------------------------------------------------------ properties
    @property
    def is_loaded(self) -> bool:
        return self._pipeline is not None

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata

    @property
    def threshold(self) -> float:
        return float(self._metadata.get("threshold", 0.5))

    @property
    def feature_order(self) -> list[str]:
        return self._metadata.get("feature_schema", {}).get("order", [])

    # --------------------------------------------------------------- predict
    def _propensity(self, p: float) -> str:
        # Três faixas simples pra quem não quer olhar número:
        # acima do threshold = alta; entre metade do threshold e ele = média; abaixo = baixa.
        if p >= self.threshold:
            return "alta"
        if p >= self.threshold / 2:
            return "média"
        return "baixa"

    def predict(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not self.is_loaded:
            raise ModelNotLoadedError("Modelo não carregado")

        df = pd.DataFrame.from_records(records)
        if self.feature_order:
            df = df[self.feature_order]  # mesma ordem de colunas do treino

        proba = self._pipeline.predict_proba(df)[:, 1]
        return [
            {
                "probability": round(float(p), 4),
                "will_subscribe": bool(p >= self.threshold),
                "propensity": self._propensity(float(p)),
                "threshold": round(self.threshold, 4),
            }
            for p in proba
        ]


# Uma instância só, carregada uma vez no startup (carregar joblib a cada request seria lento).
predictor = Predictor()
