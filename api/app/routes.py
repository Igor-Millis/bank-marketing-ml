"""Endpoints da API. Tudo sob /v1 pra eu poder evoluir sem quebrar quem já usa."""

from __future__ import annotations

import time

from fastapi import APIRouter

from app.predictor import ModelNotLoadedError, predictor
from app.schemas import BatchRequest, BatchResponse, Customer, Health, Prediction

router = APIRouter(prefix="/v1")

_STARTED_AT = time.monotonic()


@router.get("/health", response_model=Health, tags=["infra"])
def health() -> Health:
    """Usado pelo healthcheck do Docker e pela web app antes de chamar o modelo."""
    return Health(
        status="ok" if predictor.is_loaded else "degraded",
        model_loaded=predictor.is_loaded,
        model_version=predictor.metadata.get("model_version"),
        uptime_seconds=round(time.monotonic() - _STARTED_AT, 1),
    )


@router.get("/model/info", tags=["modelo"])
def model_info() -> dict:
    """Devolve os metadados do treino: métricas, threshold, importâncias e
    os valores aceitos em cada campo (a web app monta o formulário com isso)."""
    if not predictor.is_loaded:
        raise ModelNotLoadedError("Modelo não carregado")
    return predictor.metadata


@router.post("/predict", response_model=Prediction, tags=["predição"])
def predict_one(customer: Customer) -> Prediction:
    """Probabilidade de UM cliente aceitar o depósito a prazo."""
    result = predictor.predict([customer.model_dump()])[0]
    return Prediction(**result)


@router.post("/predict/batch", response_model=BatchResponse, tags=["predição"])
def predict_batch(body: BatchRequest) -> BatchResponse:
    """Até 1000 clientes por chamada. A ordem da resposta é a mesma da entrada."""
    results = predictor.predict([c.model_dump() for c in body.customers])
    probs = [r["probability"] for r in results]
    return BatchResponse(
        predictions=[Prediction(**r) for r in results],
        summary={
            "total": len(results),
            "predicted_yes": sum(r["will_subscribe"] for r in results),
            "mean_probability": round(sum(probs) / len(probs), 4),
        },
    )
