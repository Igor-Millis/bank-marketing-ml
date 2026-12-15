"""Testes do cliente HTTP da web app.

Uso o httpx.MockTransport: as respostas da API são simuladas, então dá pra
testar os casos de erro (API fora, 422, 503) sem subir nada.
"""

from __future__ import annotations

import json

import httpx
import pytest

from client import BATCH_LIMIT, ApiClient, ApiError


def make_client(handler) -> ApiClient:
    return ApiClient(base_url="http://api.test", transport=httpx.MockTransport(handler))


def test_health_ok():
    c = make_client(lambda req: httpx.Response(200, json={"status": "ok", "model_loaded": True}))
    assert c.is_up() is True


def test_is_up_false_when_api_is_down():
    def boom(req):
        raise httpx.ConnectError("recusado", request=req)

    assert make_client(boom).is_up() is False


def test_connect_error_has_friendly_message():
    def boom(req):
        raise httpx.ConnectError("recusado", request=req)

    with pytest.raises(ApiError, match="Não consegui conectar"):
        make_client(boom).predict({"age": 30})


def test_validation_error_lists_fields():
    body = {"detail": "Dados inválidos", "errors": [{"field": "age", "message": "too small"}]}
    c = make_client(lambda req: httpx.Response(422, json=body))
    with pytest.raises(ApiError, match="age: too small"):
        c.predict({"age": 1})


def test_model_not_loaded():
    c = make_client(lambda req: httpx.Response(503, json={"detail": "x"}))
    with pytest.raises(ApiError, match="modelo não foi carregado"):
        c.model_info()


def test_predict_many_splits_in_chunks_and_keeps_order():
    calls = []

    def handler(req):
        customers = json.loads(req.content)["customers"]
        calls.append(len(customers))
        preds = [{"probability": c["i"] / 10_000} for c in customers]
        return httpx.Response(200, json={"predictions": preds, "summary": {}})

    data = [{"i": i} for i in range(2500)]
    out = make_client(handler).predict_many(data)

    assert calls == [BATCH_LIMIT, BATCH_LIMIT, 500]
    assert [p["probability"] for p in out] == [i / 10_000 for i in range(2500)]


def test_api_url_comes_from_env(monkeypatch):
    monkeypatch.setenv("API_URL", "http://minha-api:9000/")
    assert ApiClient().base_url == "http://minha-api:9000"
