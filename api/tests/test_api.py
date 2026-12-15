"""Testes dos endpoints: caminho feliz, validação e alguns casos de borda."""

from __future__ import annotations

import pytest


# ------------------------------------------------------------------ infra
def test_health_ok(client):
    r = client.get("/v1/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_root_points_to_docs(client):
    assert "/docs" in client.get("/").json()["message"]


def test_request_id_and_timing_headers(client):
    r = client.get("/v1/health", headers={"X-Request-ID": "abc123"})
    assert r.headers["X-Request-ID"] == "abc123"
    assert float(r.headers["X-Process-Time-ms"]) >= 0


def test_model_info_has_metrics_and_schema(client):
    info = client.get("/v1/model/info").json()
    assert 0 < info["threshold"] < 1
    assert {"roc_auc", "pr_auc", "f1"} <= set(info["metrics_test"])
    assert "job" in info["feature_schema"]["categorical"]
    # duration NÃO pode estar entre as features (vazamento)
    assert "duration" not in info["feature_schema"]["order"]


# -------------------------------------------------------------- predição
def test_predict_single(client, customer):
    r = client.post("/v1/predict", json=customer)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["probability"] <= 1.0
    assert body["will_subscribe"] == (body["probability"] >= body["threshold"])
    assert body["propensity"] in {"alta", "média", "baixa"}


def test_previous_success_raises_probability(client, customer):
    """Sanidade do modelo: quem aceitou na campanha anterior (e foi contatado há
    pouco) deve ter probabilidade maior do que quem nunca foi contatado."""
    cold = client.post("/v1/predict", json=customer).json()["probability"]
    warm = dict(customer, pdays=5, previous=2, poutcome="success")
    hot = client.post("/v1/predict", json=warm).json()["probability"]
    assert hot > cold


def test_unseen_month_does_not_break(client, customer):
    # A base não tem janeiro nem fevereiro. A API aceita e o modelo ignora a categoria nova.
    r = client.post("/v1/predict", json=dict(customer, month="jan"))
    assert r.status_code == 200


def test_batch_keeps_order_and_summarizes(client, customer):
    warm = dict(customer, pdays=5, previous=2, poutcome="success")
    r = client.post("/v1/predict/batch", json={"customers": [customer, warm, customer]})
    assert r.status_code == 200
    body = r.json()
    probs = [p["probability"] for p in body["predictions"]]
    assert len(probs) == 3
    assert probs[0] == probs[2]  # mesmo cliente, mesma resposta
    assert body["summary"]["total"] == 3
    assert body["summary"]["mean_probability"] == pytest.approx(sum(probs) / 3, abs=1e-3)


# ------------------------------------------------------------- validação
@pytest.mark.parametrize(
    "field, value",
    [
        ("age", 5),               # menor que o mínimo
        ("job", "astronaut"),     # categoria inexistente
        ("campaign", 0),          # pelo menos 1 contato
        ("pdays", -1),
        ("month", "xyz"),
    ],
)
def test_invalid_values_return_422(client, customer, field, value):
    r = client.post("/v1/predict", json=dict(customer, **{field: value}))
    assert r.status_code == 422
    fields = [e["field"] for e in r.json()["errors"]]
    assert field in fields


def test_missing_field_returns_422(client, customer):
    customer.pop("age")
    assert client.post("/v1/predict", json=customer).status_code == 422


def test_extra_field_is_rejected(client, customer):
    # 'duration' é rejeitado de propósito: o modelo não usa isso
    r = client.post("/v1/predict", json=dict(customer, duration=300))
    assert r.status_code == 422


def test_batch_limits(client, customer):
    assert client.post("/v1/predict/batch", json={"customers": []}).status_code == 422
    too_many = {"customers": [customer] * 1001}
    assert client.post("/v1/predict/batch", json=too_many).status_code == 422
