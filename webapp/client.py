"""Cliente HTTP da API.

A web app nunca carrega o modelo direto, ela só conversa com a API. Isso mantém
as camadas separadas: dá pra trocar o modelo sem mexer na interface e vice-versa.
"""

from __future__ import annotations

import os
from typing import Any

import httpx

DEFAULT_API_URL = "http://localhost:8000"
BATCH_LIMIT = 1000  # tem que bater com o max_length da API


class ApiError(Exception):
    """Erro com mensagem já pronta pra mostrar na tela."""


class ApiClient:
    def __init__(self, base_url: str | None = None, timeout: float = 30.0,
                 transport: httpx.BaseTransport | None = None) -> None:
        # `transport` só existe pros testes (httpx.MockTransport), assim não preciso subir a API.
        self.base_url = (base_url or os.getenv("API_URL", DEFAULT_API_URL)).rstrip("/")
        self._http = httpx.Client(base_url=self.base_url, timeout=timeout, transport=transport)

    # ------------------------------------------------------------- interno
    def _request(self, method: str, path: str, **kwargs) -> Any:
        try:
            r = self._http.request(method, path, **kwargs)
        except httpx.ConnectError as exc:
            raise ApiError(f"Não consegui conectar na API em {self.base_url}. Ela está no ar?") from exc
        except httpx.TimeoutException as exc:
            raise ApiError("A API demorou demais pra responder. Tente de novo.") from exc

        if r.status_code == 422:
            errors = r.json().get("errors", [])
            detail = "; ".join(f"{e['field']}: {e['message']}" for e in errors) or r.text
            raise ApiError(f"Dados inválidos → {detail}")
        if r.status_code == 503:
            raise ApiError("A API está no ar, mas o modelo não foi carregado.")
        if r.status_code >= 400:
            raise ApiError(f"Erro {r.status_code} na API.")
        return r.json()

    # -------------------------------------------------------------- público
    def health(self) -> dict:
        return self._request("GET", "/v1/health")

    def is_up(self) -> bool:
        try:
            return self.health().get("model_loaded", False)
        except ApiError:
            return False

    def model_info(self) -> dict:
        return self._request("GET", "/v1/model/info")

    def predict(self, customer: dict) -> dict:
        return self._request("POST", "/v1/predict", json=customer)

    def predict_many(self, customers: list[dict]) -> list[dict]:
        """Manda em pedaços de 1000 (limite da API) e junta tudo na mesma ordem."""
        results: list[dict] = []
        for start in range(0, len(customers), BATCH_LIMIT):
            chunk = customers[start:start + BATCH_LIMIT]
            body = self._request("POST", "/v1/predict/batch", json={"customers": chunk})
            results.extend(body["predictions"])
        return results
