"""Contratos de entrada e saída da API (Pydantic v2).

Validar na porta de entrada é o que impede um 'idade = -3' ou um mês 'xyz'
de chegar no modelo. Pra categorias eu uso Literal: se vier valor fora da lista,
quem chamou recebe um 422 explicando o que é aceito.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Job = Literal[
    "admin.", "blue-collar", "entrepreneur", "housemaid", "management", "retired",
    "self-employed", "services", "student", "technician", "unemployed", "unknown",
]
Marital = Literal["divorced", "married", "single", "unknown"]
Education = Literal[
    "basic.4y", "basic.6y", "basic.9y", "high.school", "illiterate",
    "professional.course", "university.degree", "unknown",
]
YesNoUnknown = Literal["no", "yes", "unknown"]
Contact = Literal["cellular", "telephone"]
Month = Literal["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
DayOfWeek = Literal["mon", "tue", "wed", "thu", "fri"]
PreviousOutcome = Literal["failure", "nonexistent", "success"]


class Customer(BaseModel):
    """Um cliente + o contexto da campanha no momento do contato."""

    model_config = ConfigDict(
        extra="forbid",  # campo desconhecido = erro (pega typo do cliente da API)
        json_schema_extra={
            "example": {
                "age": 35, "job": "admin.", "marital": "married", "education": "university.degree",
                "default": "no", "housing": "yes", "loan": "no", "contact": "cellular",
                "month": "may", "day_of_week": "thu", "campaign": 1, "pdays": 999, "previous": 0,
                "poutcome": "nonexistent", "emp_var_rate": -1.8, "cons_price_idx": 92.893,
                "cons_conf_idx": -46.2, "euribor3m": 1.299, "nr_employed": 5099.1,
            }
        },
    )

    # --- Perfil do cliente ---
    age: int = Field(..., ge=17, le=100, description="Idade em anos")
    job: Job
    marital: Marital
    education: Education
    default: YesNoUnknown = Field(..., description="Tem crédito em default?")
    housing: YesNoUnknown = Field(..., description="Tem financiamento imobiliário?")
    loan: YesNoUnknown = Field(..., description="Tem empréstimo pessoal?")

    # --- Contato atual ---
    contact: Contact
    month: Month
    day_of_week: DayOfWeek
    campaign: int = Field(..., ge=1, le=100, description="Nº de contatos nesta campanha (incluindo este)")

    # --- Histórico ---
    pdays: int = Field(..., ge=0, le=999, description="Dias desde o último contato anterior (999 = nunca)")
    previous: int = Field(..., ge=0, le=100, description="Nº de contatos em campanhas anteriores")
    poutcome: PreviousOutcome

    # --- Cenário macroeconômico (trimestral/mensal) ---
    emp_var_rate: float = Field(..., ge=-5, le=5, description="Variação da taxa de emprego")
    cons_price_idx: float = Field(..., ge=85, le=100, description="Índice de preços ao consumidor")
    cons_conf_idx: float = Field(..., ge=-60, le=0, description="Índice de confiança do consumidor")
    euribor3m: float = Field(..., ge=0, le=10, description="Euribor 3 meses")
    nr_employed: float = Field(..., ge=4000, le=6000, description="Nº de empregados (milhares)")


class Prediction(BaseModel):
    probability: float = Field(..., description="Probabilidade de o cliente aceitar o depósito")
    will_subscribe: bool = Field(..., description="probability >= threshold")
    propensity: Literal["alta", "média", "baixa"]
    threshold: float


class BatchRequest(BaseModel):
    # Limite de 1000 por chamada: é o suficiente pra uma lista de ligações do dia
    # e evita alguém travar a API mandando 1 milhão de linhas.
    customers: list[Customer] = Field(..., min_length=1, max_length=1000)


class BatchSummary(BaseModel):
    total: int
    predicted_yes: int
    mean_probability: float


class BatchResponse(BaseModel):
    predictions: list[Prediction]
    summary: BatchSummary


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: str | None = None
    uptime_seconds: float
