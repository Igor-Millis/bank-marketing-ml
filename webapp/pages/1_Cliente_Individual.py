"""Predição de um cliente só, com formulário."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from client import ApiError
from ui import (
    DAY_ORDER, LABELS, MONTH_ORDER, PROPENSITY_COLORS, TEXT_3,
    footer, get_client, hero, label, pill, require_api, section, setup_page, stats,
)

setup_page("cliente individual")
info = require_api()
cats = info["feature_schema"]["categorical"]

hero(
    "01 · cliente individual",
    "Qual a chance <em>deste</em> cliente aceitar?",
    "Preencha o perfil, o contexto do contato e o cenário econômico. "
    "A app manda tudo pra API, e o modelo devolve a probabilidade e a prioridade na fila.",
)

# Os indicadores macro mudam todo mês e são iguais pra todos os clientes do período.
# Deixo três cenários reais da própria base, pra ninguém ter que digitar cinco números.
SCENARIOS = {
    "expansão · 2008": dict(emp_var_rate=1.1, cons_price_idx=93.994, cons_conf_idx=-36.4,
                            euribor3m=4.857, nr_employed=5191.0),
    "crise · 2009": dict(emp_var_rate=-1.8, cons_price_idx=92.893, cons_conf_idx=-46.2,
                         euribor3m=1.299, nr_employed=5099.1),
    "juros mínimos · 2010": dict(emp_var_rate=-3.4, cons_price_idx=92.379, cons_conf_idx=-29.8,
                                 euribor3m=0.788, nr_employed=5017.5),
}


def select(col: str, options: list[str], default: str | None = None):
    idx = options.index(default) if default in options else 0
    return st.selectbox(LABELS[col], options, index=idx, format_func=label, key=col)


form_col, result_col = st.columns([1.25, 1], gap="large")

with form_col:
    with st.form("cliente", border=False):
        section("perfil", "Quem é o cliente")
        c1, c2 = st.columns(2)
        with c1:
            age = st.slider(LABELS["age"], 18, 95, 35)
            job = select("job", cats["job"], "admin.")
            marital = select("marital", cats["marital"], "married")
            education = select("education", cats["education"], "university.degree")
        with c2:
            default = select("default", cats["default"], "no")
            housing = select("housing", cats["housing"], "yes")
            loan = select("loan", cats["loan"], "no")

        section("contato", "Como e quando ligar")
        c1, c2 = st.columns(2)
        with c1:
            contact = select("contact", cats["contact"], "cellular")
            month = select("month", [m for m in MONTH_ORDER if m in cats["month"]], "may")
            day = select("day_of_week", [d for d in DAY_ORDER if d in cats["day_of_week"]], "thu")
        with c2:
            campaign = st.slider(LABELS["campaign"], 1, 20, 1)
            previous = st.slider(LABELS["previous"], 0, 7, 0)
            poutcome = select("poutcome", cats["poutcome"], "nonexistent")
        pdays_val = st.slider("Dias desde o último contato (0 = nunca contatado)", 0, 30, 0)

        section("economia", "Em que cenário")
        scenario = st.radio("Cenário macroeconômico", list(SCENARIOS), horizontal=True, index=1,
                            help="Indicadores reais de Portugal no período da base.")

        submitted = st.form_submit_button("calcular probabilidade →", type="primary", use_container_width=True)

with result_col:
    if not submitted:
        st.markdown(
            "<div class='im-card' style='margin-top:42px'><span class='im-label'>resultado</span>"
            "<h3>Aguardando o perfil</h3><p>Ajuste os campos ao lado e clique em calcular. "
            "Dica: troque <em>resultado da campanha anterior</em> pra “aceitou” e veja o que acontece.</p></div>",
            unsafe_allow_html=True,
        )
        footer()
        st.stop()

    # Na base, "nunca contatado" é pdays=999. Na interface, eu uso 0 pra isso, que é mais intuitivo.
    customer = dict(
        age=int(age), job=job, marital=marital, education=education, default=default,
        housing=housing, loan=loan, contact=contact, month=month, day_of_week=day,
        campaign=int(campaign), pdays=999 if pdays_val == 0 else int(pdays_val),
        previous=int(previous), poutcome=poutcome, **SCENARIOS[scenario],
    )

    try:
        result = get_client().predict(customer)
    except ApiError as exc:
        st.error(str(exc))
        st.stop()

    p = result["probability"]
    thr = result["threshold"]
    color = PROPENSITY_COLORS[result["propensity"]]
    base = info["dataset"]["positive_rate"]

    section("resultado", f"Propensão {pill(result['propensity'], color)}")

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=p * 100,
        number={"suffix": "%", "valueformat": ".1f", "font": {"size": 54, "color": color}},
        gauge={
            "shape": "angular",
            "axis": {"range": [0, 100], "ticksuffix": "%", "tickcolor": TEXT_3,
                     "tickfont": {"family": "Geist Mono", "size": 10}},
            "bar": {"color": color, "thickness": 0.28},
            "bgcolor": "rgba(255,255,255,.03)",
            "borderwidth": 0,
            "steps": [{"range": [0, thr * 100], "color": "rgba(255,255,255,.02)"}],
            "threshold": {"line": {"color": "#e6e8ea", "width": 2}, "thickness": 0.9, "value": thr * 100},
        },
    ))
    fig.update_layout(height=270, margin=dict(t=10, b=0, l=25, r=25))
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    stats([
        ("vs. média da base", f"{p / base:.1f}×", f"média = {base:.1%}", "accent" if p >= base else ""),
        ("corte do modelo", f"{thr:.0%}", "linha branca no gráfico", ""),
    ])

    if result["will_subscribe"]:
        st.markdown(f"<div class='im-muted'>Acima do corte. <b style='color:{color}'>Vale colocar no topo da fila.</b></div>",
                    unsafe_allow_html=True)
    else:
        st.markdown("<div class='im-muted'>Abaixo do corte. Dá pra deixar esse contato pra depois na fila.</div>",
                    unsafe_allow_html=True)

    with st.expander("ver o JSON enviado para a API"):
        st.json(customer)

footer()
