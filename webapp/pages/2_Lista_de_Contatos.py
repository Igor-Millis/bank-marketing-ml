"""Predição em lote: sobe um CSV e recebe a fila de ligações priorizada."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from client import ApiError
from ui import (
    AMBER, PROPENSITY_COLORS, TEAL, footer, get_client, hero, label,
    require_api, section, setup_page, stats,
)

setup_page("lista de contatos")
info = require_api()
FEATURES = info["feature_schema"]["order"]
SAMPLE = Path(__file__).resolve().parents[1] / "exemplo_contatos.csv"

hero(
    "02 · lista de contatos",
    "A fila de ligações, <em>já priorizada</em>",
    "Suba um CSV com os clientes da campanha. Cada linha vai pra API, recebe um score, "
    "e a lista volta ordenada de quem tem mais chance de aceitar pra quem tem menos.",
)


def read_csv(raw: bytes) -> pd.DataFrame:
    # Aceito ; (padrão da base original) ou , (padrão do Excel em inglês).
    # O sep=None faz o pandas descobrir sozinho qual é.
    df = pd.read_csv(io.BytesIO(raw), sep=None, engine="python")
    return df.rename(columns={"emp.var.rate": "emp_var_rate", "cons.price.idx": "cons_price_idx",
                              "cons.conf.idx": "cons_conf_idx", "nr.employed": "nr_employed"})


up_col, info_col = st.columns([1.3, 1], gap="large")
with up_col:
    uploaded = st.file_uploader("arquivo csv", type=["csv"])
    use_sample = st.button("ou usar o arquivo de exemplo (200 clientes)", use_container_width=True)
with info_col:
    st.markdown(
        "<span class='im-label'>formato esperado</span>"
        "<div class='im-muted' style='font-size:14px'>Uma linha por cliente, com as colunas da base original "
        "(separador <code>;</code> ou <code>,</code>). Colunas a mais, como um ID do cliente, são mantidas no resultado. "
        "Se vier a <code>duration</code>, eu ignoro.</div>",
        unsafe_allow_html=True,
    )
    with open(SAMPLE, "rb") as f:
        st.download_button("baixar modelo de CSV", f.read(), file_name="exemplo_contatos.csv",
                           mime="text/csv", use_container_width=True)

# Guardo o arquivo na sessão: sem isso, qualquer clique (ex.: no filtro) faria o Streamlit
# "esquecer" o exemplo e recalcular tudo.
if use_sample:
    st.session_state["batch_raw"] = SAMPLE.read_bytes()
elif uploaded is not None:
    st.session_state["batch_raw"] = uploaded.getvalue()

raw = st.session_state.get("batch_raw")
if raw is None:
    footer()
    st.stop()

df = read_csv(raw)
missing = [c for c in FEATURES if c not in df.columns]
if missing:
    st.error(f"Faltam colunas no arquivo: {', '.join(missing)}")
    st.stop()


@st.cache_data(show_spinner=False)
def score(records: tuple) -> list[dict]:
    # cache pelo conteúdo: subir o mesmo arquivo de novo não chama a API outra vez
    return get_client().predict_many([dict(r) for r in records])


records = tuple(tuple(r.items()) for r in df[FEATURES].to_dict(orient="records"))
try:
    with st.spinner(f"Calculando score de {len(df):,} clientes…"):
        preds = score(records)
except ApiError as exc:
    st.error(str(exc))
    st.stop()

out = df.copy()
out["probabilidade"] = [p["probability"] for p in preds]
out["propensao"] = [p["propensity"] for p in preds]
out["priorizar"] = [p["will_subscribe"] for p in preds]
out = out.sort_values("probabilidade", ascending=False).reset_index(drop=True)
out.insert(0, "fila", range(1, len(out) + 1))

n = len(out)
n_yes = int(out["priorizar"].sum())
expected = out["probabilidade"].sum()
top_n = max(1, round(n * 0.2))
share_top = out["probabilidade"].head(top_n).sum() / expected

st.write("")
stats([
    ("clientes na lista", f"{n:,}".replace(",", "."), "linhas do arquivo", ""),
    ("para priorizar", f"{n_yes}", f"{n_yes / n:.0%} acima do corte", "accent"),
    ("aceites esperados", f"{expected:.0f}", "soma das probabilidades", ""),
    ("concentração no top 20%", f"{share_top:.0%}", f"dos aceites esperados em {top_n} ligações", "signal"),
])

chart_col, table_col = st.columns([1, 1.5], gap="large")
with chart_col:
    section("distribuição", "Onde está cada cliente")
    fig = go.Figure(go.Histogram(x=out["probabilidade"] * 100, nbinsx=30, marker_color=TEAL,
                                 marker_line=dict(color="#0b0e11", width=1), opacity=0.9,
                                 hovertemplate="%{x:.0f}%: %{y} clientes<extra></extra>"))
    fig.add_vline(x=info["threshold"] * 100, line=dict(color=AMBER, width=1.5, dash="dot"),
                  annotation_text="corte", annotation_font=dict(color=AMBER, family="Geist Mono", size=11))
    fig.update_layout(height=330, bargap=0.05, xaxis=dict(title="probabilidade de aceite", ticksuffix="%"),
                      yaxis=dict(title="clientes", gridcolor="rgba(255,255,255,.05)"))
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    counts = out["propensao"].value_counts()
    bar = go.Figure()
    for prop in ["alta", "média", "baixa"]:
        bar.add_trace(go.Bar(y=[""], x=[counts.get(prop, 0)], name=prop, orientation="h",
                             marker_color=PROPENSITY_COLORS[prop], text=[counts.get(prop, 0)],
                             textposition="inside", textfont=dict(family="Geist Mono", color="#0b0e11")))
    bar.update_layout(barmode="stack", height=110, showlegend=True, margin=dict(t=10, b=10, l=0, r=0),
                      legend=dict(orientation="h", y=-0.4), xaxis=dict(visible=False), yaxis=dict(visible=False))
    st.plotly_chart(bar, use_container_width=True, config={"displayModeBar": False})

with table_col:
    section("fila", "Quem ligar primeiro")
    only_top = st.toggle("mostrar só quem está acima do corte", value=False)
    view = out[out["priorizar"]] if only_top else out
    show_cols = ["fila", "probabilidade", "propensao"] + [c for c in df.columns if c not in FEATURES][:2] + [
        "age", "job", "contact", "poutcome", "campaign"]
    pretty = view[show_cols].copy()
    for c in ["job", "contact", "poutcome"]:
        pretty[c] = pretty[c].map(label)
    st.dataframe(
        pretty,
        hide_index=True,
        use_container_width=True,
        height=400,
        column_config={
            "fila": st.column_config.NumberColumn("#", width="small"),
            "probabilidade": st.column_config.ProgressColumn("probabilidade", format="percent",
                                                             min_value=0, max_value=1),
            "propensao": "propensão", "age": "idade", "job": "profissão", "contact": "canal",
            "poutcome": "campanha anterior", "campaign": "contatos",
        },
    )
    st.download_button(
        "baixar fila priorizada (csv) →",
        out.to_csv(index=False, sep=";").encode("utf-8-sig"),  # utf-8-sig: abre certinho no Excel
        file_name="fila_priorizada.csv",
        mime="text/csv",
        type="primary",
        use_container_width=True,
    )

footer()
