"""Página inicial da web app.

Rodar localmente (de dentro de webapp/):
    API_URL=http://localhost:8000 streamlit run Home.py
"""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from ui import AMBER, LINE_STRONG, TEAL, TEXT_3, footer, hero, require_api, section, setup_page, stats, tags

setup_page("início")
info = require_api()

m = info["metrics_test"]
lift = info["lift"]
top20 = next(r for r in lift if r["contact_top_pct"] == 20)
base_rate = info["dataset"]["positive_rate"] * 100

hero(
    "machine learning · marketing bancário · 01",
    "Para quem <em>ligar primeiro</em>?",
    f"Numa campanha de telemarketing, só {base_rate:.1f}% dos clientes aceitam o depósito a prazo. "
    "Eu treinei um modelo que ordena a lista de contatos pela chance de aceite, "
    "e servi ele numa API pra qualquer sistema do banco poder consumir.",
)

stats([
    ("aceites alcançados", f"{top20['positives_captured_pct']:.0f}%", "ligando só p/ 20% da lista", "accent"),
    ("conversão no top 20%", f"{top20['conversion_rate_pct']:.0f}%",
     f"vs. {base_rate:.1f}% ligando p/ todos", "signal"),
    ("roc-auc", f"{m['roc_auc']:.3f}", "conjunto de teste", ""),
    ("pr-auc", f"{m['pr_auc']:.3f}", f"aleatório ≈ {base_rate / 100:.3f}", ""),
])

# ------------------------------------------------------------ curva de ganho
left, right = st.columns([1.35, 1], gap="large")
with left:
    section("curva de ganho · teste", "O modelo <em>concentra</em> os aceites no topo da fila")
    x = [0] + [r["contact_top_pct"] for r in lift]
    y = [0] + [r["positives_captured_pct"] for r in lift]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 100], y=[0, 100], mode="lines", name="lista aleatória",
                             line=dict(color=LINE_STRONG, dash="dot", width=1.5), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name="ordenado pelo modelo", fill="tonexty",
                             fillcolor="rgba(108,196,201,.08)", line=dict(color=TEAL, width=2.5, shape="spline"),
                             hovertemplate="ligando p/ %{x}% → %{y:.0f}% dos aceites<extra></extra>"))
    fig.add_trace(go.Scatter(x=[20], y=[top20["positives_captured_pct"]], mode="markers+text",
                             marker=dict(color=AMBER, size=10), showlegend=False, hoverinfo="skip",
                             text=[f"  20% → {top20['positives_captured_pct']:.0f}%"], textposition="middle right",
                             textfont=dict(family="Geist Mono", color=AMBER, size=12)))
    fig.update_layout(height=360, legend=dict(orientation="h", y=1.08, x=0),
                      xaxis=dict(title="% da lista contatada", ticksuffix="%", range=[0, 100]),
                      yaxis=dict(title="% dos aceites alcançados", ticksuffix="%", range=[0, 102]))
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

with right:
    section("o problema", "Ligar pra todo mundo <em>custa caro</em>")
    st.markdown(
        f"""
<div class='im-muted'>
Cada ligação tem custo de operador e de desgaste com o cliente. Ordenando a lista pelo score,
o time faz <b>5× menos ligações</b> e ainda alcança <b>{top20['positives_captured_pct']:.0f}%</b> de quem aceitaria.
<br><br>
Um detalhe que fez diferença: a base original tem a coluna <code>duration</code> (duração da ligação),
que sozinha "prevê" quase tudo. Só que ela só existe <em>depois</em> da ligação. Eu tirei essa coluna,
e por isso as métricas aqui são honestas e mais baixas do que em muito notebook por aí.
</div>
""",
        unsafe_allow_html=True,
    )
    st.markdown(tags(["scikit-learn", "gradient boosting", "fastapi", "pydantic", "streamlit",
                      "plotly", "docker", "pytest"]), unsafe_allow_html=True)

# ------------------------------------------------------------ navegação
st.write("")
section("explorar", "Três jeitos de usar o modelo")
cards = [
    ("pages/1_Cliente_Individual.py", "01 · cliente", "Cliente individual",
     "Monte o perfil de um cliente e veja na hora a probabilidade de aceite."),
    ("pages/2_Lista_de_Contatos.py", "02 · lote", "Lista de contatos",
     "Suba um CSV e receba a fila de ligações já priorizada, pronta pra baixar."),
    ("pages/3_Painel_do_Modelo.py", "03 · modelo", "Painel do modelo",
     "Métricas, matriz de confusão, threshold e o que mais pesa na decisão."),
]
for col, (page, eyebrow, title, desc) in zip(st.columns(3, gap="medium"), cards):
    with col:
        st.markdown(f"<div class='im-card'><span class='im-label'>{eyebrow}</span>"
                    f"<h3>{title}</h3><p>{desc}</p></div>", unsafe_allow_html=True)
        st.page_link(page, label="abrir →")

st.markdown(
    f"<div class='im-foot' style='margin-top:28px;border:none;padding:0;color:{TEXT_3}'>"
    f"modelo: {info['model_name']} v{info['model_version']} · treinado em {info['trained_at'][:10]} · "
    f"threshold {info['threshold']:.3f}</div>",
    unsafe_allow_html=True,
)
footer()
