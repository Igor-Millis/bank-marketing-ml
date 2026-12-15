"""Painel do modelo: tudo que eu mostraria numa reunião pra defender o modelo."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from ui import (
    LABELS, LINE_STRONG, TEAL, TEXT_2, TEXT_3,
    footer, hero, require_api, section, setup_page, stats,
)


def fmt(n: int) -> str:
    """Separador de milhar no padrão brasileiro: 39404 -> 39.404"""
    return f"{n:,}".replace(",", ".")


setup_page("painel do modelo")
info = require_api()
m = info["metrics_test"]
m05 = info["metrics_test_threshold_0_5"]
cm = m["confusion_matrix"]
ds = info["dataset"]

hero(
    "03 · painel do modelo",
    "O que o modelo <em>acerta</em>, onde ele erra e por quê",
    f"Métricas no conjunto de teste ({fmt(info['split_sizes']['test'])} clientes que o modelo nunca viu), "
    "comparação com o baseline, efeito do threshold e as variáveis que mais pesam.",
)

stats([
    ("roc-auc", f"{m['roc_auc']:.3f}", "separação geral entre classes", "accent"),
    ("pr-auc", f"{m['pr_auc']:.3f}", f"{m['pr_auc'] / ds['positive_rate']:.1f}× o aleatório", "accent"),
    ("precisão", f"{m['precision']:.0%}", "dos priorizados, quantos aceitam", ""),
    ("recall", f"{m['recall']:.0%}", "dos que aceitam, quantos eu pego", ""),
    ("f1", f"{m['f1']:.3f}", f"threshold = {info['threshold']:.3f}", "signal"),
])

# ------------------------------------------------- comparação de modelos
c1, c2 = st.columns(2, gap="large")
with c1:
    section("escolha do modelo · validação", "Dois candidatos, <em>um</em> vencedor")
    cands = info["candidates"]
    names = {"logistic_regression": "regressão logística", "hist_gradient_boosting": "gradient boosting"}
    fig = go.Figure()
    for metric, color in [("val_pr_auc", TEAL), ("val_roc_auc", LINE_STRONG)]:
        fig.add_trace(go.Bar(
            x=[names[k] for k in cands], y=[cands[k][metric] for k in cands],
            name=metric.replace("val_", "").replace("_", "-"), marker_color=color,
            text=[f"{cands[k][metric]:.3f}" for k in cands], textposition="outside",
            textfont=dict(family="Geist Mono", size=11, color=TEXT_2),
        ))
    fig.update_layout(barmode="group", height=330, yaxis=dict(range=[0, 1]),
                      legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    st.markdown(
        f"<div class='im-muted' style='font-size:14px'>O critério foi o <b>PR-AUC</b>, porque com só "
        f"{ds['positive_rate']:.1%} de positivos o ROC-AUC fica otimista demais. O gradient boosting ganhou por "
        f"pouco. A regressão logística continua sendo um baseline ótimo e bem mais fácil de explicar.</div>",
        unsafe_allow_html=True,
    )

# ------------------------------------------------------ matriz de confusão
with c2:
    section("matriz de confusão · teste", "Onde o modelo <em>erra</em>")
    z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
    text = [[f"{fmt(cm['tn'])}<br><span style='font-size:11px'>não ligar · certo</span>",
             f"{fmt(cm['fp'])}<br><span style='font-size:11px'>ligação perdida</span>"],
            [f"{fmt(cm['fn'])}<br><span style='font-size:11px'>aceite que escapou</span>",
             f"{fmt(cm['tp'])}<br><span style='font-size:11px'>aceite encontrado</span>"]]
    fig = go.Figure(go.Heatmap(
        z=z, x=["previsto: não", "previsto: sim"], y=["real: não", "real: sim"],
        text=text, texttemplate="%{text}",
        textfont=dict(family="Geist", size=16, color="#e6e8ea"),
        colorscale=[[0, "rgba(108,196,201,.05)"], [1, "rgba(108,196,201,.55)"]],
        showscale=False, hoverinfo="skip", xgap=3, ygap=3,
    ))
    fig.update_layout(height=330, yaxis=dict(autorange="reversed"), margin=dict(t=10, b=30, l=10, r=10))
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    st.markdown(
        f"<div class='im-muted' style='font-size:14px'>Com o corte padrão de 0,5, o recall seria só "
        f"<b>{m05['recall']:.0%}</b>. Baixando o corte pra <b>{info['threshold']:.3f}</b> (melhor F1 na validação), "
        f"ele sobe pra <b style='color:{TEAL}'>{m['recall']:.0%}</b>, e a precisão fica em {m['precision']:.0%}.</div>",
        unsafe_allow_html=True,
    )

# ------------------------------------------------------------ importância
st.write("")
c1, c2 = st.columns([1.4, 1], gap="large")
with c1:
    section("importância por permutação · teste", "O que mais <em>pesa</em> na decisão")
    imp = [r for r in info["feature_importance"] if r["importance"] > 0][:12][::-1]
    fig = go.Figure(go.Bar(
        x=[r["importance"] for r in imp], y=[LABELS.get(r["feature"], r["feature"]) for r in imp],
        orientation="h",
        error_x=dict(type="data", array=[r["std"] for r in imp], color=TEXT_3, thickness=1),
        marker_color=[TEAL if i >= len(imp) - 3 else "rgba(108,196,201,.45)" for i in range(len(imp))],
        hovertemplate="%{y}: queda de %{x:.3f} no PR-AUC<extra></extra>",
    ))
    fig.update_layout(height=430, xaxis=dict(title="queda no PR-AUC ao embaralhar a variável"),
                      yaxis=dict(tickfont=dict(family="Geist", size=12, color=TEXT_2)))
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

with c2:
    section("leitura", "O <em>momento</em> importa mais que o perfil")
    st.markdown(
        """
<div class='im-muted' style='font-size:14.5px'>
As variáveis do topo são macroeconômicas: <b>nº de empregados</b>, <b>variação do emprego</b> e
<b>euribor</b>. Faz sentido. Quando os juros caem e a economia aperta, o depósito a prazo
garantido fica mais atraente, e as campanhas de 2009–2010 converteram bem mais.
<br><br>
Logo depois vem o <b>histórico</b>: quem já foi contatado e aceitou antes tem uma chance muito maior.
Idade, profissão e escolaridade pesam menos do que eu esperava.
<br><br>
<span style='color:#e8b04b'>Cuidado:</span> importância por permutação mostra o que o modelo
<em>usa</em>, não causa e efeito. E como variáveis macro são correlacionadas entre si,
uma "rouba" importância da outra.
</div>
""",
        unsafe_allow_html=True,
    )

# ------------------------------------------------------------ ficha técnica
st.write("")
section("ficha técnica", "Como foi treinado")
s = info["split_sizes"]
st.markdown(
    f"""
<div class='im-muted' style='font-size:14px; columns: 2; column-gap: 40px'>
<b>Base:</b> {ds['name']}, {fmt(ds['rows'])} linhas após remover duplicatas.<br>
<b>Removido:</b> {', '.join(ds['dropped_columns'])} (vazamento: só existe depois da ligação).<br>
<b>Split estratificado:</b> treino {fmt(s['train'])} · validação {fmt(s['validation'])} · teste {fmt(s['test'])}.<br>
<b>Pré-processamento:</b> one-hot nas categorias; <code>pdays=999</code> vira flag "nunca contatado";
log em <code>campaign</code> e <code>previous</code>; padronização no resto.<br>
<b>Modelo:</b> {info['model_name']} v{info['model_version']} · scikit-learn {info['sklearn_version']}.<br>
<b>Threshold:</b> {info['threshold']:.4f}, escolhido na validação e nunca no teste.<br>
<b>Treinado em:</b> {info['trained_at'][:16].replace('T', ' ')} UTC.
</div>
""",
    unsafe_allow_html=True,
)
footer()
