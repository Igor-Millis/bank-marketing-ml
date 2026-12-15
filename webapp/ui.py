"""Design system da web app + coisas compartilhadas entre as páginas.

Eu quis que a app tivesse a mesma cara do meu portfólio, não a do Streamlit padrão:
fundo escuro com grade sutil, Geist no texto, Geist Mono nos rótulos e Newsreader
em itálico pra dar ênfase. As cores também são as mesmas do site.
"""

from __future__ import annotations

import html

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from client import ApiClient, ApiError

# ---------------------------------------------------------------- paleta
BG = "#0b0e11"
BG_RAISED = "#0f1317"
LINE = "#1f272e"
LINE_STRONG = "#2d3740"
TEXT = "#e6e8ea"
TEXT_2 = "#a3acb4"
TEXT_3 = "#79818a"
TEAL = "#6cc4c9"
AMBER = "#e8b04b"
CORAL = "#ec8a72"
SKY = "#82a9e6"
GREEN = "#93c48b"

PROPENSITY_COLORS = {"alta": TEAL, "média": AMBER, "baixa": TEXT_3}

# ------------------------------------------------------------------- CSS
_CSS = f"""
<style>
:root {{
  --bg:{BG}; --bg-raised:{BG_RAISED}; --line:{LINE}; --line-strong:{LINE_STRONG};
  --text:{TEXT}; --text-2:{TEXT_2}; --text-3:{TEXT_3};
  --accent:{TEAL}; --signal:{AMBER}; --coral:{CORAL};
  --f-sans:"Geist",ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif;
  --f-mono:"Geist Mono",ui-monospace,Consolas,monospace;
  --f-serif:"Newsreader",Georgia,serif;
}}

/* fundo com a grade sutil do site */
.stApp {{
  background-color: var(--bg);
  background-image:
    linear-gradient(rgba(255,255,255,.025) 1px, transparent 1px),
    linear-gradient(90deg, rgba(255,255,255,.025) 1px, transparent 1px);
  background-size: 48px 48px;
}}
/* não uso [class*="st-"] aqui: isso trocava a fonte dos ícones (Material Symbols)
   e eles apareciam como texto, tipo "keyboard_arrow_right" */
html, body, .stApp, .stMarkdown, button, input, textarea, select {{ font-family: var(--f-sans); }}
[data-testid="stIconMaterial"], .material-symbols-rounded {{ font-family: "Material Symbols Rounded" !important; }}
.block-container {{ padding-top: 2.6rem; padding-bottom: 4rem; max-width: 1180px; }}

/* some com o "jeitão" Streamlit */
header[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stToolbar"], footer, #MainMenu, [data-testid="stDecoration"] {{ display: none !important; }}

/* sidebar */
section[data-testid="stSidebar"] {{ background: var(--bg-raised); border-right: 1px solid var(--line); }}
[data-testid="stSidebarNav"] a span {{ font: 400 13px var(--f-mono); letter-spacing: .02em; text-transform: lowercase; }}
[data-testid="stSidebarNav"] a[aria-current="page"] span {{ color: var(--accent); }}

/* tipografia */
h1, h2, h3, h4 {{ font-family: var(--f-sans) !important; font-weight: 500 !important; letter-spacing: -0.02em; }}
em, .serif {{ font-family: var(--f-serif); font-style: italic; font-weight: 400; }}

.im-label {{ font: 400 12px/1.5 var(--f-mono); letter-spacing: .04em; color: var(--text-3);
            text-transform: lowercase; display: block; margin-bottom: 10px; }}
.im-label b {{ color: var(--accent); font-weight: 400; }}

.im-hero {{ border-bottom: 1px solid var(--line); padding: 8px 0 34px; margin-bottom: 34px; }}
.im-hero h1 {{ font-size: clamp(38px, 5.6vw, 68px) !important; line-height: 1.02 !important;
              letter-spacing: -0.04em !important; max-width: 15ch; margin: 14px 0 18px !important; padding: 0 !important; }}
.im-hero h1 em {{ color: var(--accent); }}
.im-hero p {{ color: var(--text-2); font-size: 17px; line-height: 1.6; max-width: 62ch; margin: 0; }}

.im-h2 {{ font-size: clamp(24px, 2.6vw, 32px); font-weight: 500; letter-spacing: -0.02em;
          margin: 8px 0 18px; color: var(--text); }}
.im-h2 em {{ color: var(--accent); }}
.im-muted {{ color: var(--text-2); line-height: 1.6; }}

/* grade de números, igual à do portfólio */
.im-stats {{ display: grid; grid-template-columns: repeat(var(--n, 4), minmax(0, 1fr));
             border-top: 1px solid var(--line); border-left: 1px solid var(--line); margin: 6px 0 26px; }}
.im-stat {{ padding: 20px 20px 22px; border-right: 1px solid var(--line); border-bottom: 1px solid var(--line);
            background: rgba(15,19,23,.6); }}
.im-stat .v {{ font-size: clamp(28px, 3vw, 40px); font-weight: 500; letter-spacing: -0.03em; color: var(--text); line-height: 1.05; }}
.im-stat .v.accent {{ color: var(--accent); }}
.im-stat .v.signal {{ color: var(--signal); }}
.im-stat .n {{ font: 400 12px/1.5 var(--f-mono); color: var(--text-3); margin-top: 8px; }}
@media (max-width: 760px) {{ .im-stats {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}

/* cards de navegação */
.im-card {{ border: 1px solid var(--line); background: rgba(15,19,23,.7); padding: 22px 22px 20px;
            border-radius: 4px; height: 100%; transition: border-color .2s; }}
.im-card:hover {{ border-color: var(--line-strong); }}
.im-card h3 {{ font-size: 20px !important; margin: 4px 0 8px !important; padding: 0 !important; }}
.im-card p {{ color: var(--text-2); font-size: 14.5px; line-height: 1.55; margin: 0; }}

.im-tags {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 14px; }}
.im-tag {{ font: 400 11px var(--f-mono); color: var(--text-2); border: 1px solid var(--line-strong);
           padding: 2px 7px; border-radius: 3px; }}

/* "pílula" de propensão */
.im-pill {{ display: inline-block; font: 500 12px var(--f-mono); letter-spacing: .06em; text-transform: uppercase;
            padding: 4px 10px; border-radius: 3px; border: 1px solid currentColor; }}

/* nota de rodapé */
.im-foot {{ border-top: 1px solid var(--line); margin-top: 48px; padding-top: 18px;
            font: 400 12px/1.6 var(--f-mono); color: var(--text-3); }}
.im-foot a {{ color: var(--text-2); }}

/* widgets do Streamlit no mesmo tom */
[data-testid="stForm"] {{ border: 1px solid var(--line); background: rgba(15,19,23,.7); border-radius: 4px; padding: 26px 26px 18px; }}
.stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {{
  border-radius: 3px; font: 500 14px var(--f-sans); letter-spacing: .01em; }}
.stFormSubmitButton > button[kind="primaryFormSubmit"], .stButton > button[kind="primary"] {{
  background: var(--accent); color: #0b0e11; border: none; }}
.stFormSubmitButton > button[kind="primaryFormSubmit"]:hover, .stButton > button[kind="primary"]:hover {{
  background: #8fd6da; color: #0b0e11; }}
label p, [data-testid="stWidgetLabel"] p {{ font: 400 12px var(--f-mono) !important; color: var(--text-3) !important;
  letter-spacing: .03em; text-transform: lowercase; }}
[data-testid="stExpander"] details {{ border: 1px solid var(--line); border-radius: 4px; background: rgba(15,19,23,.6); }}
[data-testid="stDataFrame"] {{ border: 1px solid var(--line); border-radius: 4px; }}
[data-testid="stFileUploaderDropzone"] {{ background: rgba(15,19,23,.7); border: 1px dashed var(--line-strong); }}
a {{ color: var(--accent); }}
</style>
"""


# --------------------------------------------------------- tema do Plotly
def _register_plotly_template() -> None:
    t = go.layout.Template()
    t.layout = go.Layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Geist, system-ui, sans-serif", color=TEXT_2, size=13),
        title=dict(font=dict(color=TEXT, size=15)),
        colorway=[TEAL, AMBER, CORAL, SKY, GREEN],
        xaxis=dict(gridcolor="rgba(255,255,255,.05)", zerolinecolor=LINE_STRONG, linecolor=LINE,
                   tickfont=dict(family="Geist Mono, monospace", size=11, color=TEXT_3)),
        yaxis=dict(gridcolor="rgba(255,255,255,.05)", zerolinecolor=LINE_STRONG, linecolor=LINE,
                   tickfont=dict(family="Geist Mono, monospace", size=11, color=TEXT_3)),
        hoverlabel=dict(bgcolor=BG_RAISED, bordercolor=LINE_STRONG, font=dict(family="Geist Mono", color=TEXT)),
        legend=dict(font=dict(family="Geist Mono", size=11, color=TEXT_2), bgcolor="rgba(0,0,0,0)"),
        margin=dict(t=30, r=10, b=40, l=10),
    )
    pio.templates["igor"] = t
    pio.templates.default = "igor"


_register_plotly_template()


# -------------------------------------------------------------- helpers
def setup_page(title: str) -> None:
    st.set_page_config(page_title=f"{title} · propensão bancária", page_icon="◐", layout="wide")
    # st.html injeta o HTML cru. Com st.markdown, o parser de markdown quebrava
    # alguns seletores e o CSS aparecia como texto na tela.
    st.html(_CSS)
    # Fontes: o st.html descarta <link> e @import, então elas vêm por outro caminho.
    # Geist e Geist Mono são carregadas pelo tema (.streamlit/config.toml), e a Newsreader
    # vem por esse <style> de uma linha só, que o markdown deixa passar.
    st.markdown(
        "<style>@import url('https://fonts.googleapis.com/css2?family=Newsreader:ital,opsz,wght@1,6..72,400"
        "&family=Geist:wght@400;500;600&family=Geist+Mono:wght@400;500&display=swap');</style>",
        unsafe_allow_html=True,
    )
    with st.sidebar:
        st.markdown(
            "<span class='im-label'>igor millis · <b>portfólio</b></span>"
            "<div class='im-muted' style='font-size:13px'>Modelo de propensão para telemarketing bancário. "
            "Scikit-learn → FastAPI → Streamlit.</div>",
            unsafe_allow_html=True,
        )


def hero(eyebrow: str, title_html: str, lede: str) -> None:
    st.markdown(
        f"<div class='im-hero'><span class='im-label'>{eyebrow}</span>"
        f"<h1>{title_html}</h1><p>{lede}</p></div>",
        unsafe_allow_html=True,
    )


def section(eyebrow: str, title_html: str) -> None:
    st.markdown(f"<span class='im-label'>{eyebrow}</span><div class='im-h2'>{title_html}</div>",
                unsafe_allow_html=True)


def stats(items: list[tuple[str, str, str, str]]) -> None:
    """items = [(rótulo, valor, nota, estilo)], com estilo '', 'accent' ou 'signal'."""
    cells = "".join(
        f"<div class='im-stat'><span class='im-label'>{html.escape(lbl)}</span>"
        f"<div class='v {cls}'>{val}</div><div class='n'>{html.escape(note)}</div></div>"
        for lbl, val, note, cls in items
    )
    st.markdown(f"<div class='im-stats' style='--n:{len(items)}'>{cells}</div>", unsafe_allow_html=True)


def tags(values: list[str]) -> str:
    return "<div class='im-tags'>" + "".join(f"<span class='im-tag'>{html.escape(v)}</span>" for v in values) + "</div>"


def pill(text: str, color: str) -> str:
    return f"<span class='im-pill' style='color:{color}'>{html.escape(text)}</span>"


def footer() -> None:
    st.markdown(
        "<div class='im-foot'>projeto de portfólio de igor millis · dados: moro, cortez &amp; rita (2014), "
        "<a href='https://archive.ics.uci.edu/dataset/222/bank+marketing' target='_blank'>uci bank marketing</a>, "
        "cc by 4.0</div>",
        unsafe_allow_html=True,
    )


# ------------------------------------------------------ rótulos em pt-br
# A base é portuguesa, mas os valores estão em inglês. Pra interface eu traduzo,
# e pra API mando o valor original.
LABELS = {
    "age": "Idade", "job": "Profissão", "marital": "Estado civil", "education": "Escolaridade",
    "default": "Crédito em default?", "housing": "Financiamento imobiliário?", "loan": "Empréstimo pessoal?",
    "contact": "Canal de contato", "month": "Mês do contato", "day_of_week": "Dia da semana",
    "campaign": "Contatos nesta campanha", "pdays": "Dias desde o último contato",
    "previous": "Contatos em campanhas anteriores", "poutcome": "Resultado da campanha anterior",
    "emp_var_rate": "Variação do emprego", "cons_price_idx": "Índice de preços (IPC)",
    "cons_conf_idx": "Confiança do consumidor", "euribor3m": "Euribor 3 meses",
    "nr_employed": "Nº de empregados (mil)",
}

VALUE_LABELS = {
    "admin.": "Administrativo", "blue-collar": "Operacional", "entrepreneur": "Empreendedor",
    "housemaid": "Doméstico(a)", "management": "Gestão", "retired": "Aposentado(a)",
    "self-employed": "Autônomo(a)", "services": "Serviços", "student": "Estudante",
    "technician": "Técnico(a)", "unemployed": "Desempregado(a)", "unknown": "Não informado",
    "divorced": "Divorciado(a)", "married": "Casado(a)", "single": "Solteiro(a)",
    "basic.4y": "Fundamental (4 anos)", "basic.6y": "Fundamental (6 anos)",
    "basic.9y": "Fundamental (9 anos)", "high.school": "Ensino médio", "illiterate": "Analfabeto(a)",
    "professional.course": "Curso técnico", "university.degree": "Superior",
    "no": "Não", "yes": "Sim", "cellular": "Celular", "telephone": "Telefone fixo",
    "failure": "Recusou", "nonexistent": "Não participou", "success": "Aceitou",
    "mon": "Segunda", "tue": "Terça", "wed": "Quarta", "thu": "Quinta", "fri": "Sexta",
    "jan": "Janeiro", "feb": "Fevereiro", "mar": "Março", "apr": "Abril", "may": "Maio",
    "jun": "Junho", "jul": "Julho", "aug": "Agosto", "sep": "Setembro", "oct": "Outubro",
    "nov": "Novembro", "dec": "Dezembro",
}

MONTH_ORDER = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
DAY_ORDER = ["mon", "tue", "wed", "thu", "fri"]


def label(value: str) -> str:
    return VALUE_LABELS.get(value, value)


# --------------------------------------------------------------- API
@st.cache_resource
def get_client() -> ApiClient:
    return ApiClient()


@st.cache_data(ttl=300, show_spinner=False)
def get_model_info() -> dict:
    # 5 min de cache: os metadados só mudam quando eu retreino o modelo
    return get_client().model_info()


def require_api() -> dict:
    """Para a página com uma mensagem clara se a API estiver fora."""
    try:
        return get_model_info()
    except ApiError as exc:
        st.error(str(exc))
        st.caption("Suba a API primeiro: `docker compose up` ou `uvicorn app.main:app` dentro de api/.")
        st.stop()
