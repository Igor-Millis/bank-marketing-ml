# Para quem ligar primeiro? — Propensão em telemarketing bancário

**App no ar:** https://bank-marketing-ml-7qvo.onrender.com (plano grátis do Render: a primeira visita pode levar ~1 min para acordar o servidor)

Modelo de machine learning que ordena uma lista de clientes pela chance de aceitarem um
depósito a prazo. Ele roda por trás de uma **API REST (FastAPI)** e de uma **web app (Streamlit)**, e
cada camada fica no seu próprio container.

> Na base usada, só **11,7%** dos clientes aceitam. Ordenando a lista pelo score do modelo,
> ligar para **20% dos clientes alcança 64% de todos os aceites**, e a conversão sobe de 11,7% para **37%**.

| | Teste (7.881 clientes) |
|---|---|
| ROC-AUC | **0,798** |
| PR-AUC | **0,490** (aleatório ≈ 0,117) |
| Recall / Precisão | 52% / 48% (threshold 0,265) |
| Top 20% da lista | 64% dos aceites, conversão de 37% |

---

## Por que esse projeto

Eu queria um projeto de ponta a ponta que não parasse no notebook: treinar, empacotar, servir
e entregar uma interface que alguém de negócio consiga usar. Escolhi telemarketing bancário
porque o problema é bem concreto. Toda ligação custa dinheiro, e a pergunta "pra quem ligar primeiro?"
tem resposta mensurável.

## Arquitetura

```
┌──────────────┐  model.joblib  ┌──────────────┐     HTTP      ┌──────────────┐
│    model     │ ─────────────> │     api      │ <──────────── │    webapp    │
│ scikit-learn │    (volume)    │   FastAPI    │   /v1/...     │  Streamlit   │
│ treina e sai │                │   :8000      │               │   :8501      │
└──────────────┘                └──────────────┘               └──────────────┘
```

- **model/**: carrega e limpa a base, compara regressão logística e gradient boosting, ajusta o
  threshold, mede tudo no teste e salva o pipeline + `metadata.json`.
- **api/**: carrega o pipeline uma vez no startup, valida a entrada com Pydantic e expõe predição
  individual, predição em lote, health check e as informações do modelo.
- **webapp/**: três páginas (cliente individual, lista de contatos via CSV e painel do modelo). Ela
  nunca toca no modelo: tudo passa pela API.

## Decisões que eu tomei (e por quê)

**1. Tirei a coluna `duration`.** É a duração da ligação, a variável mais "preditiva" da base.
Só que ela só existe *depois* que a ligação acontece. Com ela, qualquer modelo passa de 0,9 de AUC e
não serve pra nada na prática. Sem ela, as métricas são mais baixas, mas são honestas.

**2. PR-AUC como critério, não acurácia.** Com 88% de "não", um modelo que sempre diz "não" tem 88%
de acurácia. O PR-AUC olha justamente pra classe rara.

**3. Threshold ajustado na validação.** O corte padrão de 0,5 dava recall de só 28%. Escolhendo o corte
que maximiza o F1 *na validação* (0,265), o recall vai pra 52% no teste. O teste nunca é usado pra
escolher nada.

**4. Só transformadores nativos do scikit-learn no pipeline.** O `pdays = 999` ("nunca contatado")
vira flag com `SimpleImputer(add_indicator=True)`, e o log de `campaign` é um `FunctionTransformer`.
Assim o `.joblib` carrega na API sem depender do meu código.

**5. A web app monta o formulário a partir da API.** As categorias e faixas de cada campo vêm do
`/v1/model/info`. Se eu retreinar com dados novos, a interface acompanha sozinha.

## O que o modelo aprendeu

As variáveis que mais pesam (importância por permutação no teste) são **macroeconômicas**:
número de empregados, variação do emprego e Euribor. Depois vem o **histórico de contato**.
Faz sentido: em 2009–2010, com juros baixos e economia em crise, o depósito garantido ficou bem mais
atraente, e as campanhas converteram mais. Perfil (idade, profissão, escolaridade) pesa menos
do que eu esperava.

## Como rodar

### Com Docker (recomendado)

```bash
docker compose up --build
```

- Web app: http://localhost:8501
- API (Swagger): http://localhost:8000/docs

O container `model` treina e encerra, a `api` só sobe depois que o modelo existe e a `webapp` só sobe
depois que a API responde ao health check.

### Sem Docker

```bash
python -m venv .venv && source .venv/bin/activate   # no Windows: .venv\Scripts\activate
pip install -r model/requirements.txt -r api/requirements.txt -r webapp/requirements.txt

cd model && python -m bankml.train && cd ..                              # treina (~1 min)
cd api && MODEL_DIR=../model/artifacts uvicorn app.main:app --port 8000   # terminal 1
cd webapp && API_URL=http://localhost:8000 streamlit run Home.py          # terminal 2
```

### Produção (um container só)

O `Dockerfile` da raiz junta as três camadas numa imagem só: treina no build, sobe a API em
`127.0.0.1:8000` e expõe o Streamlit na porta definida por `PORT` (7860 por padrão). É essa imagem que roda em produção
no Render, configurado pelo `render.yaml`.

## Usando a API

```bash
curl -X POST http://localhost:8000/v1/predict \
  -H "Content-Type: application/json" \
  -d '{"age": 35, "job": "admin.", "marital": "married", "education": "university.degree",
       "default": "no", "housing": "yes", "loan": "no", "contact": "cellular",
       "month": "may", "day_of_week": "thu", "campaign": 1, "pdays": 999, "previous": 0,
       "poutcome": "nonexistent", "emp_var_rate": -1.8, "cons_price_idx": 92.893,
       "cons_conf_idx": -46.2, "euribor3m": 1.299, "nr_employed": 5099.1}'
```

```json
{"probability": 0.0802, "will_subscribe": false, "propensity": "baixa", "threshold": 0.2648}
```

| Método | Rota | O que faz |
|---|---|---|
| `GET` | `/v1/health` | status e se o modelo está carregado |
| `GET` | `/v1/model/info` | métricas, threshold, importâncias e valores aceitos |
| `POST` | `/v1/predict` | um cliente |
| `POST` | `/v1/predict/batch` | até 1000 clientes, mantendo a ordem |

Entradas inválidas (idade 5, profissão inexistente, campo a mais como `duration`) voltam com
**422** e a lista de campos com problema. Cada resposta traz `X-Request-ID` e `X-Process-Time-ms`.

## Testes

```bash
cd model  && pytest -q   # 10 testes: limpeza, features, threshold, lift, treino ponta a ponta
cd api    && pytest -q   # 16 testes: endpoints, validação, limites do lote, sanidade do modelo
cd webapp && pytest -q   # 7 testes: cliente HTTP com respostas simuladas (API fora, 422, 503, lotes)
```

Um desses testes pegou um bug de verdade: numa amostra em que todo mundo tem `pdays = 999`,
o imputer descartava a coluna e o pipeline mudava de formato. Resolvi com `keep_empty_features=True`.

## Estrutura

```
├── model/        bankml/ (data, features, train) · config.yaml · data/ · tests/
├── api/          app/ (main, routes, schemas, predictor) · tests/
├── webapp/       Home.py · pages/ · client.py · ui.py (design system) · tests/
├── docker-compose.yml   # desenvolvimento: um container por camada
└── Dockerfile + start.sh  # produção: imagem única
```

## Dados

S. Moro, P. Cortez e P. Rita. *A Data-Driven Approach to Predict the Success of Bank Telemarketing.*
Decision Support Systems, 62:22-31, 2014.
[UCI Machine Learning Repository — Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing),
licença CC BY 4.0. Usei o arquivo `bank-additional-full.csv` (41.188 contatos, mai/2008 a nov/2010).

---

Feito por **Igor Millis**.
