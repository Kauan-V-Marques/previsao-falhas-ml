# Machine Failure Prediction (Predictive Maintenance)

![CI](https://github.com/Kauan-V-Marques/previsao-falhas-ml/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.11%20|%203.12%20|%203.13-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-2-150458?logo=pandas&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3-000000?logo=flask&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)

A **predictive maintenance** model: from the sensor readings of a milling machine (temperatures, spindle
speed, torque and tool wear) it predicts whether an operation will end in a failure, so the machine can
be stopped for maintenance **before** it breaks.

The project goes from exploratory analysis to a **validated REST API and a batch-scoring CLI** serving
the trained model, with tests, CI and a Docker image.

## Results

On the held-out test set (2,000 operations the model never saw):

| Metric | Value | |
|---|---|---|
| **Recall** | **85%** | caught 58 of the 68 failures |
| **Precision** | **91%** | only 6 false alarms in 1,932 normal operations |
| PR-AUC | 0.88 | a random guess would score 0.034 |
| ROC-AUC | 0.98 | |

| Confusion matrix | Feature importance |
|---|---|
| ![Confusion matrix](relatorio/matriz_confusao.png) | ![Permutation importance](relatorio/importancia_features.png) |

Full metrics are in [`relatorio/metricas.json`](relatorio/metricas.json) and the step-by-step analysis is
in the notebook [`notebooks/analise.ipynb`](notebooks/analise.ipynb) (written in Portuguese).

## Architecture

```mermaid
flowchart LR
    csv[(dados/ai4i2020.csv<br/>10k readings)] --> dados["falhas.dados<br/>clean, drop leakage,<br/>physics features"]
    dados --> modelo["falhas.modelo<br/>3 candidates x 5-fold CV<br/>pick by PR-AUC, F2 threshold"]
    modelo --> treinar["falhas.treinar<br/>(CLI)"]
    treinar --> pkg[(modelos/modelo.joblib<br/>pipeline + threshold + metadata)]
    treinar --> rel[(relatorio/<br/>metricas.json + charts)]
    pkg --> api["falhas.api<br/>Flask + Pydantic"]
    pkg --> prever["falhas.prever<br/>batch CSV scoring"]
    client([HTTP client]) -->|POST /prever| api
    batch([CSV of readings]) --> prever
```

## Key decisions

**1. Data leakage.** The dataset has columns that say **which** failure happened (tool wear, heat
dissipation, power, overstrain). They only exist after the failure, so using them would hand the answer
to the model. Those columns are dropped, and a test enforces it.

**2. Features from the machine's physics.** Three variables derived from the failure mechanisms ended up
among the most important ones:

| Feature | Formula | Why |
|---|---|---|
| `potencia_w` | torque × speed × 2π/60 | failures happen at very low or very high power |
| `delta_temp_k` | process T − air T | heat does not dissipate when the gap is small |
| `esforco_ferramenta` | wear × torque | a worn tool working under high load |

**3. The right metric for a rare class.** Only 3.4% of operations fail. A model that always says "no
failure" would be 96.6% accurate and useless, so models are compared by **PR-AUC** (area under the
precision-recall curve).

**4. Fair comparison.** Logistic regression, random forest and gradient boosting are compared with
**stratified 5-fold cross-validation** on the training data only. The test set is used once, at the end.

| Model | PR-AUC (cross-validation) |
|---|---|
| Random forest | **0.893** |
| Gradient boosting | 0.884 |
| Logistic regression | 0.455 |

**5. Decision threshold driven by cost.** Missing a failure (unplanned downtime) costs more than a false
alarm (an inspection). Instead of the default 0.5, the threshold maximizes **F2**, which weights recall
twice as much as precision. It landed at 0.38.

## How to run

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

python -m falhas.treinar          # train, save the model and regenerate relatorio/
flask --app falhas.api run        # API at http://localhost:5000
```

Or use the [`Makefile`](Makefile): `make install`, `make train`, `make serve`, `make predict`, `make test`,
`make lint` (run `make help` for the full list).

### API

```bash
curl -X POST localhost:5000/prever -H "Content-Type: application/json" -d @exemplos/leitura.json
```

```json
{ "falha_prevista": true, "probabilidade_falha": 0.9933, "risco": "alto" }
```

| Endpoint | Description |
|---|---|
| `POST /prever` | One reading (object) or a batch (list of up to 1,000). Returns probability, decision and risk level (`baixo` / `medio` / `alto`) |
| `GET /modelo` | Model in use, threshold, feature list, training date and test metrics |
| `GET /health` | Liveness check |

Input validation (Pydantic, strict mode):

- `tipo` must be `L`, `M` or `H`; every sensor value must be a number within a physical range
- booleans, numeric strings, `NaN`/`Infinity`, unknown fields and missing fields are rejected with
  **400** and a list of `{"campo", "erro"}`; in a batch the field name points to the bad item, e.g. `"1.torque_nm"`
- an empty list or a non-JSON body returns 400, a batch over the limit returns 413, and unknown routes
  (404) or wrong methods (405) also answer in JSON
- the model file is checked at startup: a missing, incomplete or incompatible `.joblib` fails fast with a
  message explaining how to retrain. Set the `MODELO` environment variable to serve another file

### Batch scoring CLI

```bash
python -m falhas.prever exemplos/leituras.csv -o resultado.csv
```

Accepts the column names used by the API (`tipo`, `temp_ar_k`, ...) or the original AI4I names (`Type`,
`Air temperature [K]`, ...), keeps any extra columns (such as an operation id) and appends
`probabilidade_falha`, `falha_prevista` and `risco`. Each row goes through the same validation as the API;
invalid rows are reported with their line number and nothing is scored until the file is fixed.
[`exemplos/leituras.csv`](exemplos/leituras.csv) contains 10 synthetic readings to try it.

### Docker

The model is trained during the image build, so the container starts ready to serve:

```bash
docker build -t previsao-falhas .
docker run -p 8000:8000 previsao-falhas      # gunicorn on http://localhost:8000
```

## Tests and CI

```bash
pytest                     # or: make test
pytest --cov               # with coverage
```

The 64 tests check:

- no leakage columns reach the model, and the physics features are computed correctly
- data loading errors (missing file, missing columns, missing values, invalid product type)
- threshold selection on known cases, metric edge cases and input validation of the metric functions
- that training is reproducible and the model is far better than chance
- the API responses, including every validation rule and model-package compatibility checks
- end-to-end runs of the training CLI and the batch-scoring CLI

GitHub Actions runs ruff (lint + format), the test suite with coverage on Python 3.11, 3.12 and 3.13, a full
training run followed by batch scoring of the sample CSV, and builds the Docker image and smoke-tests the
running container (`/health` and a real prediction).

## Project structure

```text
dados/ai4i2020.csv        dataset (CC BY 4.0, credits in dados/LEIAME.md)
exemplos/                 synthetic sample inputs for the API and the batch CLI
falhas/dados.py           loading, validation, cleaning and physics features
falhas/modelo.py          candidates, cross-validation, F2 threshold, metrics, model package
falhas/treinar.py         training CLI: model .joblib, metricas.json and charts
falhas/api.py             Flask API with Pydantic validation
falhas/prever.py          batch-scoring CLI for CSV files
notebooks/analise.ipynb   commented EDA and modeling (generated by notebooks/gerar_notebook.py)
relatorio/                metrics and charts of the current model
tests/                    pytest suite (data, model, API, CLIs)
Dockerfile, Makefile      container image and developer shortcuts
```

> Identifiers and API fields are in Portuguese (`falha_prevista`, `torque_nm`, ...) because the project
> started that way; renaming them would break the public API.

## Dataset credits

[AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601) by Stephan Matzka,
published in the UCI Machine Learning Repository under the [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
license. The dataset is synthetic and reproduces real predictive maintenance data from industry.

---

<details>
<summary>Resumo em português</summary>

Modelo de **manutenção preditiva** no dataset AI4I 2020: prevê, a partir dos sensores de uma fresadora,
se a operação vai terminar em falha. Colunas de vazamento removidas, features físicas (potência, delta de
temperatura, esforço da ferramenta), comparação de três modelos por PR-AUC em validação cruzada e limiar
escolhido pelo F2. No teste: **85% de recall e 91% de precisão**. O modelo é servido por uma API Flask com
validação Pydantic estrita e por uma linha de comando para avaliar CSVs em lote, com 64 testes, CI e Docker.

</details>
