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
the trained model, with a cost-aware evaluation and model card, **per-prediction explanations**, **data
drift monitoring** and **experiment tracking**, plus tests, CI and a Docker image.

## Results

On the held-out test set (2,000 operations the model never saw):

| Metric | Value | 95% bootstrap CI | |
|---|---|---|---|
| **Recall** | **85%** | 76% – 93% | caught 58 of the 68 failures |
| **Precision** | **91%** | 83% – 97% | only 6 false alarms in 1,932 normal operations |
| PR-AUC | 0.88 | 0.80 – 0.94 | a random guess would score 0.034 |
| ROC-AUC | 0.98 | | |

With a missed failure assumed to cost 10x a false alarm, the model costs **53 per 1,000 operations**
against 340 for "run to failure" and 966 for "inspect everything": an **84% cost reduction** over the best
policy without a model. The full picture, including where the model does *not* work, is in the
[**model card**](relatorio/model_card.md).

| Confusion matrix | Feature importance |
|---|---|
| ![Confusion matrix](relatorio/matriz_confusao.png) | ![Permutation importance](relatorio/importancia_features.png) |

Full metrics are in [`relatorio/metricas.json`](relatorio/metricas.json) and the step-by-step analysis is
in the notebook [`notebooks/analise.ipynb`](notebooks/analise.ipynb) (written in Portuguese).

## Model evaluation

A single score hides a lot, so every training run also evaluates the model on the test set
([`falhas/avaliacao.py`](falhas/avaliacao.py)) and writes the results to `metricas.json` (key `avaliacao`),
to the charts below and to an auto-generated [model card](relatorio/model_card.md):

| Cost of each threshold | Calibration |
|---|---|
| ![Cost curve](relatorio/curva_custo.png) | ![Calibration](relatorio/calibracao.png) |
| **Recall by failure cause** | **Partial dependence** |
| ![Failure modes](relatorio/modos_de_falha.png) | ![Partial dependence](relatorio/dependencia_parcial.png) |

- **Cost-based decisions.** Relative costs of a missed failure and a false alarm (`--custo-fn`,
  `--custo-fp`) turn the confusion matrix into money. The cost-optimal threshold is tuned on the
  **out-of-fold** training predictions, never on the test set; it lands at 0.38, the same place as the F2
  threshold, so both criteria agree. A threshold sweep (precision, recall, alarms and cost per 1,000
  operations from 0.05 to 0.95) gives operations a menu of operating points.
- **Uncertainty.** With only 68 failures in the test set, one failure moves recall by 1.5 points, so the
  metrics come with 95% bootstrap confidence intervals.
- **Calibration.** Brier score 0.009 against 0.033 for always predicting the failure rate, expected
  calibration error 0.012: the probabilities are usable as risk scores.
- **Which failures it catches.** The failure-type columns are leakage as inputs, but after training they
  show *what* the model learned: **100%** of heat dissipation, power and overstrain failures, but only
  **2 of 10 tool-wear failures** and none of the random ones (unpredictable by design). Tool wear is the
  model's blind spot, and the place to invest next (e.g. wear-rate features or a dedicated rule).
- **Slices.** Recall is 84%-100% across product types L, M and H, with no group left behind.
- **Explainability.** Permutation importance and partial dependence show the physics: the failure risk
  jumps when the spindle speed drops below ~1,380 rpm and when the process-air temperature gap falls
  below ~8.6 K, exactly the heat-dissipation mechanism of the dataset.

## Architecture

```mermaid
flowchart LR
    csv[(dados/ai4i2020.csv<br/>10k readings)] --> dados["falhas.dados<br/>clean, drop leakage,<br/>physics features"]
    dados --> modelo["falhas.modelo<br/>3 candidates x 5-fold CV<br/>pick by PR-AUC, F2 threshold"]
    modelo --> treinar["falhas.treinar<br/>(CLI)"]
    treinar --> pkg[(modelos/modelo.joblib<br/>pipeline + threshold + metadata)]
    treinar --> aval["falhas.avaliacao<br/>cost, calibration, bootstrap CIs,<br/>slices, failure modes"]
    aval --> rel[(relatorio/<br/>metricas.json, charts,<br/>model_card.md)]
    treinar --> exp[(experimentos/<br/>historico.jsonl)]
    pkg --> api["falhas.api<br/>Flask + Pydantic"]
    pkg --> prever["falhas.prever<br/>batch CSV scoring"]
    pkg --> drift["falhas.drift<br/>PSI vs training profile"]
    client([HTTP client]) -->|"/prever · /explicar · /drift"| api
    batch([CSV of readings]) --> prever & drift
```

## Explainability, drift monitoring and experiment tracking

**Why this reading?** Global importance says what matters on average; operators need to know why *this*
machine was flagged. [`falhas/explicar.py`](falhas/explicar.py) replaces each input, one at a time, with
its typical training value (median sensor, most common product type), recomputes the physics features
and measures the drop in failure probability. It is model-agnostic and speaks in the units the user sent:

```bash
curl -X POST localhost:5000/explicar -H "Content-Type: application/json" -d @exemplos/leitura.json
python -m falhas.prever exemplos/leituras.csv --explicar     # adds a principais_fatores column
```

| Reading | Failure probability | Main factors |
|---|---|---|
| worn tool, 68 Nm torque | 0.99 | `torque_nm (+0.88)`; `rotacao_rpm (+0.09)` |
| hot air (302.6 K), 1,340 rpm | 0.89 | `temp_ar_k (+0.89)`; `rotacao_rpm (+0.82)` (the heat-dissipation mechanism) |
| 2,650 rpm, 12 Nm | 0.96 | `torque_nm (+0.65)`; `rotacao_rpm (+0.23)` (power failure) |

**Is the model still looking at the same world?** Training stores a profile of every feature (training
deciles, mean, range, product mix) in the model package. [`falhas/drift.py`](falhas/drift.py) compares a
batch of new readings against it with the **Population Stability Index** (< 0.10 stable, 0.10-0.25
moderate, > 0.25 significant) and reports the mean shift in standard deviations and the share of values
outside the training range. It runs as a CLI that exits with code 1 on significant drift (ready for a
cron job or a pipeline gate) and as `POST /drift`:

```bash
python -m falhas.drift exemplos/leituras_deriva.csv
```

[`exemplos/leituras_deriva.csv`](exemplos/leituras_deriva.csv) holds 300 real operations with the air 4 K
hotter and tools 60 minutes more worn: the check flags air and process temperature (PSI 4.5 and 6.4), tool
wear (1.8) and tool strain (1.1), while correctly leaving the temperature *gap*, torque and speed stable.
CI asserts both sides: the training data is stable and the drifted sample is caught.

**Which run produced this model?** Every training run appends a record to
`experimentos/historico.jsonl` ([`falhas/experimentos.py`](falhas/experimentos.py)): git commit (marked
`+sujo` when there are uncommitted changes), dataset SHA-256, parameters, CV score of every candidate,
chosen model, threshold, test metrics, cost and library versions. `python -m falhas.experimentos` lists
the runs and `--comparar` shows what changed between the last two (data, parameters, model, metric
deltas). CI publishes the ledger, the metrics, the drift reports and the model card as a build artifact.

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
twice as much as precision. It landed at 0.38, and an explicit cost analysis (missed failure = 10x false
alarm) confirms it.

## How to run

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

python -m falhas.treinar          # train, save the model and regenerate relatorio/ (+ model card)
python -m falhas.treinar --custo-fn 25 --custo-fp 2   # evaluate with your own failure/alarm costs
flask --app falhas.api run        # API at http://localhost:5000
```

Or use the [`Makefile`](Makefile): `make install`, `make train`, `make serve`, `make predict`,
`make explain`, `make drift`, `make experiments`, `make test`, `make lint` (run `make help` for the full list).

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
| `POST /explicar` | One reading: prediction plus each input's contribution to the failure probability |
| `POST /drift` | A batch of at least 30 readings: PSI and drift level of every feature against the training data |
| `GET /modelo` | Model in use, threshold, feature list, training date, test metrics and whether drift monitoring is available |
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
docker run -e PORT=9000 -p 9000:9000 previsao-falhas   # the container honors $PORT (default 8000)
```

## Live demo / Deploy for free (Render)

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/Kauan-V-Marques/previsao-falhas-ml)

The repository ships a [`render.yaml`](render.yaml) Blueprint, so the API can run as a public web service on
Render's free plan with no configuration: one Docker web service (`plan: free`, region Oregon), health check on
`/health` and auto-deploy on every push to `main`. The image build trains the model, exactly as in local Docker.

1. Sign up at [render.com](https://render.com) with **Sign in with GitHub** (no credit card needed for the free plan)
   and allow Render to access the `previsao-falhas-ml` repository.
2. In the dashboard click **New → Blueprint** (or use the button above).
3. Pick the `Kauan-V-Marques/previsao-falhas-ml` repository; Render reads `render.yaml` and shows the
   `previsao-falhas-ml` web service.
4. Click **Deploy Blueprint** (Apply). The first build installs the dependencies and trains the model, so it takes a
   few minutes; the service goes live once `/health` answers.

The API is then public at `https://<service>.onrender.com`, e.g. `https://previsao-falhas-ml.onrender.com`
(Render appends a suffix if the name is taken; the exact URL is shown at the top of the service page).

```bash
API=https://previsao-falhas-ml.onrender.com   # replace with your service URL

curl $API/health
curl $API/modelo

curl -X POST $API/prever -H "Content-Type: application/json" \
  -d '{"tipo": "L", "temp_ar_k": 300.5, "temp_processo_k": 310.2, "rotacao_rpm": 1300, "torque_nm": 68.0, "desgaste_min": 215}'

curl -X POST $API/explicar -H "Content-Type: application/json" \
  -d '{"tipo": "L", "temp_ar_k": 300.5, "temp_processo_k": 310.2, "rotacao_rpm": 1300, "torque_nm": 68.0, "desgaste_min": 215}'
```

> **Cold start:** free instances spin down after about 15 minutes without traffic. The next request wakes the
> service up and can take around a minute to answer; after that responses are fast. Open `$API/health` once before
> a demo to warm it up.

The free plan has 512 MB of RAM. Each gunicorn worker loads its own copy of pandas, scikit-learn and the model
(about 190 MB resident each, measured locally), so the Blueprint sets `WEB_CONCURRENCY=1` (one worker, ~210 MB in
total) instead of the default two workers (~400 MB), keeping a safe margin against out-of-memory restarts. Render
injects `PORT` and the container binds to it.

## Tests and CI

```bash
pytest                     # or: make test
pytest --cov               # with coverage
```

The 118 tests check:

- no leakage columns reach the model, and the physics features are computed correctly
- data loading errors (missing file, missing columns, missing values, invalid product type)
- threshold selection on known cases, metric edge cases and input validation of the metric functions
- that training is reproducible and the model is far better than chance
- the API responses, including every validation rule and model-package compatibility checks
- the evaluation suite on hand-computed cases: calibration (ECE), cost and cost-optimal threshold, threshold
  sweep, bootstrap intervals, slices, recall by failure mode and the model card sections
- local explanations (an overstrain reading is explained by torque and wear, a typical one by nothing),
  PSI on known cases, drift detection of shifted sensors and product mix, and the experiment ledger
- the `/explicar` and `/drift` endpoints, including packages trained before drift profiles existed (409)
- end-to-end runs of the training, batch-scoring (with explanations) and drift CLIs

GitHub Actions runs ruff (lint + format), the test suite with coverage on Python 3.11, 3.12 and 3.13, a full
training run followed by batch scoring with explanations, the two drift checks and the experiment ledger
(uploaded with the report as an artifact), and builds the Docker image and smoke-tests the running
container (`/health`, a real prediction and an explanation, plus a second container started with a custom `PORT`, as
Render runs it).

## Project structure

```text
dados/ai4i2020.csv        dataset (CC BY 4.0, credits in dados/LEIAME.md)
exemplos/                 sample inputs for the API, the batch CLI and the drift check
falhas/dados.py           loading, validation, cleaning and physics features
falhas/modelo.py          candidates, cross-validation, F2 threshold, metrics, model package
falhas/avaliacao.py       test-set evaluation: costs, calibration, bootstrap CIs, slices, failure modes
falhas/cartao.py          model card generator (relatorio/model_card.md)
falhas/treinar.py         training CLI: model .joblib, metricas.json, charts and model card
falhas/api.py             Flask API with Pydantic validation
falhas/prever.py          batch-scoring CLI for CSV files (optionally with explanations)
falhas/explicar.py        per-prediction explanations (occlusion on the raw inputs)
falhas/drift.py           training profile and PSI drift monitoring (CLI + /drift)
falhas/experimentos.py    experiment ledger (JSONL) and run comparison CLI
notebooks/analise.ipynb   commented EDA and modeling (generated by notebooks/gerar_notebook.py)
relatorio/                metrics, charts and model card of the current model
tests/                    pytest suite (data, model, API, CLIs)
Dockerfile, Makefile      container image and developer shortcuts
render.yaml               Render Blueprint (free public deployment of the API)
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
escolhido pelo F2. No teste: **85% de recall e 91% de precisão**, com intervalos de confiança por bootstrap,
análise de custo (84% mais barato que não ter modelo), calibração, recall por causa de falha e model card.
Cada previsão pode ser explicada (`/explicar`), a deriva dos dados é monitorada por PSI (`/drift` e
`python -m falhas.drift`) e cada treino fica registrado num histórico de experimentos. O modelo é servido por uma API Flask com
validação Pydantic estrita e por uma linha de comando para avaliar CSVs em lote, com 118 testes, CI e Docker.

</details>
