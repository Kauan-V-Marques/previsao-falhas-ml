"""Comparação de modelos, escolha do limiar de decisão e avaliação final."""

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from falhas.dados import ALVO, CATEGORICAS, FEATURES, NUMERICAS

SEMENTE = 42

# Deixar passar uma falha (parada não planejada) custa mais que um alarme falso
# (uma inspeção). O F2 dá ao recall o dobro do peso da precisão.
BETA = 2.0

# Mínimo de falhas por dobra da validação cruzada: com menos que isso a PR-AUC e o limiar
# escolhido viram ruído (e o StratifiedKFold nem consegue montar as dobras).
FALHAS_MINIMAS_POR_DOBRA = 2


def _validar_previsoes(y: np.ndarray, probabilidades: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Confere formato e conteúdo de rótulos e probabilidades antes de calcular métricas."""
    y, probabilidades = np.asarray(y), np.asarray(probabilidades, dtype=float)
    if y.ndim != 1 or probabilidades.ndim != 1:
        raise ValueError("y e probabilidades devem ser vetores 1-D")
    if len(y) != len(probabilidades):
        raise ValueError(f"y ({len(y)}) e probabilidades ({len(probabilidades)}) têm tamanhos diferentes")
    if not set(np.unique(y)) <= {0, 1}:
        raise ValueError("y deve conter apenas 0 (sem falha) e 1 (falha)")
    if len(np.unique(y)) < 2:
        raise ValueError("y precisa ter as duas classes (falha e sem falha) para avaliar o modelo")
    if np.isnan(probabilidades).any() or (probabilidades < 0).any() or (probabilidades > 1).any():
        raise ValueError("probabilidades devem estar entre 0 e 1, sem NaN")
    return y, probabilidades


def _preprocessamento(escalar: bool) -> ColumnTransformer:
    """One-hot no tipo do produto; padronização das numéricas só para modelos lineares."""
    numericas = StandardScaler() if escalar else "passthrough"
    return ColumnTransformer(
        [
            ("categoricas", OneHotEncoder(handle_unknown="ignore"), CATEGORICAS),
            ("numericas", numericas, NUMERICAS),
        ]
    )


def candidatos() -> dict[str, Pipeline]:
    """Pipelines comparados na validação cruzada, todos com peso maior para a classe rara."""
    return {
        "regressao_logistica": Pipeline(
            [
                ("prep", _preprocessamento(escalar=True)),
                ("modelo", LogisticRegression(class_weight="balanced", max_iter=2000)),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("prep", _preprocessamento(escalar=False)),
                (
                    "modelo",
                    RandomForestClassifier(
                        n_estimators=300,
                        min_samples_leaf=2,
                        class_weight="balanced_subsample",
                        random_state=SEMENTE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "gradient_boosting": Pipeline(
            [
                ("prep", _preprocessamento(escalar=False)),
                (
                    "modelo",
                    HistGradientBoostingClassifier(
                        learning_rate=0.08, max_iter=300, class_weight="balanced", random_state=SEMENTE
                    ),
                ),
            ]
        ),
    }


def melhor_limiar(y: np.ndarray, probabilidades: np.ndarray, beta: float = BETA) -> float:
    """Limiar que maximiza o F-beta nas previsões fora da amostra (validação cruzada).

    Raises:
        ValueError: se ``beta`` não for positivo ou se ``y``/``probabilidades`` forem inválidos.
    """
    if beta <= 0:
        raise ValueError(f"beta deve ser positivo (recebido {beta})")
    y, probabilidades = _validar_previsoes(y, probabilidades)
    precisao, recall, limiares = precision_recall_curve(y, probabilidades)
    precisao, recall = precisao[:-1], recall[:-1]
    fbeta = (1 + beta**2) * precisao * recall / np.maximum(beta**2 * precisao + recall, 1e-12)
    return float(limiares[int(np.argmax(fbeta))])


def metricas(y: np.ndarray, probabilidades: np.ndarray, limiar: float) -> dict[str, Any]:
    """Métricas de ranking (ROC-AUC, PR-AUC) e de decisão no ``limiar`` dado, com a matriz de confusão."""
    if not 0 <= limiar <= 1:
        raise ValueError(f"limiar deve estar entre 0 e 1 (recebido {limiar})")
    y, probabilidades = _validar_previsoes(y, probabilidades)
    previsto = (probabilidades >= limiar).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, previsto, labels=[0, 1]).ravel()
    return {
        "roc_auc": round(float(roc_auc_score(y, probabilidades)), 4),
        "pr_auc": round(float(average_precision_score(y, probabilidades)), 4),
        "precisao": round(float(precision_score(y, previsto, zero_division=0)), 4),
        "recall": round(float(recall_score(y, previsto, zero_division=0)), 4),
        "f1": round(float(f1_score(y, previsto, zero_division=0)), 4),
        "f2": round(float(fbeta_score(y, previsto, beta=BETA, zero_division=0)), 4),
        "matriz_confusao": {"vp": int(tp), "fp": int(fp), "fn": int(fn), "vn": int(tn)},
    }


@dataclass
class Resultado:
    """Modelo final treinado, limiar escolhido e métricas da comparação e do teste."""

    modelo: Pipeline
    nome: str
    limiar: float
    comparacao: dict[str, dict]
    teste: dict
    prevalencia: float
    x_teste: pd.DataFrame = field(repr=False)
    y_teste: pd.Series = field(repr=False)
    # Out-of-fold probabilities of the chosen model on the training set: post-hoc decisions such as the
    # cost-optimal threshold are tuned on these, never on the test set
    y_validacao: np.ndarray | None = field(default=None, repr=False)
    prob_validacao: np.ndarray | None = field(default=None, repr=False)
    # Training features: the reference profile for drift monitoring and local explanations
    x_treino: pd.DataFrame | None = field(default=None, repr=False)


def treinar(df: pd.DataFrame, dobras: int = 5) -> Resultado:
    """Compara os candidatos em validação cruzada, escolhe o melhor pela PR-AUC e avalia no teste.

    O teste (20% estratificado) é separado antes de tudo e usado uma única vez, no final.

    Raises:
        ValueError: se faltarem colunas, se ``dobras`` < 2 ou se houver falhas de menos para
            montar as dobras e o conjunto de teste.
    """
    faltando = [c for c in FEATURES + [ALVO] if c not in df.columns]
    if faltando:
        raise ValueError(f"treinar: coluna(s) ausente(s): {', '.join(faltando)}")
    if dobras < 2:
        raise ValueError(f"dobras deve ser >= 2 (recebido {dobras})")
    x, y = df[FEATURES], df[ALVO]
    if not set(y.unique()) <= {0, 1}:
        raise ValueError(f"a coluna {ALVO!r} deve conter apenas 0 e 1")
    # ~80% das falhas vão para o treino, que ainda é dividido em `dobras`
    falhas_necessarias = int(np.ceil(FALHAS_MINIMAS_POR_DOBRA * dobras / 0.8)) + 1
    if int(y.sum()) < falhas_necessarias or int((y == 0).sum()) < falhas_necessarias:
        raise ValueError(
            f"são necessárias pelo menos {falhas_necessarias} leituras de cada classe para {dobras} dobras "
            f"(recebido {int(y.sum())} falhas e {int((y == 0).sum())} sem falha)"
        )

    x_treino, x_teste, y_treino, y_teste = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=SEMENTE
    )
    validacao = StratifiedKFold(n_splits=dobras, shuffle=True, random_state=SEMENTE)

    # 1) Compara os candidatos só com o treino (o teste fica guardado até o fim)
    comparacao, fora_da_amostra = {}, {}
    for nome, pipeline in candidatos().items():
        prob = cross_val_predict(pipeline, x_treino, y_treino, cv=validacao, method="predict_proba")[:, 1]
        fora_da_amostra[nome] = prob
        comparacao[nome] = {
            "pr_auc": round(float(average_precision_score(y_treino, prob)), 4),
            "roc_auc": round(float(roc_auc_score(y_treino, prob)), 4),
        }

    # 2) Escolhe o melhor pela área sob a curva precisão-recall (adequada a classes desbalanceadas)
    nome = max(comparacao, key=lambda n: comparacao[n]["pr_auc"])
    limiar = melhor_limiar(y_treino.to_numpy(), fora_da_amostra[nome])

    # 3) Treina no treino inteiro e avalia uma única vez no teste
    modelo = clone(candidatos()[nome]).fit(x_treino, y_treino)
    prob_teste = modelo.predict_proba(x_teste)[:, 1]

    return Resultado(
        modelo=modelo,
        nome=nome,
        limiar=round(limiar, 4),
        comparacao=comparacao,
        teste=metricas(y_teste.to_numpy(), prob_teste, limiar),
        prevalencia=round(float(y.mean()), 4),
        x_teste=x_teste,
        y_teste=y_teste,
        y_validacao=y_treino.to_numpy(),
        prob_validacao=fora_da_amostra[nome],
        x_treino=x_treino,
    )


def empacotar(resultado: Resultado, treinado_em: str | None = None) -> dict[str, Any]:
    """Monta o pacote salvo com joblib e lido pela API (pipeline + limiar + metadados).

    Guardar a lista de features e a versão do scikit-learn permite à API recusar um modelo
    incompatível em vez de errar silenciosamente. The training profile (``perfil_referencia``) feeds
    drift monitoring (``falhas.drift``) and local explanations (``falhas.explicar``).
    """
    from falhas.drift import perfil_referencia

    extras = (
        {} if resultado.x_treino is None else {"perfil_referencia": perfil_referencia(resultado.x_treino)}
    )
    return {
        "pipeline": resultado.modelo,
        "limiar": resultado.limiar,
        "nome": resultado.nome,
        "features": list(FEATURES),
        "sklearn": sklearn.__version__,
        "treinado_em": treinado_em or datetime.now(UTC).isoformat(timespec="seconds"),
        "teste": resultado.teste,
        **extras,
    }


def nivel_de_risco(probabilidade: float, limiar: float) -> str:
    """Classifica a probabilidade em "alto" (>= limiar), "medio" (>= metade do limiar) ou "baixo"."""
    if not 0 <= probabilidade <= 1:
        raise ValueError(f"probabilidade deve estar entre 0 e 1 (recebido {probabilidade})")
    if not 0 <= limiar <= 1:
        raise ValueError(f"limiar deve estar entre 0 e 1 (recebido {limiar})")
    if probabilidade >= limiar:
        return "alto"
    if probabilidade >= limiar / 2:
        return "medio"
    return "baixo"
