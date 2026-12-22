"""Model evaluation beyond a single score: calibration, costs, uncertainty, slices and failure modes.

Everything here runs on the held-out test set, after the model and its threshold were chosen, so none
of it leaks into model selection. The results go to ``relatorio/metricas.json`` (key ``avaliacao``),
to the charts and to the model card.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, brier_score_loss, fbeta_score

from falhas.modelo import BETA, SEMENTE, Resultado, _validar_previsoes

# Default relative costs: missing a failure (unplanned stop, scrap, overtime) is assumed to cost 10x a
# false alarm (stopping the machine for an inspection that finds nothing).
# Override with --custo-fn/--custo-fp.
CUSTO_FN_PADRAO = 10.0
CUSTO_FP_PADRAO = 1.0
MODOS_DE_FALHA = {
    "TWF": "tool wear",
    "HDF": "heat dissipation",
    "PWF": "power",
    "OSF": "overstrain",
    "RNF": "random",
}


def _r(valor: float, casas: int = 4) -> float:
    return round(float(valor), casas)


def calibracao(y: np.ndarray, probabilidades: np.ndarray, faixas: int = 10) -> dict[str, Any]:
    """How well the probabilities match the observed failure rates (reliability diagram data).

    Uses equal-width bins over [0, 1] and drops the empty ones. With only ~3% failures most operations
    land in the first bin, so each bin reports its size. ECE (expected calibration error) is the
    bin-size weighted mean of |observed rate - mean probability|; Brier is compared with the score of
    always predicting the prevalence.
    """
    if faixas < 2:
        raise ValueError(f"faixas deve ser >= 2 (recebido {faixas})")
    y, probabilidades = _validar_previsoes(y, probabilidades)
    # Bin i holds i/faixas <= p < (i+1)/faixas; p == 1 goes to the last bin
    indices = np.minimum((probabilidades * faixas).astype(int), faixas - 1)
    linhas, ece = [], 0.0
    for i in np.unique(indices):
        mascara = indices == i
        previsto, observado = float(probabilidades[mascara].mean()), float(y[mascara].mean())
        ece += mascara.sum() * abs(observado - previsto)
        linhas.append(
            {
                "probabilidade_media": _r(previsto),
                "taxa_observada": _r(observado),
                "operacoes": int(mascara.sum()),
            }
        )
    return {
        "brier": _r(brier_score_loss(y, probabilidades)),
        "brier_referencia": _r(np.mean(y) * (1 - np.mean(y))),  # always predicting the prevalence
        "ece": _r(ece / len(y)),
        "faixas": linhas,
    }


def _contagens(y: np.ndarray, probabilidades: np.ndarray, limiar: float) -> tuple[int, int, int, int]:
    previsto = probabilidades >= limiar
    vp = int(np.sum(previsto & (y == 1)))
    fp = int(np.sum(previsto & (y == 0)))
    fn = int(np.sum(~previsto & (y == 1)))
    vn = int(np.sum(~previsto & (y == 0)))
    return vp, fp, fn, vn


def custo_total(
    y: np.ndarray, probabilidades: np.ndarray, limiar: float, custo_fn: float, custo_fp: float
) -> float:
    """Total cost of the decisions at ``limiar``: missed failures x custo_fn + false alarms x custo_fp."""
    _, fp, fn, _ = _contagens(np.asarray(y), np.asarray(probabilidades), limiar)
    return fn * custo_fn + fp * custo_fp


def limiar_por_custo(
    y: np.ndarray,
    probabilidades: np.ndarray,
    custo_fn: float = CUSTO_FN_PADRAO,
    custo_fp: float = CUSTO_FP_PADRAO,
) -> float:
    """Threshold that minimizes the total cost (ties go to the highest threshold, i.e. fewer alarms)."""
    if custo_fn <= 0 or custo_fp <= 0:
        raise ValueError("os custos devem ser positivos")
    y, probabilidades = _validar_previsoes(y, probabilidades)
    candidatos = np.unique(np.concatenate([probabilidades, [1.0]]))
    custos = [custo_total(y, probabilidades, t, custo_fn, custo_fp) for t in candidatos]
    minimo = min(custos)
    return float(max(t for t, c in zip(candidatos, custos, strict=True) if c == minimo))


def analise_de_custo(
    y: np.ndarray,
    probabilidades: np.ndarray,
    limiar: float,
    custo_fn: float = CUSTO_FN_PADRAO,
    custo_fp: float = CUSTO_FP_PADRAO,
    limiar_otimo: float | None = None,
) -> dict[str, Any]:
    """Cost of the chosen threshold compared with the cost-optimal one and with two no-model policies.

    ``limiar_otimo`` should come from out-of-fold predictions (see ``avaliar``); when omitted it is
    searched on ``y``/``probabilidades`` themselves, which is optimistic.
    """
    y, probabilidades = _validar_previsoes(y, probabilidades)
    n = len(y)
    otimo = limiar_por_custo(y, probabilidades, custo_fn, custo_fp) if limiar_otimo is None else limiar_otimo
    custo_modelo = custo_total(y, probabilidades, limiar, custo_fn, custo_fp)
    sem_modelo = float(np.sum(y) * custo_fn)  # run to failure: every failure is missed
    inspecionar_tudo = float(np.sum(y == 0) * custo_fp)  # stop every operation
    referencia = min(sem_modelo, inspecionar_tudo)
    return {
        "custo_fn": custo_fn,
        "custo_fp": custo_fp,
        "limiar_em_uso": _r(limiar),
        "custo_por_1000_operacoes": _r(1000 * custo_modelo / n, 2),
        "limiar_otimo_custo": _r(otimo),
        "custo_otimo_por_1000_operacoes": _r(
            1000 * custo_total(y, probabilidades, otimo, custo_fn, custo_fp) / n, 2
        ),
        "custo_sem_modelo_por_1000_operacoes": _r(1000 * sem_modelo / n, 2),
        "custo_inspecionar_tudo_por_1000_operacoes": _r(1000 * inspecionar_tudo / n, 2),
        "economia_vs_melhor_politica_sem_modelo_pct": _r(100 * (1 - custo_modelo / referencia), 1),
    }


def varredura_de_limiares(
    y: np.ndarray,
    probabilidades: np.ndarray,
    limiares: Sequence[float] | None = None,
    custo_fn: float = CUSTO_FN_PADRAO,
    custo_fp: float = CUSTO_FP_PADRAO,
) -> list[dict[str, Any]]:
    """Precision, recall, alarms and cost for a grid of thresholds (the operating-point menu)."""
    y, probabilidades = _validar_previsoes(y, probabilidades)
    limiares = np.round(np.arange(0.05, 1.0, 0.05), 2) if limiares is None else limiares
    linhas = []
    for t in limiares:
        vp, fp, fn, _ = _contagens(y, probabilidades, float(t))
        linhas.append(
            {
                "limiar": _r(t, 2),
                "precisao": _r(vp / (vp + fp)) if vp + fp else 0.0,
                "recall": _r(vp / (vp + fn)) if vp + fn else 0.0,
                "alarmes_por_1000": _r(1000 * (vp + fp) / len(y), 1),
                "falhas_perdidas": fn,
                "alarmes_falsos": fp,
                "custo_por_1000_operacoes": _r(1000 * (fn * custo_fn + fp * custo_fp) / len(y), 2),
            }
        )
    return linhas


def intervalos_bootstrap(
    y: np.ndarray, probabilidades: np.ndarray, limiar: float, repeticoes: int = 1000, semente: int = SEMENTE
) -> dict[str, dict[str, float]]:
    """95% bootstrap confidence intervals of the test metrics.

    With only ~68 failures in the test set, one more or one fewer detected failure moves recall by
    ~1.5 points, so a point estimate alone overstates how precisely the model is known.
    """
    if repeticoes < 10:
        raise ValueError(f"repeticoes deve ser >= 10 (recebido {repeticoes})")
    y, probabilidades = _validar_previsoes(y, probabilidades)
    gerador = np.random.default_rng(semente)
    amostras: dict[str, list[float]] = {"precisao": [], "recall": [], "f2": [], "pr_auc": []}
    for _ in range(repeticoes):
        idx = gerador.integers(0, len(y), len(y))
        yb, pb = y[idx], probabilidades[idx]
        if yb.min() == yb.max():
            continue
        vp, fp, fn, _ = _contagens(yb, pb, limiar)
        amostras["precisao"].append(vp / (vp + fp) if vp + fp else 0.0)
        amostras["recall"].append(vp / (vp + fn))
        amostras["f2"].append(fbeta_score(yb, pb >= limiar, beta=BETA, zero_division=0))
        amostras["pr_auc"].append(average_precision_score(yb, pb))
    return {
        nome: {"inferior": _r(np.percentile(v, 2.5)), "superior": _r(np.percentile(v, 97.5))}
        for nome, v in amostras.items()
    }


def desempenho_por_grupo(
    y: np.ndarray, probabilidades: np.ndarray, limiar: float, grupos: Sequence[str]
) -> dict[str, dict[str, Any]]:
    """Slice metrics (e.g. per product quality L/M/H): does the model work equally well for every group?"""
    y, probabilidades = np.asarray(y), np.asarray(probabilidades, dtype=float)
    grupos = np.asarray(grupos)
    if not len(y) == len(probabilidades) == len(grupos):
        raise ValueError("y, probabilidades e grupos devem ter o mesmo tamanho")
    resultado = {}
    for grupo in sorted(set(grupos.tolist())):
        mascara = grupos == grupo
        vp, fp, fn, vn = _contagens(y[mascara], probabilidades[mascara], limiar)
        resultado[str(grupo)] = {
            "operacoes": int(mascara.sum()),
            "falhas": vp + fn,
            "taxa_falhas": _r((vp + fn) / mascara.sum()),
            "recall": _r(vp / (vp + fn)) if vp + fn else None,
            "precisao": _r(vp / (vp + fp)) if vp + fp else None,
            "alarmes_falsos": fp,
        }
    return resultado


def recall_por_modo_de_falha(modos: pd.DataFrame, previsto: np.ndarray) -> dict[str, dict[str, Any]]:
    """Which failure mechanisms the model catches.

    ``modos`` has the TWF/HDF/PWF/OSF/RNF columns of the test operations. They are never model inputs
    (that would be leakage); they are only used here, after the fact, to break recall down by cause.
    """
    previsto = np.asarray(previsto, dtype=bool)
    if len(modos) != len(previsto):
        raise ValueError("modos e previsto devem ter o mesmo tamanho")
    resultado = {}
    for coluna, descricao in MODOS_DE_FALHA.items():
        if coluna not in modos.columns:
            continue
        mascara = modos[coluna].to_numpy() == 1
        total = int(mascara.sum())
        detectadas = int((mascara & previsto).sum())
        resultado[coluna] = {
            "descricao": descricao,
            "falhas": total,
            "detectadas": detectadas,
            "recall": _r(detectadas / total) if total else None,
        }
    return resultado


def importancia_por_permutacao(
    pipeline: Any, x: pd.DataFrame, y: pd.Series, repeticoes: int = 10
) -> dict[str, dict[str, float]]:
    """Drop in test PR-AUC when each feature is shuffled (model-agnostic global importance)."""
    resultado = permutation_importance(
        pipeline, x, y, scoring="average_precision", n_repeats=repeticoes, random_state=SEMENTE, n_jobs=-1
    )
    ordem = np.argsort(resultado.importances_mean)[::-1]
    return {
        x.columns[i]: {"media": _r(resultado.importances_mean[i]), "desvio": _r(resultado.importances_std[i])}
        for i in ordem
    }


def avaliar(
    resultado: Resultado,
    modos: pd.DataFrame | None = None,
    custo_fn: float = CUSTO_FN_PADRAO,
    custo_fp: float = CUSTO_FP_PADRAO,
    repeticoes_bootstrap: int = 1000,
    repeticoes_importancia: int = 10,
) -> dict[str, Any]:
    """Full evaluation of a trained ``Resultado`` on its test set (the ``avaliacao`` block of the report).

    Args:
        modos: failure-mode columns (TWF, HDF, ...) indexed like the dataset; enables the per-cause recall.
        repeticoes_bootstrap: 0 skips the confidence intervals.
    """
    y = resultado.y_teste.to_numpy()
    probabilidades = resultado.modelo.predict_proba(resultado.x_teste)[:, 1]
    limiar = resultado.limiar
    limiar_otimo = None
    if resultado.y_validacao is not None and resultado.prob_validacao is not None:
        limiar_otimo = limiar_por_custo(resultado.y_validacao, resultado.prob_validacao, custo_fn, custo_fp)

    avaliacao: dict[str, Any] = {
        "calibracao": calibracao(y, probabilidades),
        "custo": analise_de_custo(y, probabilidades, limiar, custo_fn, custo_fp, limiar_otimo),
        "varredura_limiares": varredura_de_limiares(y, probabilidades, custo_fn=custo_fn, custo_fp=custo_fp),
        "por_tipo_de_produto": desempenho_por_grupo(y, probabilidades, limiar, resultado.x_teste["tipo"]),
        "importancia_permutacao": importancia_por_permutacao(
            resultado.modelo, resultado.x_teste, resultado.y_teste, repeticoes_importancia
        ),
    }
    if repeticoes_bootstrap:
        avaliacao["intervalos_95"] = intervalos_bootstrap(y, probabilidades, limiar, repeticoes_bootstrap)
    if modos is not None:
        avaliacao["modos_de_falha"] = recall_por_modo_de_falha(
            modos.loc[resultado.x_teste.index], probabilidades >= limiar
        )
    return avaliacao
