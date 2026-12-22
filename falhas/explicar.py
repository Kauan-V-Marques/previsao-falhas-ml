"""Local explanations: why did the model flag *this* reading?

Model-agnostic occlusion attribution at the level of the inputs the user actually sends: each input
(product type and the five sensors) is replaced, one at a time, by a typical training value (median, or
the most common type), the physics features are recomputed, and the drop in failure probability is that
input's contribution. A contribution of +0.40 for ``torque_nm`` means "with a typical torque, the
failure probability would be 0.40 lower".

Recomputing the derived features matters: torque also feeds power and tool strain, so replacing it moves
all three, exactly as a real change in torque would.
"""

from typing import Any

import pandas as pd

from falhas.dados import CATEGORICAS, FEATURES, SENSORES, criar_features

ENTRADAS = CATEGORICAS + SENSORES


def referencia_de_perfil(perfil: dict[str, Any]) -> dict[str, Any]:
    """Typical value of each input from the training profile (median sensors, most common type)."""
    referencia: dict[str, Any] = {c: perfil["numericas"][c]["mediana"] for c in SENSORES}
    for coluna in CATEGORICAS:
        proporcoes = perfil["categoricas"][coluna]
        referencia[coluna] = max(proporcoes, key=proporcoes.get)
    return referencia


def _probabilidades(pipeline: Any, leituras: list[dict[str, Any]]) -> list[float]:
    tabela = criar_features(pd.DataFrame(leituras))[FEATURES]
    return [float(p) for p in pipeline.predict_proba(tabela)[:, 1]]


def explicar(pipeline: Any, leitura: dict[str, Any], referencia: dict[str, Any]) -> dict[str, Any]:
    """Probability of ``leitura``, of the all-typical reading, and each input's contribution (sorted)."""
    faltando = [c for c in ENTRADAS if c not in leitura or c not in referencia]
    if faltando:
        raise ValueError(f"campo(s) ausente(s) na leitura ou na referência: {', '.join(faltando)}")
    variantes = [dict(leitura)] + [{**leitura, campo: referencia[campo]} for campo in ENTRADAS]
    variantes.append({c: referencia[c] for c in ENTRADAS})
    probabilidades = _probabilidades(pipeline, variantes)
    original, tipica = probabilidades[0], probabilidades[-1]
    contribuicoes = [
        {
            "campo": campo,
            "valor": leitura[campo],
            "valor_tipico": round(referencia[campo], 2) if campo in SENSORES else referencia[campo],
            "contribuicao": round(original - p, 4),
        }
        for campo, p in zip(ENTRADAS, probabilidades[1:-1], strict=True)
    ]
    contribuicoes.sort(key=lambda c: abs(c["contribuicao"]), reverse=True)
    return {
        "probabilidade_falha": round(original, 4),
        "probabilidade_leitura_tipica": round(tipica, 4),
        "contribuicoes": contribuicoes,
    }


def resumo(explicacao: dict[str, Any], quantidade: int = 2, minimo: float = 0.01) -> str:
    """Short text with the main factors, e.g. ``torque_nm (+0.41); desgaste_min (+0.22)``."""
    principais = [c for c in explicacao["contribuicoes"] if abs(c["contribuicao"]) >= minimo][:quantidade]
    return "; ".join(f"{c['campo']} ({c['contribuicao']:+.2f})" for c in principais)
