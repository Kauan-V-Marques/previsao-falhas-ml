"""Data drift monitoring: are the new readings still like the ones the model was trained on?

A model trained on one distribution degrades silently when the inputs move (a sensor recalibrated, a
new product mix, summer heat). Training stores a reference profile of every feature in the model
package; this module compares a batch of new readings against it with the Population Stability Index:

    PSI = sum over bins of (new% - train%) * ln(new% / train%)

with the bins fixed at the training deciles. Usual reading: < 0.10 stable, 0.10-0.25 moderate shift
(investigate), > 0.25 significant shift (the model's metrics no longer apply; retrain or check sensors).

    python -m falhas.drift leituras.csv            # exit code 1 if any feature drifted significantly
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from falhas.dados import CATEGORICAS, FEATURES, NUMERICAS, criar_features

LIMIAR_MODERADO = 0.10
LIMIAR_SIGNIFICATIVO = 0.25
NIVEIS = ["estavel", "moderado", "significativo"]
FAIXAS = 10
EPSILON = 1e-4  # avoids log(0) when a bin is empty on one side
MINIMO_LEITURAS = 30  # below this the bin proportions are mostly noise

log = logging.getLogger("falhas.drift")


def perfil_referencia(x: pd.DataFrame) -> dict[str, Any]:
    """Reference profile of the training features (stored in the model package)."""
    numericas = {}
    for coluna in NUMERICAS:
        valores = x[coluna].astype(float).to_numpy()
        bordas = np.unique(np.quantile(valores, np.linspace(0, 1, FAIXAS + 1)))
        numericas[coluna] = {
            "bordas": [float(b) for b in bordas],
            "proporcoes": _proporcoes(valores, bordas).tolist(),
            "media": float(valores.mean()),
            "desvio": float(valores.std()),
            "mediana": float(np.median(valores)),
            "minimo": float(valores.min()),
            "maximo": float(valores.max()),
        }
    categoricas = {
        coluna: {str(k): float(v) for k, v in x[coluna].value_counts(normalize=True).sort_index().items()}
        for coluna in CATEGORICAS
    }
    return {"leituras": len(x), "numericas": numericas, "categoricas": categoricas}


def _proporcoes(valores: np.ndarray, bordas: np.ndarray) -> np.ndarray:
    """Share of values in each bin; the outer bins are open, so out-of-range values still count."""
    internas = bordas[1:-1]
    indices = np.searchsorted(internas, valores, side="right")
    return np.bincount(indices, minlength=len(bordas) - 1) / max(len(valores), 1)


def psi(esperado: np.ndarray, observado: np.ndarray) -> float:
    """Population Stability Index between two vectors of bin proportions."""
    esperado = np.clip(np.asarray(esperado, dtype=float), EPSILON, None)
    observado = np.clip(np.asarray(observado, dtype=float), EPSILON, None)
    if esperado.shape != observado.shape:
        raise ValueError("as proporções devem ter o mesmo número de faixas")
    return float(np.sum((observado - esperado) * np.log(observado / esperado)))


def nivel(valor_psi: float) -> str:
    if valor_psi >= LIMIAR_SIGNIFICATIVO:
        return "significativo"
    if valor_psi >= LIMIAR_MODERADO:
        return "moderado"
    return "estavel"


def comparar(perfil: dict[str, Any], novas: pd.DataFrame) -> dict[str, Any]:
    """Drift report of ``novas`` (raw sensor columns or full features) against the reference ``perfil``.

    Raises:
        ValueError: with fewer than ``MINIMO_LEITURAS`` readings or missing columns.
    """
    if len(novas) < MINIMO_LEITURAS:
        raise ValueError(f"são necessárias pelo menos {MINIMO_LEITURAS} leituras (recebido {len(novas)})")
    if not set(NUMERICAS) <= set(novas.columns):
        novas = criar_features(novas)
    faltando = [c for c in FEATURES if c not in novas.columns]
    if faltando:
        raise ValueError(f"coluna(s) ausente(s): {', '.join(faltando)}")

    variaveis: dict[str, dict[str, Any]] = {}
    for coluna, ref in perfil["numericas"].items():
        valores = novas[coluna].astype(float).to_numpy()
        valor = psi(ref["proporcoes"], _proporcoes(valores, np.asarray(ref["bordas"])))
        fora = np.mean((valores < ref["minimo"]) | (valores > ref["maximo"]))
        variaveis[coluna] = {
            "psi": round(valor, 4),
            "nivel": nivel(valor),
            "media_referencia": round(ref["media"], 3),
            "media_atual": round(float(valores.mean()), 3),
            # shift of the mean in training standard deviations: easier to explain than PSI
            "deslocamento_desvios": round((float(valores.mean()) - ref["media"]) / (ref["desvio"] or 1), 3),
            "fora_da_faixa_de_treino_pct": round(100 * float(fora), 2),
        }
    for coluna, ref in perfil["categoricas"].items():
        atuais = novas[coluna].astype(str).value_counts(normalize=True)
        categorias = sorted(set(ref) | set(atuais.index))
        esperado = np.array([ref.get(c, 0.0) for c in categorias])
        observado = np.array([float(atuais.get(c, 0.0)) for c in categorias])
        valor = psi(esperado, observado)
        variaveis[coluna] = {
            "psi": round(valor, 4),
            "nivel": nivel(valor),
            "proporcoes_referencia": {c: round(ref.get(c, 0.0), 4) for c in categorias},
            "proporcoes_atuais": {c: round(float(atuais.get(c, 0.0)), 4) for c in categorias},
        }

    pior = max(variaveis.values(), key=lambda v: v["psi"])
    return {
        "leituras": len(novas),
        "leituras_referencia": perfil["leituras"],
        "nivel_geral": max((v["nivel"] for v in variaveis.values()), key=NIVEIS.index),
        "maior_psi": pior["psi"],
        "variaveis_com_deriva": [c for c, v in variaveis.items() if v["nivel"] != "estavel"],
        "variaveis": variaveis,
    }


def main(argv: list[str] | None = None) -> int:
    """Command line: compares a CSV of readings with the profile stored in the model package."""
    from falhas.api import MODELO_PADRAO, carregar_pacote
    from falhas.prever import ler_leituras, validar

    parser = argparse.ArgumentParser(prog="python -m falhas.drift", description=__doc__.split("\n")[0])
    parser.add_argument("entrada", type=Path, help="CSV com as leituras (mesmas colunas do falhas.prever)")
    parser.add_argument("--modelo", type=Path, default=MODELO_PADRAO, help="pacote .joblib do modelo")
    parser.add_argument("-o", "--saida", type=Path, help="salva o relatório de deriva em JSON")
    parser.add_argument(
        "--falhar-em",
        choices=[*NIVEIS[1:], "nunca"],
        default="significativo",
        help="nível de deriva que faz o comando sair com código 1 (padrão: significativo)",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    try:
        pacote = carregar_pacote(args.modelo)
        if "perfil_referencia" not in pacote:
            raise ValueError(
                f"{args.modelo} não tem perfil de referência; treine de novo com `python -m falhas.treinar`"
            )
        df = ler_leituras(args.entrada)
        validas, erros = validar(df)
        if erros:
            raise ValueError(f"{len(erros)} problema(s) no arquivo:\n  " + "\n  ".join(erros))
        relatorio = comparar(pacote["perfil_referencia"], pd.DataFrame(validas))
    except (FileNotFoundError, ValueError) as erro:
        log.error("%s", erro)
        return 1

    for coluna, v in relatorio["variaveis"].items():
        log.info("%-20s PSI %.3f  %s", coluna, v["psi"], v["nivel"])
    log.info("Deriva geral: %s (maior PSI %.3f)", relatorio["nivel_geral"], relatorio["maior_psi"])
    if args.saida:
        args.saida.parent.mkdir(parents=True, exist_ok=True)
        args.saida.write_text(json.dumps(relatorio, indent=2, ensure_ascii=False) + "\n", "utf-8")
    else:
        print(json.dumps(relatorio, indent=2, ensure_ascii=False))
    if args.falhar_em != "nunca" and NIVEIS.index(relatorio["nivel_geral"]) >= NIVEIS.index(args.falhar_em):
        log.warning(
            "Deriva %s detectada em: %s",
            relatorio["nivel_geral"],
            ", ".join(relatorio["variaveis_com_deriva"]),
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
