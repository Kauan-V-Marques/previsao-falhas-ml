"""Leitura do dataset AI4I 2020 e criação das features."""

import math
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

ARQUIVO_PADRAO = Path(__file__).resolve().parent.parent / "dados" / "ai4i2020.csv"

COLUNAS = {
    "Type": "tipo",
    "Air temperature [K]": "temp_ar_k",
    "Process temperature [K]": "temp_processo_k",
    "Rotational speed [rpm]": "rotacao_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "desgaste_min",
    "Machine failure": "falha",
}

# TWF, HDF, PWF, OSF e RNF dizem QUAL falha aconteceu: usá-las seria entregar a resposta
# ao modelo (vazamento de dados). UDI e Product ID são só identificadores.
COLUNAS_DESCARTADAS = ["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"]

CATEGORICAS = ["tipo"]
# Leituras brutas dos sensores, necessárias para calcular as features físicas
SENSORES = ["temp_ar_k", "temp_processo_k", "rotacao_rpm", "torque_nm", "desgaste_min"]
NUMERICAS = [*SENSORES, "delta_temp_k", "potencia_w", "esforco_ferramenta"]
FEATURES = CATEGORICAS + NUMERICAS
ALVO = "falha"
TIPOS_VALIDOS = {"L", "M", "H"}


def _exigir_colunas(df: pd.DataFrame, colunas: Iterable[str], origem: str) -> None:
    """Falha com uma mensagem clara (em vez de um KeyError solto) se faltar alguma coluna."""
    faltando = [c for c in colunas if c not in df.columns]
    if faltando:
        raise ValueError(f"{origem}: coluna(s) obrigatória(s) ausente(s): {', '.join(faltando)}")


def criar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Devolve uma cópia de ``df`` com as features inspiradas nos mecanismos físicos de falha.

    - delta_temp_k: dissipação de calor ruim quando processo e ambiente ficam próximos
    - potencia_w: potência mecânica = torque x velocidade angular (falha com potência muito baixa ou alta)
    - esforco_ferramenta: desgaste x torque (sobrecarga da ferramenta)

    Raises:
        ValueError: se faltar alguma das leituras de sensores em ``SENSORES``.
    """
    _exigir_colunas(df, SENSORES, "criar_features")
    df = df.copy()
    df["delta_temp_k"] = df["temp_processo_k"] - df["temp_ar_k"]
    df["potencia_w"] = df["torque_nm"] * df["rotacao_rpm"] * 2 * math.pi / 60
    df["esforco_ferramenta"] = df["desgaste_min"] * df["torque_nm"]
    return df


MODOS_DE_FALHA = ["TWF", "HDF", "PWF", "OSF", "RNF"]


def carregar_modos_de_falha(caminho: Path | str = ARQUIVO_PADRAO) -> pd.DataFrame | None:
    """Failure-mode flags (TWF, HDF, PWF, OSF, RNF) with the same index as ``carregar``.

    They are leakage as model inputs, but useful after training to see which failure causes the model
    catches. Returns None when the CSV doesn't have them (e.g. a dataset with only the target).
    """
    bruto = pd.read_csv(caminho)
    if not set(MODOS_DE_FALHA) <= set(bruto.columns):
        return None
    return bruto[MODOS_DE_FALHA].astype(int)


def carregar(caminho: Path | str = ARQUIVO_PADRAO) -> pd.DataFrame:
    """Lê o CSV no formato original do AI4I 2020 e devolve ``FEATURES + [ALVO]``.

    Remove as colunas de vazamento e os identificadores, renomeia para nomes em português
    e calcula as features físicas.

    Raises:
        FileNotFoundError: se o arquivo não existir.
        ValueError: se o CSV não tiver as colunas esperadas, tiver valores ausentes
            ou um ``Type`` diferente de L, M e H.
    """
    caminho = Path(caminho)
    if not caminho.is_file():
        raise FileNotFoundError(f"Dataset não encontrado: {caminho}")

    bruto = pd.read_csv(caminho)
    _exigir_colunas(bruto, COLUNAS, str(caminho))
    df = bruto.drop(columns=COLUNAS_DESCARTADAS, errors="ignore").rename(columns=COLUNAS)
    df = criar_features(df)[FEATURES + [ALVO]]

    if df.isna().any().any():
        colunas = ", ".join(df.columns[df.isna().any()])
        raise ValueError(f"{caminho}: valores ausentes nas colunas {colunas}")
    tipos_invalidos = set(df["tipo"].unique()) - TIPOS_VALIDOS
    if tipos_invalidos:
        raise ValueError(f"{caminho}: tipo(s) de produto inválido(s): {sorted(map(str, tipos_invalidos))}")
    return df
