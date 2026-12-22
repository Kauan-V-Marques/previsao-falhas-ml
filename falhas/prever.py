"""Avalia um CSV de leituras com o modelo treinado: python -m falhas.prever leituras.csv

Aceita as colunas em português (tipo, temp_ar_k, ...) ou com os nomes originais do AI4I 2020
(Type, Air temperature [K], ...). Cada linha passa pela mesma validação da API; linhas inválidas
são listadas com o número da linha e nada é previsto até o arquivo estar correto.
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd
from pydantic import ValidationError

from falhas import explicar
from falhas.api import MODELO_PADRAO, Leitura, carregar_pacote, prever_leituras
from falhas.dados import COLUNAS

log = logging.getLogger("falhas.prever")
CAMPOS = list(Leitura.model_fields)


def ler_leituras(caminho: Path) -> pd.DataFrame:
    """Lê o CSV, troca nomes originais do AI4I pelos nomes da API e mantém só os campos de entrada."""
    if not caminho.is_file():
        raise FileNotFoundError(f"Arquivo não encontrado: {caminho}")
    df = pd.read_csv(caminho).rename(columns=COLUNAS)
    faltando = [c for c in CAMPOS if c not in df.columns]
    if faltando:
        raise ValueError(f"{caminho}: coluna(s) ausente(s): {', '.join(faltando)}")
    if df.empty:
        raise ValueError(f"{caminho}: o arquivo não tem leituras")
    return df


def validar(df: pd.DataFrame) -> tuple[list[dict], list[str]]:
    """Valida cada linha com o modelo Pydantic da API. Devolve (leituras válidas, erros)."""
    validas, erros = [], []
    for posicao, linha in enumerate(df[CAMPOS].to_dict(orient="records")):
        linha = {k: (None if pd.isna(v) else v) for k, v in linha.items()}
        try:
            validas.append(Leitura.model_validate(linha).model_dump())
        except ValidationError as erro:
            for e in erro.errors(include_url=False):
                # +2: cabeçalho na linha 1 e posição começando em 0
                erros.append(f"linha {posicao + 2}, {'.'.join(map(str, e['loc']))}: {e['msg']}")
    return validas, erros


def main(argv: list[str] | None = None) -> int:
    """Executa a linha de comando e devolve o código de saída."""
    parser = argparse.ArgumentParser(
        prog="python -m falhas.prever", description=__doc__.split("\n")[0], epilog=__doc__.split("\n\n", 1)[1]
    )
    parser.add_argument("entrada", type=Path, help="CSV com as leituras")
    parser.add_argument("-o", "--saida", type=Path, help="CSV de saída (padrão: imprime na tela)")
    parser.add_argument("--modelo", type=Path, default=MODELO_PADRAO, help="pacote .joblib do modelo")
    parser.add_argument(
        "--explicar",
        action="store_true",
        help="adiciona a coluna principais_fatores (entradas que mais pesaram em cada previsão)",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    try:
        pacote = carregar_pacote(args.modelo)
        df = ler_leituras(args.entrada)
    except (FileNotFoundError, ValueError) as erro:
        log.error("%s", erro)
        return 1

    validas, erros = validar(df)
    if erros:
        log.error("%d problema(s) no arquivo:\n  %s", len(erros), "\n  ".join(erros))
        return 1

    resultados = pd.DataFrame(prever_leituras(pacote["pipeline"], pacote["limiar"], validas))
    if args.explicar:
        if "perfil_referencia" not in pacote:
            log.error("%s não tem perfil de referência para explicar; treine de novo", args.modelo)
            return 1
        referencia = explicar.referencia_de_perfil(pacote["perfil_referencia"])
        resultados["principais_fatores"] = [
            explicar.resumo(explicar.explicar(pacote["pipeline"], leitura, referencia)) for leitura in validas
        ]
    saida = pd.concat([df.reset_index(drop=True), resultados], axis=1)
    if args.saida:
        args.saida.parent.mkdir(parents=True, exist_ok=True)
        saida.to_csv(args.saida, index=False)
        log.info("%d leituras avaliadas, resultado salvo em %s", len(saida), args.saida)
    else:
        print(saida.to_string(index=False))
    log.info(
        "Falha prevista em %d de %d leituras (modelo %s, limiar %.4f)",
        int(resultados["falha_prevista"].sum()),
        len(resultados),
        pacote["nome"],
        pacote["limiar"],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
