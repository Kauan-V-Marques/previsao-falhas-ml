import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from falhas import dados, drift

EXEMPLOS = Path(__file__).resolve().parent.parent / "exemplos"


@pytest.fixture(scope="module")
def perfil(tabela):
    return drift.perfil_referencia(tabela[dados.FEATURES])


def test_psi_de_distribuicoes_iguais_e_zero():
    assert drift.psi([0.25] * 4, [0.25] * 4) == pytest.approx(0)
    assert drift.psi([0.5, 0.5], [0.9, 0.1]) > drift.LIMIAR_SIGNIFICATIVO
    with pytest.raises(ValueError, match="mesmo número"):
        drift.psi([0.5, 0.5], [1.0])


@pytest.mark.parametrize(
    ("valor", "esperado"), [(0.05, "estavel"), (0.1, "moderado"), (0.2, "moderado"), (0.3, "significativo")]
)
def test_nivel(valor, esperado):
    assert drift.nivel(valor) == esperado


def test_perfil_tem_todas_as_features(perfil, tabela):
    assert set(perfil["numericas"]) == set(dados.NUMERICAS)
    assert perfil["leituras"] == len(tabela)
    for ref in perfil["numericas"].values():
        assert sum(ref["proporcoes"]) == pytest.approx(1)
        assert ref["minimo"] <= ref["mediana"] <= ref["maximo"]
    assert sum(perfil["categoricas"]["tipo"].values()) == pytest.approx(1)
    json.dumps(perfil)  # stored in the joblib package and returned by the API


def test_amostra_da_mesma_distribuicao_e_estavel(perfil, tabela):
    amostra = tabela.sample(2000, random_state=5)

    relatorio = drift.comparar(perfil, amostra)

    assert relatorio["nivel_geral"] == "estavel"
    assert relatorio["variaveis_com_deriva"] == []


def test_temperatura_deslocada_e_detectada(perfil, tabela):
    amostra = tabela.sample(1000, random_state=5)[dados.CATEGORICAS + dados.SENSORES].copy()
    amostra["temp_ar_k"] += 4  # raw sensors only: comparar recomputes the physics features

    relatorio = drift.comparar(perfil, amostra)

    temperatura = relatorio["variaveis"]["temp_ar_k"]
    assert temperatura["nivel"] == "significativo"
    assert temperatura["deslocamento_desvios"] == pytest.approx(4 / tabela["temp_ar_k"].std(), abs=0.1)
    assert temperatura["fora_da_faixa_de_treino_pct"] > 0
    # the derived temperature gap moves too, the untouched torque does not
    assert relatorio["variaveis"]["delta_temp_k"]["nivel"] != "estavel"
    assert relatorio["variaveis"]["torque_nm"]["nivel"] == "estavel"
    assert relatorio["nivel_geral"] == "significativo"


def test_mudanca_no_mix_de_produtos(perfil, tabela):
    so_h = tabela[tabela["tipo"] == "H"].sample(200, random_state=1)

    assert drift.comparar(perfil, so_h)["variaveis"]["tipo"]["nivel"] == "significativo"


def test_poucas_leituras_ou_colunas_faltando(perfil, tabela):
    with pytest.raises(ValueError, match="pelo menos"):
        drift.comparar(perfil, tabela.head(5))
    with pytest.raises(ValueError):
        drift.comparar(perfil, tabela.head(100).drop(columns=["tipo"]))


def test_valores_fora_das_bordas_contam_nas_faixas_extremas():
    bordas = np.array([0.0, 1.0, 2.0, 3.0])

    assert drift._proporcoes(np.array([-5.0, 0.5, 2.5, 99.0]), bordas).tolist() == [0.5, 0.0, 0.5]


def test_cli_detecta_a_deriva_do_exemplo(caminho_modelo, tmp_path):
    saida = tmp_path / "deriva.json"

    codigo = drift.main(
        [str(EXEMPLOS / "leituras_deriva.csv"), "--modelo", str(caminho_modelo), "-o", str(saida)]
    )

    assert codigo == 1
    relatorio = json.loads(saida.read_text("utf-8"))
    assert {"temp_ar_k", "desgaste_min"} <= set(relatorio["variaveis_com_deriva"])


def test_cli_nunca_falha_quando_pedido(caminho_modelo, capsys):
    codigo = drift.main(
        [str(EXEMPLOS / "leituras_deriva.csv"), "--modelo", str(caminho_modelo), "--falhar-em", "nunca"]
    )

    assert codigo == 0
    assert json.loads(capsys.readouterr().out)["nivel_geral"] == "significativo"


def test_cli_dados_de_treino_sao_estaveis(caminho_modelo):
    assert drift.main([str(dados.ARQUIVO_PADRAO), "--modelo", str(caminho_modelo), "-o", "/dev/null"]) == 0


def test_cli_com_pacote_antigo_ou_poucas_linhas(caminho_modelo, tmp_path, caplog):
    import joblib

    pacote = joblib.load(caminho_modelo)
    pacote.pop("perfil_referencia")
    joblib.dump(pacote, tmp_path / "antigo.joblib")
    assert drift.main([str(EXEMPLOS / "leituras.csv"), "--modelo", str(tmp_path / "antigo.joblib")]) == 1
    assert "perfil de referência" in caplog.text

    assert drift.main([str(EXEMPLOS / "leituras.csv"), "--modelo", str(caminho_modelo)]) == 1
    assert "pelo menos 30" in caplog.text


def test_cli_recusa_linhas_invalidas(caminho_modelo, tmp_path, caplog):
    df = pd.read_csv(EXEMPLOS / "leituras_deriva.csv")
    df.loc[3, "tipo"] = "Z"
    df.to_csv(tmp_path / "ruim.csv", index=False)

    assert drift.main([str(tmp_path / "ruim.csv"), "--modelo", str(caminho_modelo)]) == 1
    assert "linha 5" in caplog.text
