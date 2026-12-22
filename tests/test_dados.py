import math

import pandas as pd
import pytest

from falhas import dados


def test_dataset_tem_10_mil_leituras_e_3_4_por_cento_de_falhas(tabela):
    assert len(tabela) == 10_000
    assert tabela[dados.ALVO].mean() == pytest.approx(0.0339)


def test_colunas_que_entregam_a_resposta_nao_entram(tabela):
    vazamento = {"TWF", "HDF", "PWF", "OSF", "RNF", "UDI", "Product ID"}

    assert vazamento.isdisjoint(tabela.columns)
    assert list(tabela.columns) == dados.FEATURES + [dados.ALVO]


def test_features_fisicas_calculadas_corretamente():
    leitura = pd.DataFrame(
        [
            {
                "temp_ar_k": 298.1,
                "temp_processo_k": 308.6,
                "rotacao_rpm": 1551,
                "torque_nm": 42.8,
                "desgaste_min": 20,
            }
        ]
    )

    resultado = dados.criar_features(leitura).iloc[0]

    assert resultado["delta_temp_k"] == pytest.approx(10.5)
    assert resultado["potencia_w"] == pytest.approx(42.8 * 1551 * 2 * math.pi / 60)
    assert resultado["esforco_ferramenta"] == pytest.approx(856.0)


def test_criar_features_nao_altera_a_tabela_original():
    leitura = pd.DataFrame(
        [
            {
                "temp_ar_k": 300.0,
                "temp_processo_k": 310.0,
                "rotacao_rpm": 1500,
                "torque_nm": 40.0,
                "desgaste_min": 0,
            }
        ]
    )

    dados.criar_features(leitura)

    assert "potencia_w" not in leitura.columns


def test_sem_valores_ausentes(tabela):
    assert not tabela.isna().any().any()


def test_criar_features_sem_coluna_de_sensor_gera_erro_claro():
    leitura = pd.DataFrame([{"temp_ar_k": 300.0, "temp_processo_k": 310.0, "rotacao_rpm": 1500}])

    with pytest.raises(ValueError, match="torque_nm, desgaste_min"):
        dados.criar_features(leitura)


def test_carregar_arquivo_inexistente(tmp_path):
    with pytest.raises(FileNotFoundError, match="não encontrado"):
        dados.carregar(tmp_path / "nao-existe.csv")


def test_carregar_csv_sem_colunas_esperadas(tmp_path):
    caminho = tmp_path / "errado.csv"
    caminho.write_text("a,b\n1,2\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Machine failure"):
        dados.carregar(caminho)


def test_carregar_recusa_valores_ausentes_e_tipo_invalido(tmp_path):
    bruto = pd.read_csv(dados.ARQUIVO_PADRAO).head(20)

    com_ausente = bruto.copy()
    com_ausente.loc[3, "Torque [Nm]"] = None
    com_ausente.to_csv(tmp_path / "ausente.csv", index=False)
    with pytest.raises(ValueError, match="ausentes.*torque_nm"):
        dados.carregar(tmp_path / "ausente.csv")

    tipo_errado = bruto.copy()
    tipo_errado.loc[0, "Type"] = "X"
    tipo_errado.to_csv(tmp_path / "tipo.csv", index=False)
    with pytest.raises(ValueError, match="tipo"):
        dados.carregar(tmp_path / "tipo.csv")


def test_carregar_funciona_sem_as_colunas_de_vazamento(tmp_path):
    # Um CSV "limpo", sem TWF/HDF/... nem identificadores, também deve ser aceito
    bruto = pd.read_csv(dados.ARQUIVO_PADRAO).head(50).drop(columns=dados.COLUNAS_DESCARTADAS)
    bruto.to_csv(tmp_path / "limpo.csv", index=False)

    assert list(dados.carregar(tmp_path / "limpo.csv").columns) == dados.FEATURES + [dados.ALVO]
