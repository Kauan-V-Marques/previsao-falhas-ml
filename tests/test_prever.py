from pathlib import Path

import pandas as pd
import pytest

from falhas import prever

EXEMPLO = Path(__file__).resolve().parent.parent / "exemplos" / "leituras.csv"


def test_avalia_o_csv_de_exemplo_e_salva_o_resultado(caminho_modelo, tmp_path):
    saida = tmp_path / "saida" / "resultado.csv"

    codigo = prever.main([str(EXEMPLO), "--modelo", str(caminho_modelo), "-o", str(saida)])

    assert codigo == 0
    resultado = pd.read_csv(saida)
    assert len(resultado) == len(pd.read_csv(EXEMPLO))
    assert {"id_operacao", "probabilidade_falha", "falha_prevista", "risco"} <= set(resultado.columns)
    assert resultado["probabilidade_falha"].between(0, 1).all()
    assert set(resultado["risco"]) <= {"baixo", "medio", "alto"}


def test_aceita_nomes_de_colunas_originais_do_ai4i(caminho_modelo, tmp_path, capsys):
    original = pd.read_csv(EXEMPLO).rename(
        columns={
            "tipo": "Type",
            "temp_ar_k": "Air temperature [K]",
            "temp_processo_k": "Process temperature [K]",
            "rotacao_rpm": "Rotational speed [rpm]",
            "torque_nm": "Torque [Nm]",
            "desgaste_min": "Tool wear [min]",
        }
    )
    original.to_csv(tmp_path / "original.csv", index=False)

    assert prever.main([str(tmp_path / "original.csv"), "--modelo", str(caminho_modelo)]) == 0
    assert "probabilidade_falha" in capsys.readouterr().out


def test_linhas_invalidas_sao_apontadas_e_nada_e_previsto(caminho_modelo, tmp_path, caplog):
    df = pd.read_csv(EXEMPLO)
    df.loc[1, "torque_nm"] = -3
    df.loc[4, "tipo"] = "X"
    df.loc[6, "desgaste_min"] = None
    df.to_csv(tmp_path / "ruim.csv", index=False)
    saida = tmp_path / "nao-deve-existir.csv"

    codigo = prever.main([str(tmp_path / "ruim.csv"), "--modelo", str(caminho_modelo), "-o", str(saida)])

    assert codigo == 1
    assert "linha 3, torque_nm" in caplog.text
    assert "linha 6, tipo" in caplog.text
    assert "linha 8, desgaste_min" in caplog.text
    assert not saida.exists()


@pytest.mark.parametrize(
    ("conteudo", "mensagem"),
    [("tipo,temp_ar_k\nL,300\n", "ausente"), (None, "não encontrado")],
)
def test_erros_de_arquivo(caminho_modelo, tmp_path, caplog, conteudo, mensagem):
    entrada = tmp_path / "entrada.csv"
    if conteudo is not None:
        entrada.write_text(conteudo, encoding="utf-8")

    assert prever.main([str(entrada), "--modelo", str(caminho_modelo)]) == 1
    assert mensagem in caplog.text


def test_modelo_inexistente(tmp_path, caplog):
    assert prever.main([str(EXEMPLO), "--modelo", str(tmp_path / "x.joblib")]) == 1
    assert "falhas.treinar" in caplog.text


def test_explicar_adiciona_os_principais_fatores(caminho_modelo, tmp_path):
    saida = tmp_path / "explicado.csv"

    codigo = prever.main([str(EXEMPLO), "--modelo", str(caminho_modelo), "-o", str(saida), "--explicar"])

    assert codigo == 0
    resultado = pd.read_csv(saida, keep_default_na=False)
    assert "principais_fatores" in resultado.columns
    # every reading predicted as failure is explained by at least one input
    falhas = resultado[resultado["falha_prevista"]]
    assert (falhas["principais_fatores"].str.len() > 0).all()


def test_explicar_exige_perfil_no_pacote(caminho_modelo, tmp_path, caplog):
    import joblib

    pacote = joblib.load(caminho_modelo)
    pacote.pop("perfil_referencia")
    antigo = tmp_path / "antigo.joblib"
    joblib.dump(pacote, antigo)

    assert prever.main([str(EXEMPLO), "--modelo", str(antigo), "--explicar"]) == 1
    assert "perfil de referência" in caplog.text
