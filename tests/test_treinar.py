import json

import joblib
import pytest

from falhas import dados, treinar


def test_treino_de_ponta_a_ponta_salva_modelo_e_relatorio(csv_pequeno, tmp_path, capsys):
    caminho_modelo = tmp_path / "modelos" / "modelo.joblib"
    pasta = tmp_path / "relatorio"

    codigo = treinar.main(
        [
            "--dados", str(csv_pequeno),
            "--modelo", str(caminho_modelo),
            "--relatorio", str(pasta),
            "--dobras", "2",
            "--sem-graficos",
            "--quieto",
            "--sem-historico",
        ]
    )  # fmt: skip

    assert codigo == 0
    relatorio = json.loads((pasta / "metricas.json").read_text("utf-8"))
    assert relatorio["modelo_escolhido"] in relatorio["validacao_cruzada_treino"]
    assert json.loads(capsys.readouterr().out) == relatorio
    pacote = joblib.load(caminho_modelo)
    assert pacote["features"] == dados.FEATURES
    assert pacote["limiar"] == relatorio["limiar"]
    assert not list(pasta.glob("*.png"))
    assert {"calibracao", "custo", "intervalos_95", "modos_de_falha"} <= set(relatorio["avaliacao"])
    assert "# Model card" in (pasta / "model_card.md").read_text("utf-8")


def test_treino_com_graficos_e_custos_personalizados(csv_pequeno, tmp_path):
    pasta = tmp_path / "relatorio"

    codigo = treinar.main(
        [
            "--dados", str(csv_pequeno),
            "--modelo", str(tmp_path / "m.joblib"),
            "--relatorio", str(pasta),
            "--dobras", "2",
            "--custo-fn", "25",
            "--custo-fp", "2",
            "--bootstrap", "0",
            "--quieto",
            "--sem-historico",
        ]
    )  # fmt: skip

    assert codigo == 0
    relatorio = json.loads((pasta / "metricas.json").read_text("utf-8"))
    assert relatorio["avaliacao"]["custo"]["custo_fn"] == 25
    assert "intervalos_95" not in relatorio["avaliacao"]
    graficos = {p.name for p in pasta.glob("*.png")}
    assert {"calibracao.png", "curva_custo.png", "modos_de_falha.png", "dependencia_parcial.png"} <= graficos


@pytest.mark.parametrize("argumentos", [["--custo-fn", "0"], ["--custo-fp", "-1"], ["--bootstrap", "5"]])
def test_argumentos_invalidos_de_avaliacao(argumentos, capsys):
    with pytest.raises(SystemExit) as erro:
        treinar.main(argumentos)

    assert erro.value.code == 2


def test_dataset_inexistente_retorna_codigo_de_erro(tmp_path, caplog):
    codigo = treinar.main(["--dados", str(tmp_path / "nada.csv"), "--modelo", str(tmp_path / "m.joblib")])

    assert codigo == 1
    assert "não encontrado" in caplog.text
    assert not (tmp_path / "m.joblib").exists()
