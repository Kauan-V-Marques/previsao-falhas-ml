import json

import joblib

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


def test_dataset_inexistente_retorna_codigo_de_erro(tmp_path, caplog):
    codigo = treinar.main(["--dados", str(tmp_path / "nada.csv"), "--modelo", str(tmp_path / "m.joblib")])

    assert codigo == 1
    assert "não encontrado" in caplog.text
    assert not (tmp_path / "m.joblib").exists()
