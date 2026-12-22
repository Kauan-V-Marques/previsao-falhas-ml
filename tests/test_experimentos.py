import json

import pytest

from falhas import dados, experimentos, treinar

RELATORIO = {
    "modelo_escolhido": "random_forest",
    "limiar": 0.38,
    "validacao_cruzada_treino": {"random_forest": {"pr_auc": 0.89, "roc_auc": 0.97}},
    "teste": {"pr_auc": 0.88, "roc_auc": 0.98, "recall": 0.85, "precisao": 0.91, "f2": 0.86, "f1": 0.88},
    "avaliacao": {"custo": {"custo_por_1000_operacoes": 53.0}},
}


def registro(**mudancas):
    base = experimentos.montar_registro(
        RELATORIO, {"dobras": 5}, dados.ARQUIVO_PADRAO, 10000, 12.34, {"sklearn": "1.x"}
    )
    return {**base, **mudancas}


def test_registro_tem_contexto_para_reproduzir():
    r = registro()

    assert r["dados"]["linhas"] == 10000
    assert len(r["dados"]["sha256"]) == 64
    assert r["dados"]["sha256"] == experimentos.impressao_digital(dados.ARQUIVO_PADRAO)
    assert r["teste"] == {k: RELATORIO["teste"][k] for k in experimentos.METRICAS_COMPARADAS}
    assert r["custo_por_1000_operacoes"] == 53.0
    assert r["duracao_s"] == 12.3
    assert {"python", "sklearn"} <= set(r["versoes"])


def test_registrar_e_ler_acumulam_execucoes(tmp_path):
    historico = tmp_path / "exp" / "historico.jsonl"

    experimentos.registrar(registro(id="a"), historico)
    experimentos.registrar(registro(id="b"), historico)

    assert [r["id"] for r in experimentos.ler(historico)] == ["a", "b"]
    assert experimentos.ler(tmp_path / "nada.jsonl") == []


def test_comparar_mostra_deltas_e_mudancas():
    anterior = registro(id="a")
    atual = registro(
        id="b",
        parametros={"dobras": 3},
        modelo="gradient_boosting",
        teste={**anterior["teste"], "recall": 0.9},
    )

    diferenca = experimentos.comparar(anterior, atual)

    assert diferenca["mesmos_dados"] is True
    assert diferenca["parametros_alterados"] == {"dobras": [5, 3]}
    assert diferenca["modelo"] == ["random_forest", "gradient_boosting"]
    assert diferenca["delta_teste"]["recall"] == pytest.approx(0.05)
    assert diferenca["delta_teste"]["pr_auc"] == 0


def test_cli(tmp_path, capsys):
    historico = tmp_path / "h.jsonl"
    assert experimentos.main(["--historico", str(historico)]) == 1

    experimentos.registrar(registro(id="run-1"), historico)
    assert experimentos.main(["--historico", str(historico)]) == 0
    assert "run-1" in capsys.readouterr().out
    assert experimentos.main(["--historico", str(historico), "--comparar"]) == 1

    experimentos.registrar(registro(id="run-2"), historico)
    assert experimentos.main(["--historico", str(historico), "--comparar"]) == 0
    assert json.loads(capsys.readouterr().out)["para"] == "run-2"


def test_treino_registra_a_execucao(csv_pequeno, tmp_path):
    historico = tmp_path / "historico.jsonl"
    argumentos = [
        "--dados", str(csv_pequeno),
        "--modelo", str(tmp_path / "m.joblib"),
        "--relatorio", str(tmp_path / "rel"),
        "--dobras", "2",
        "--sem-graficos",
        "--bootstrap", "0",
        "--historico", str(historico),
        "-q",
    ]  # fmt: skip

    assert treinar.main(argumentos) == 0
    assert treinar.main([*argumentos, "--sem-historico"]) == 0

    registros = experimentos.ler(historico)
    assert len(registros) == 1
    assert registros[0]["parametros"]["dobras"] == 2
    assert registros[0]["dados"]["arquivo"] == csv_pequeno.name
