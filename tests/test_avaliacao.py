import json

import numpy as np
import pandas as pd
import pytest

from falhas import avaliacao, cartao, dados
from falhas.treinar import montar_relatorio

Y = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 0])
P = np.array([0.05, 0.1, 0.2, 0.3, 0.35, 0.6, 0.4, 0.7, 0.9, 0.05])


def test_calibracao_perfeita_tem_ece_zero():
    y = np.array([0] * 9 + [1] + [0] * 5 + [1] * 5)
    p = np.array([0.1] * 10 + [0.5] * 10)

    resultado = avaliacao.calibracao(y, p)

    assert resultado["ece"] == 0
    assert [f["operacoes"] for f in resultado["faixas"]] == [10, 10]
    assert resultado["brier"] < resultado["brier_referencia"]


def test_calibracao_detecta_probabilidades_exageradas():
    y = np.array([0] * 10 + [1] * 2)
    p = np.array([0.9] * 10 + [0.95] * 2)

    assert avaliacao.calibracao(y, p)["ece"] > 0.7


def test_custo_total_conta_falhas_perdidas_e_alarmes_falsos():
    # threshold 0.5: misses the failure at 0.4 (FN) and raises one false alarm at 0.6 (FP)
    assert avaliacao.custo_total(Y, P, 0.5, custo_fn=10, custo_fp=1) == 11


def test_limiar_por_custo_desce_quando_perder_falha_fica_caro():
    barato = avaliacao.limiar_por_custo(Y, P, custo_fn=1, custo_fp=1)
    caro = avaliacao.limiar_por_custo(Y, P, custo_fn=100, custo_fp=1)

    assert caro == pytest.approx(0.4)  # catches every failure
    assert caro <= barato
    with pytest.raises(ValueError, match="positivos"):
        avaliacao.limiar_por_custo(Y, P, custo_fn=0)


def test_analise_de_custo_compara_com_politicas_sem_modelo():
    resultado = avaliacao.analise_de_custo(Y, P, limiar=0.4, custo_fn=10, custo_fp=1)

    # threshold 0.4 catches all 3 failures with 1 false alarm (0.6): cost 1 per 10 operations
    assert resultado["custo_por_1000_operacoes"] == 100
    assert resultado["custo_sem_modelo_por_1000_operacoes"] == 3000
    assert resultado["custo_inspecionar_tudo_por_1000_operacoes"] == 700
    assert resultado["economia_vs_melhor_politica_sem_modelo_pct"] == pytest.approx(85.7)


def test_analise_de_custo_usa_o_limiar_otimo_recebido():
    resultado = avaliacao.analise_de_custo(Y, P, limiar=0.4, limiar_otimo=0.65)

    assert resultado["limiar_otimo_custo"] == 0.65


def test_varredura_de_limiares_e_monotona():
    linhas = avaliacao.varredura_de_limiares(Y, P)

    assert [lin["limiar"] for lin in linhas][:2] == [0.05, 0.1]
    recalls = [lin["recall"] for lin in linhas]
    alarmes = [lin["alarmes_por_1000"] for lin in linhas]
    assert recalls == sorted(recalls, reverse=True)
    assert alarmes == sorted(alarmes, reverse=True)


def test_intervalos_bootstrap_contem_a_estimativa_pontual():
    gerador = np.random.default_rng(0)
    y = (gerador.random(400) < 0.2).astype(int)
    p = np.clip(y * 0.6 + gerador.random(400) * 0.5, 0, 1)

    intervalos = avaliacao.intervalos_bootstrap(y, p, limiar=0.5, repeticoes=200)

    recall = np.mean(p[y == 1] >= 0.5)
    assert intervalos["recall"]["inferior"] <= recall <= intervalos["recall"]["superior"]
    assert set(intervalos) == {"precisao", "recall", "f2", "pr_auc"}
    with pytest.raises(ValueError, match="repeticoes"):
        avaliacao.intervalos_bootstrap(y, p, 0.5, repeticoes=5)


def test_desempenho_por_grupo():
    grupos = ["L"] * 5 + ["H"] * 5

    resultado = avaliacao.desempenho_por_grupo(Y, P, 0.5, grupos)

    assert resultado["L"]["falhas"] == 0 and resultado["L"]["recall"] is None
    assert resultado["H"] == {
        "operacoes": 5,
        "falhas": 3,
        "taxa_falhas": 0.6,
        "recall": pytest.approx(2 / 3, abs=1e-4),
        "precisao": pytest.approx(2 / 3, abs=1e-4),
        "alarmes_falsos": 1,
    }
    with pytest.raises(ValueError, match="mesmo tamanho"):
        avaliacao.desempenho_por_grupo(Y, P, 0.5, ["L"])


def test_recall_por_modo_de_falha():
    modos = pd.DataFrame({"TWF": [1, 1, 0, 0], "HDF": [0, 0, 1, 0], "RNF": [0, 0, 0, 0]})
    previsto = np.array([True, False, True, False])

    resultado = avaliacao.recall_por_modo_de_falha(modos, previsto)

    assert resultado["TWF"] == {"descricao": "tool wear", "falhas": 2, "detectadas": 1, "recall": 0.5}
    assert resultado["HDF"]["recall"] == 1.0
    assert resultado["RNF"]["recall"] is None
    assert "PWF" not in resultado


def test_modos_de_falha_alinhados_com_o_dataset(tabela):
    modos = dados.carregar_modos_de_falha()

    assert list(modos.columns) == dados.MODOS_DE_FALHA
    assert modos.index.equals(tabela.index)
    # every failure-mode flag happens on an operation marked as failure, except random failures (RNF),
    # which the dataset documents as not always tripping the machine-failure flag
    com_modo = modos.drop(columns="RNF").sum(axis=1) > 0
    assert (tabela.loc[com_modo, dados.ALVO] == 1).all()


def test_modos_de_falha_ausentes(tmp_path):
    caminho = tmp_path / "sem_modos.csv"
    pd.read_csv(dados.ARQUIVO_PADRAO).drop(columns=dados.MODOS_DE_FALHA).head(20).to_csv(caminho, index=False)

    assert dados.carregar_modos_de_falha(caminho) is None


def test_avaliar_resultado_completo(resultado_rapido):
    resultado = avaliacao.avaliar(
        resultado_rapido, dados.carregar_modos_de_falha(), repeticoes_bootstrap=50, repeticoes_importancia=2
    )

    assert set(resultado) == {
        "calibracao",
        "custo",
        "varredura_limiares",
        "por_tipo_de_produto",
        "importancia_permutacao",
        "intervalos_95",
        "modos_de_falha",
    }
    assert set(resultado["por_tipo_de_produto"]) == {"L", "M", "H"}
    assert set(resultado["importancia_permutacao"]) == set(dados.FEATURES)
    total = sum(m["falhas"] for c, m in resultado["modos_de_falha"].items() if c != "RNF")
    assert total >= resultado_rapido.teste["matriz_confusao"]["vp"] * 0.5
    json.dumps(resultado)  # everything must be serializable into metricas.json


def test_avaliar_sem_bootstrap_nem_modos(resultado_rapido):
    resultado = avaliacao.avaliar(resultado_rapido, None, repeticoes_bootstrap=0, repeticoes_importancia=2)

    assert "intervalos_95" not in resultado and "modos_de_falha" not in resultado


def test_model_card_tem_todas_as_secoes(resultado_rapido):
    av = avaliacao.avaliar(
        resultado_rapido, dados.carregar_modos_de_falha(), repeticoes_bootstrap=50, repeticoes_importancia=2
    )

    texto = cartao.gerar(
        montar_relatorio(resultado_rapido, av), treinado_em="2026-01-01", versao_sklearn="1.x"
    )

    for secao in (
        "## Intended use",
        "## Performance on the test set",
        "## Cost of the decisions",
        "## Results by product type",
        "## Recall by failure cause",
        "## Calibration",
        "## Limitations and risks",
    ):
        assert secao in texto
    assert "2026-01-01" in texto


def test_model_card_sem_avaliacao(resultado_rapido):
    texto = cartao.gerar(montar_relatorio(resultado_rapido))

    assert "## Performance on the test set" in texto
    assert "## Cost of the decisions" not in texto
