import numpy as np
import pandas as pd
import pytest

from falhas import dados, modelo


def test_limiar_maximiza_o_f2_em_um_caso_conhecido():
    y = np.array([0, 0, 0, 0, 1, 1])
    probabilidades = np.array([0.1, 0.2, 0.3, 0.6, 0.55, 0.9])

    # Com limiar 0.55 os dois positivos são pegos (recall 1) com 1 falso alarme
    assert modelo.melhor_limiar(y, probabilidades) == pytest.approx(0.55)


def test_metricas_e_matriz_de_confusao():
    y = np.array([0, 0, 1, 1])
    probabilidades = np.array([0.2, 0.7, 0.4, 0.9])

    resultado = modelo.metricas(y, probabilidades, limiar=0.5)

    assert resultado["matriz_confusao"] == {"vp": 1, "fp": 1, "fn": 1, "vn": 1}
    assert resultado["precisao"] == 0.5
    assert resultado["recall"] == 0.5


@pytest.mark.parametrize(
    ("probabilidade", "esperado"), [(0.05, "baixo"), (0.25, "medio"), (0.4, "alto"), (0.9, "alto")]
)
def test_nivel_de_risco(probabilidade, esperado):
    assert modelo.nivel_de_risco(probabilidade, limiar=0.4) == esperado


def test_treino_compara_os_tres_modelos_e_escolhe_pela_pr_auc(resultado_rapido):
    comparacao = resultado_rapido.comparacao

    assert set(comparacao) == {"regressao_logistica", "random_forest", "gradient_boosting"}
    assert resultado_rapido.nome == max(comparacao, key=lambda n: comparacao[n]["pr_auc"])
    assert 0 < resultado_rapido.limiar < 1


def test_modelo_e_muito_melhor_que_o_acaso(resultado_rapido):
    # PR-AUC de um classificador aleatório é a própria prevalência (~3,4%)
    assert resultado_rapido.teste["pr_auc"] > 10 * resultado_rapido.prevalencia
    assert resultado_rapido.teste["roc_auc"] > 0.9
    assert resultado_rapido.teste["recall"] > 0.6


def test_limiar_pode_priorizar_precisao_com_beta_menor():
    y = np.array([0, 0, 0, 0, 1, 1])
    probabilidades = np.array([0.1, 0.2, 0.3, 0.6, 0.55, 0.9])

    # Com beta pequeno a precisão pesa mais: melhor pegar só o positivo certeiro (0.9)
    assert modelo.melhor_limiar(y, probabilidades, beta=0.5) == pytest.approx(0.9)


@pytest.mark.parametrize(
    ("y", "probabilidades", "mensagem"),
    [
        ([0, 1, 1], [0.2, 0.8], "tamanhos diferentes"),
        ([0, 0, 0], [0.1, 0.2, 0.3], "duas classes"),
        ([0, 2, 1], [0.1, 0.2, 0.3], "apenas 0"),
        ([0, 1], [0.1, 1.2], "entre 0 e 1"),
        ([0, 1], [0.1, float("nan")], "NaN"),
    ],
)
def test_entradas_invalidas_geram_erro_claro(y, probabilidades, mensagem):
    with pytest.raises(ValueError, match=mensagem):
        modelo.melhor_limiar(np.array(y), np.array(probabilidades))
    with pytest.raises(ValueError, match=mensagem):
        modelo.metricas(np.array(y), np.array(probabilidades), limiar=0.5)


def test_beta_e_limiar_fora_da_faixa():
    y, probabilidades = np.array([0, 1]), np.array([0.2, 0.8])

    with pytest.raises(ValueError, match="beta"):
        modelo.melhor_limiar(y, probabilidades, beta=0)
    with pytest.raises(ValueError, match="limiar"):
        modelo.metricas(y, probabilidades, limiar=1.5)


def test_metricas_sem_nenhuma_previsao_positiva_nao_quebra():
    y = np.array([0, 0, 1, 1])
    probabilidades = np.array([0.1, 0.2, 0.3, 0.4])

    resultado = modelo.metricas(y, probabilidades, limiar=0.9)

    assert resultado["precisao"] == 0.0
    assert resultado["recall"] == 0.0
    assert resultado["matriz_confusao"] == {"vp": 0, "fp": 0, "fn": 2, "vn": 2}


@pytest.mark.parametrize(("probabilidade", "limiar"), [(-0.1, 0.4), (1.1, 0.4), (0.5, 1.5)])
def test_nivel_de_risco_recusa_valores_fora_de_0_a_1(probabilidade, limiar):
    with pytest.raises(ValueError):
        modelo.nivel_de_risco(probabilidade, limiar)


def test_treinar_valida_dobras_colunas_e_quantidade_de_falhas(tabela):
    with pytest.raises(ValueError, match="dobras"):
        modelo.treinar(tabela, dobras=1)
    with pytest.raises(ValueError, match="ausente"):
        modelo.treinar(tabela.drop(columns=["torque_nm"]))

    poucas_falhas = pd.concat([tabela[tabela.falha == 0].head(200), tabela[tabela.falha == 1].head(5)])
    with pytest.raises(ValueError, match="pelo menos"):
        modelo.treinar(poucas_falhas, dobras=5)


def test_pacote_do_modelo_tem_metadados_para_a_api(resultado_rapido):
    pacote = modelo.empacotar(resultado_rapido, treinado_em="2026-01-01T00:00:00+00:00")

    assert pacote["features"] == dados.FEATURES
    assert pacote["limiar"] == resultado_rapido.limiar
    assert pacote["treinado_em"] == "2026-01-01T00:00:00+00:00"
    assert hasattr(pacote["pipeline"], "predict_proba")


def test_treino_e_reproduzivel(tabela):
    amostra = tabela.groupby(dados.ALVO, group_keys=False).sample(frac=0.15, random_state=7)

    primeiro, segundo = modelo.treinar(amostra, dobras=2), modelo.treinar(amostra, dobras=2)

    assert primeiro.nome == segundo.nome
    assert primeiro.limiar == segundo.limiar
    assert primeiro.teste == segundo.teste
