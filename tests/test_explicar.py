import pytest

from falhas import dados, drift, explicar

NORMAL = {
    "tipo": "M",
    "temp_ar_k": 298.1,
    "temp_processo_k": 308.6,
    "rotacao_rpm": 1551,
    "torque_nm": 42.8,
    "desgaste_min": 0,
}
SOBRECARGA = {
    "tipo": "L",
    "temp_ar_k": 300.5,
    "temp_processo_k": 310.2,
    "rotacao_rpm": 1300,
    "torque_nm": 68.0,
    "desgaste_min": 215,
}


@pytest.fixture(scope="module")
def referencia(resultado_rapido):
    return explicar.referencia_de_perfil(drift.perfil_referencia(resultado_rapido.x_treino))


def test_referencia_usa_medianas_e_tipo_mais_comum(referencia, resultado_rapido):
    assert referencia["tipo"] == "L"  # 60% of the AI4I products
    assert referencia["torque_nm"] == pytest.approx(resultado_rapido.x_treino["torque_nm"].median())
    assert set(referencia) == set(explicar.ENTRADAS)


def test_sobrecarga_e_explicada_pelo_torque_e_desgaste(resultado_rapido, referencia):
    explicacao = explicar.explicar(resultado_rapido.modelo, SOBRECARGA, referencia)

    principais = [c["campo"] for c in explicacao["contribuicoes"][:3]]
    assert explicacao["probabilidade_falha"] > 0.5
    assert explicacao["probabilidade_leitura_tipica"] < 0.1
    assert {"torque_nm", "desgaste_min"} & set(principais)
    assert explicacao["contribuicoes"][0]["contribuicao"] > 0.1
    contribs = [abs(c["contribuicao"]) for c in explicacao["contribuicoes"]]
    assert contribs == sorted(contribs, reverse=True)


def test_leitura_tipica_nao_tem_contribuicoes_relevantes(resultado_rapido, referencia):
    explicacao = explicar.explicar(resultado_rapido.modelo, NORMAL, referencia)

    assert all(abs(c["contribuicao"]) < 0.1 for c in explicacao["contribuicoes"])
    assert explicar.resumo(explicacao, minimo=0.1) == ""


def test_resumo_formata_os_principais_fatores():
    explicacao = {
        "contribuicoes": [
            {"campo": "torque_nm", "contribuicao": 0.41},
            {"campo": "desgaste_min", "contribuicao": -0.22},
            {"campo": "tipo", "contribuicao": 0.001},
        ]
    }

    assert explicar.resumo(explicacao) == "torque_nm (+0.41); desgaste_min (-0.22)"


def test_campo_ausente(resultado_rapido, referencia):
    with pytest.raises(ValueError, match="torque_nm"):
        explicar.explicar(
            resultado_rapido.modelo, {k: v for k, v in NORMAL.items() if k != "torque_nm"}, referencia
        )


def test_entradas_sao_os_campos_da_api():
    from falhas.api import Leitura

    assert explicar.ENTRADAS == list(Leitura.model_fields) == dados.CATEGORICAS + dados.SENSORES
