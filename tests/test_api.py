import pytest

from falhas.api import create_app

NORMAL = {
    "tipo": "M",
    "temp_ar_k": 298.1,
    "temp_processo_k": 308.6,
    "rotacao_rpm": 1551,
    "torque_nm": 42.8,
    "desgaste_min": 0,
}
# Ferramenta gasta com torque alto: perfil típico de sobrecarga (OSF)
SOBRECARGA = {
    "tipo": "L",
    "temp_ar_k": 300.5,
    "temp_processo_k": 310.2,
    "rotacao_rpm": 1300,
    "torque_nm": 68.0,
    "desgaste_min": 215,
}


@pytest.fixture()
def client(caminho_modelo):
    return create_app(caminho_modelo).test_client()


def test_leitura_normal_tem_risco_baixo(client):
    resposta = client.post("/prever", json=NORMAL)

    assert resposta.status_code == 200
    corpo = resposta.get_json()
    assert corpo["falha_prevista"] is False
    assert corpo["risco"] == "baixo"


def test_sobrecarga_e_prevista_como_falha(client):
    corpo = client.post("/prever", json=SOBRECARGA).get_json()

    assert corpo["falha_prevista"] is True
    assert corpo["risco"] == "alto"


def test_aceita_varias_leituras_de_uma_vez(client):
    corpo = client.post("/prever", json=[NORMAL, SOBRECARGA]).get_json()

    assert [r["falha_prevista"] for r in corpo] == [False, True]


def test_leitura_invalida_retorna_400_com_os_campos(client):
    resposta = client.post("/prever", json={**NORMAL, "tipo": "X", "torque_nm": -5})

    campos = {d["campo"] for d in resposta.get_json()["detalhes"]}
    assert resposta.status_code == 400
    assert {"tipo", "torque_nm"} <= campos


def test_informacoes_do_modelo(client):
    corpo = client.get("/modelo").get_json()

    assert corpo["modelo"] in {"regressao_logistica", "random_forest", "gradient_boosting"}
    assert 0 < corpo["limiar"] < 1
    assert "pr_auc" in corpo["metricas_teste"]


def test_lista_vazia_retorna_400(client):
    resposta = client.post("/prever", json=[])

    assert resposta.status_code == 400
    assert "vazia" in resposta.get_json()["erro"]


def test_corpo_que_nao_e_json_retorna_400(client):
    resposta = client.post("/prever", data="nao e json", content_type="application/json")

    assert resposta.status_code == 400
    assert "detalhes" not in resposta.get_json()


def test_erro_em_lote_indica_qual_leitura_falhou(client):
    resposta = client.post("/prever", json=[NORMAL, {**NORMAL, "torque_nm": -1}])

    assert resposta.status_code == 400
    assert [d["campo"] for d in resposta.get_json()["detalhes"]] == ["1.torque_nm"]


def test_lote_acima_do_limite_retorna_413(client):
    from falhas.api import MAX_LEITURAS

    resposta = client.post("/prever", json=[NORMAL] * (MAX_LEITURAS + 1))

    assert resposta.status_code == 413


def test_rota_inexistente_responde_json_404(client):
    resposta = client.get("/nao-existe")

    assert resposta.status_code == 404
    assert resposta.is_json
    assert "erro" in resposta.get_json()


def test_metodo_errado_responde_json_405(client):
    resposta = client.get("/prever")

    assert resposta.status_code == 405
    assert resposta.is_json
    assert "erro" in resposta.get_json()


@pytest.mark.parametrize(
    ("campo", "valor"),
    [("torque_nm", True), ("torque_nm", "68"), ("desgaste_min", None), ("rotacao_rpm", 0)],
)
def test_recusa_tipos_errados_em_vez_de_converter(client, campo, valor):
    # Sem modo estrito, `true` viraria torque 1.0 e "68" viraria 68.0 sem ninguém perceber
    resposta = client.post("/prever", json={**SOBRECARGA, campo: valor})

    assert resposta.status_code == 400
    assert [d["campo"] for d in resposta.get_json()["detalhes"]] == [campo]


def test_aceita_numeros_inteiros(client):
    resposta = client.post("/prever", json={**NORMAL, "temp_ar_k": 298, "rotacao_rpm": 1551})

    assert resposta.status_code == 200


def test_recusa_nan_e_infinito(client):
    corpo = (
        '{"tipo": "M", "temp_ar_k": NaN, "temp_processo_k": 308.6, "rotacao_rpm": 1551, '
        '"torque_nm": Infinity, "desgaste_min": 0}'
    )
    resposta = client.post("/prever", data=corpo, content_type="application/json")

    assert resposta.status_code == 400
    assert {d["campo"] for d in resposta.get_json()["detalhes"]} == {"temp_ar_k", "torque_nm"}


def test_recusa_campo_desconhecido_e_campo_faltando(client):
    sem_torque = {k: v for k, v in NORMAL.items() if k != "torque_nm"}
    resposta = client.post("/prever", json={**sem_torque, "umidade": 40})

    assert resposta.status_code == 400
    assert {d["campo"] for d in resposta.get_json()["detalhes"]} == {"torque_nm", "umidade"}


def test_lista_com_item_que_nao_e_objeto(client):
    resposta = client.post("/prever", json=[NORMAL, 42])

    assert resposta.status_code == 400
    assert resposta.get_json()["detalhes"][0]["campo"].startswith("1")


def test_probabilidade_e_coerente_com_o_limiar(client):
    limiar = client.get("/modelo").get_json()["limiar"]
    for resultado in client.post("/prever", json=[NORMAL, SOBRECARGA]).get_json():
        assert 0 <= resultado["probabilidade_falha"] <= 1
        assert resultado["falha_prevista"] == (resultado["probabilidade_falha"] >= limiar)


def test_health_e_features_do_modelo(client):
    from falhas.dados import FEATURES

    assert client.get("/health").get_json() == {"status": "ok"}
    assert client.get("/modelo").get_json()["features"] == FEATURES


def test_modelo_inexistente_gera_erro_com_dica(tmp_path):
    with pytest.raises(FileNotFoundError, match="falhas.treinar"):
        create_app(tmp_path / "nao-existe.joblib")


def test_modelo_da_variavel_de_ambiente(caminho_modelo, monkeypatch):
    monkeypatch.setenv("MODELO", str(caminho_modelo))

    assert create_app().test_client().get("/health").status_code == 200


def test_pacote_incompativel_e_recusado(caminho_modelo, tmp_path):
    import joblib

    pacote = joblib.load(caminho_modelo)
    joblib.dump({"pipeline": pacote["pipeline"]}, tmp_path / "incompleto.joblib")
    joblib.dump({**pacote, "features": ["tipo", "torque_nm"]}, tmp_path / "outras.joblib")

    with pytest.raises(ValueError, match="pacote de modelo válido"):
        create_app(tmp_path / "incompleto.joblib")
    with pytest.raises(ValueError, match="outras features"):
        create_app(tmp_path / "outras.joblib")


def test_explicar_mostra_por_que_a_leitura_e_de_risco(client):
    resposta = client.post("/explicar", json=SOBRECARGA)

    corpo = resposta.get_json()
    assert resposta.status_code == 200
    assert corpo["falha_prevista"] is True
    assert corpo["probabilidade_falha"] > corpo["probabilidade_leitura_tipica"]
    assert {c["campo"] for c in corpo["contribuicoes"]} == set(NORMAL)


def test_explicar_valida_e_recusa_lote(client):
    assert client.post("/explicar", json=[NORMAL]).status_code == 400
    assert client.post("/explicar", json={**NORMAL, "torque_nm": "alto"}).status_code == 400


def test_drift_de_lote_deslocado(client):
    lote = [{**NORMAL, "temp_ar_k": 305.0 + (i % 5) * 0.1, "torque_nm": 30.0 + i % 25} for i in range(60)]

    resposta = client.post("/drift", json=lote)

    corpo = resposta.get_json()
    assert resposta.status_code == 200
    assert corpo["nivel_geral"] == "significativo"
    assert "temp_ar_k" in corpo["variaveis_com_deriva"]


def test_drift_com_poucas_leituras(client):
    resposta = client.post("/drift", json=[NORMAL] * 5)

    assert resposta.status_code == 400
    assert "pelo menos" in resposta.get_json()["erro"]


def test_endpoints_de_perfil_com_pacote_antigo(caminho_modelo, tmp_path):
    import joblib

    pacote = joblib.load(caminho_modelo)
    pacote.pop("perfil_referencia")
    joblib.dump(pacote, tmp_path / "antigo.joblib")
    antigo = create_app(tmp_path / "antigo.joblib").test_client()

    assert antigo.post("/prever", json=NORMAL).status_code == 200
    assert antigo.post("/explicar", json=NORMAL).status_code == 409
    assert antigo.post("/drift", json=[NORMAL] * 40).status_code == 409
    assert antigo.get("/modelo").get_json()["monitoramento_de_deriva"] is False
