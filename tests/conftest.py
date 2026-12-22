import joblib
import pytest

from falhas import dados, modelo


@pytest.fixture(scope="session")
def tabela():
    return dados.carregar()


@pytest.fixture(scope="session")
def resultado_rapido(tabela):
    """Treino com uma amostra estratificada para os testes rodarem em poucos segundos."""
    amostra = tabela.groupby(dados.ALVO, group_keys=False).sample(frac=0.35, random_state=1)
    return modelo.treinar(amostra, dobras=3)


@pytest.fixture(scope="session")
def caminho_modelo(resultado_rapido, tmp_path_factory):
    caminho = tmp_path_factory.mktemp("modelo") / "modelo.joblib"
    joblib.dump(modelo.empacotar(resultado_rapido, treinado_em="teste"), caminho)
    return caminho


@pytest.fixture()
def csv_pequeno(tmp_path):
    """CSV no formato original do AI4I com uma amostra estratificada (treino rápido de ponta a ponta)."""
    import pandas as pd

    bruto = pd.read_csv(dados.ARQUIVO_PADRAO)
    amostra = bruto.groupby("Machine failure", group_keys=False).sample(frac=0.15, random_state=3)
    caminho = tmp_path / "amostra.csv"
    amostra.to_csv(caminho, index=False)
    return caminho
