"""API que usa o modelo treinado: flask --app falhas.api run"""

import logging
import os
from pathlib import Path
from typing import Annotated, Any, Literal

import joblib
import pandas as pd
from flask import Flask, jsonify, request
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from werkzeug.exceptions import HTTPException

from falhas import drift, explicar
from falhas.dados import FEATURES, criar_features
from falhas.modelo import nivel_de_risco

MODELO_PADRAO = Path(__file__).resolve().parent.parent / "modelos" / "modelo.joblib"
MAX_LEITURAS = 1000  # limite por requisição para não travar a API com lotes enormes
MAX_LEITURAS_DRIFT = 50_000  # /drift compares a whole batch, so it accepts larger payloads
CHAVES_DO_PACOTE = {"pipeline", "limiar", "nome", "features", "sklearn", "treinado_em", "teste"}

log = logging.getLogger(__name__)

# strict=True: aceita números (int ou float) mas recusa `true` e `"40"`. Sem isso o Pydantic
# converteria `true` em 1.0 e o modelo daria uma previsão com um torque que ninguém enviou.
Numero = Annotated[float, Field(strict=True)]


class Leitura(BaseModel):
    """Leitura dos sensores da máquina (mesmas unidades do dataset)."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    tipo: Literal["L", "M", "H"] = Field(description="Qualidade do produto: L (baixa), M (média), H (alta)")
    temp_ar_k: Numero = Field(ge=250, le=350, description="Temperatura do ar [K]")
    temp_processo_k: Numero = Field(ge=250, le=400, description="Temperatura do processo [K]")
    rotacao_rpm: Numero = Field(gt=0, le=5000, description="Rotação do eixo [rpm]")
    torque_nm: Numero = Field(ge=0, le=150, description="Torque [Nm]")
    desgaste_min: Numero = Field(ge=0, le=400, description="Desgaste acumulado da ferramenta [min]")


def carregar_pacote(caminho: str | Path) -> dict[str, Any]:
    """Lê o pacote salvo por ``python -m falhas.treinar`` e confere se ele é compatível.

    Raises:
        FileNotFoundError: se o arquivo não existir (com a dica de como gerá-lo).
        ValueError: se o pacote estiver incompleto ou tiver sido treinado com outras features.
    """
    caminho = Path(caminho)
    if not caminho.is_file():
        raise FileNotFoundError(
            f"Modelo não encontrado em {caminho}. Rode `python -m falhas.treinar` para treiná-lo "
            "ou aponte a variável de ambiente MODELO para um arquivo .joblib existente."
        )
    pacote = joblib.load(caminho)
    if not isinstance(pacote, dict) or not CHAVES_DO_PACOTE <= pacote.keys():
        raise ValueError(f"{caminho} não é um pacote de modelo válido (esperado: {sorted(CHAVES_DO_PACOTE)})")
    if list(pacote["features"]) != FEATURES:
        raise ValueError(
            f"{caminho} foi treinado com outras features ({pacote['features']}); "
            "treine novamente com `python -m falhas.treinar`."
        )
    return pacote


def create_app(caminho_modelo: str | Path | None = None) -> Flask:
    """Cria a aplicação Flask com o modelo de ``caminho_modelo``, da env ``MODELO`` ou o padrão."""
    app = Flask(__name__)
    caminho = caminho_modelo or os.environ.get("MODELO") or MODELO_PADRAO
    pacote = carregar_pacote(caminho)
    pipeline, limiar = pacote["pipeline"], pacote["limiar"]
    perfil = pacote.get("perfil_referencia")  # absent in packages trained before drift monitoring
    referencia = explicar.referencia_de_perfil(perfil) if perfil else None
    log.info("Modelo %s carregado de %s (limiar %.4f)", pacote["nome"], caminho, limiar)

    def validar_lote(corpo: Any, maximo: int) -> tuple[list[dict[str, Any]] | None, Any]:
        """Validates a JSON object or list of readings. Returns (readings, None) or (None, error response)."""
        if not isinstance(corpo, dict | list):
            return None, (jsonify({"erro": "Envie um objeto JSON ou uma lista de objetos."}), 400)
        e_lote = isinstance(corpo, list)
        leituras = corpo if e_lote else [corpo]
        if not leituras:
            return None, (jsonify({"erro": "A lista de leituras está vazia."}), 400)
        if len(leituras) > maximo:
            return None, (jsonify({"erro": f"Envie no máximo {maximo} leituras por requisição."}), 413)
        validadas, detalhes = [], []
        for indice, item in enumerate(leituras):
            try:
                validadas.append(Leitura.model_validate(item).model_dump())
            except ValidationError as erro:
                # Em lote, o índice no nome do campo mostra qual leitura veio errada (ex.: "1.torque_nm")
                prefixo = [indice] if e_lote else []
                detalhes += [
                    {"campo": ".".join(map(str, prefixo + list(e["loc"]))), "erro": e["msg"]}
                    for e in erro.errors(include_url=False)
                ]
        if detalhes:
            log.info("Requisição recusada: %d erro(s) de validação", len(detalhes))
            return None, (jsonify({"erro": "Leitura inválida.", "detalhes": detalhes}), 400)
        return validadas, None

    @app.errorhandler(HTTPException)
    def erro_http(erro: HTTPException):
        """Responde erros HTTP (404, 405...) em JSON, no mesmo formato do /prever, em vez da página HTML."""
        return jsonify({"erro": erro.description}), erro.code

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/modelo")
    def info_modelo():
        return {
            "modelo": pacote["nome"],
            "limiar": limiar,
            "features": pacote["features"],
            "treinado_em": pacote["treinado_em"],
            "sklearn": pacote["sklearn"],
            "metricas_teste": pacote["teste"],
            "monitoramento_de_deriva": perfil is not None,
        }

    @app.post("/prever")
    def prever():
        corpo = request.get_json(force=True, silent=True)
        validadas, erro = validar_lote(corpo, MAX_LEITURAS)
        if erro:
            return erro
        resultados = prever_leituras(pipeline, limiar, validadas)
        log.info(
            "%d leitura(s) avaliada(s), %d com falha prevista",
            len(resultados),
            sum(r["falha_prevista"] for r in resultados),
        )
        return jsonify(resultados if isinstance(corpo, list) else resultados[0])

    def sem_perfil():
        return jsonify({"erro": "Este modelo não tem perfil de referência; treine de novo."}), 409

    @app.post("/explicar")
    def explicar_leitura():
        """Prediction for one reading plus each input's contribution to the failure probability."""
        corpo = request.get_json(force=True, silent=True)
        if isinstance(corpo, list):
            return jsonify({"erro": "Envie uma única leitura (objeto JSON)."}), 400
        validadas, erro = validar_lote(corpo, 1)
        if erro:
            return erro
        if referencia is None:
            return sem_perfil()
        explicacao = explicar.explicar(pipeline, validadas[0], referencia)
        p = explicacao["probabilidade_falha"]
        return jsonify(
            {
                **explicacao,
                "falha_prevista": bool(p >= limiar),
                "risco": nivel_de_risco(p, limiar),
                "limiar": limiar,
            }
        )

    @app.post("/drift")
    def deriva():
        """Population Stability Index of a batch of readings against the training data."""
        validadas, erro = validar_lote(request.get_json(force=True, silent=True), MAX_LEITURAS_DRIFT)
        if erro:
            return erro
        if perfil is None:
            return sem_perfil()
        try:
            relatorio = drift.comparar(perfil, pd.DataFrame(validadas))
        except ValueError as falha:
            return jsonify({"erro": str(falha)}), 400
        return jsonify(relatorio)

    return app


def prever_leituras(pipeline: Any, limiar: float, leituras: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aplica o pipeline em leituras já validadas e devolve probabilidade, decisão e nível de risco."""
    tabela = criar_features(pd.DataFrame(leituras))[FEATURES]
    probabilidades = pipeline.predict_proba(tabela)[:, 1]
    return [
        {
            "probabilidade_falha": round(float(p), 4),
            "falha_prevista": bool(p >= limiar),
            "risco": nivel_de_risco(float(p), limiar),
        }
        for p in probabilidades
    ]
