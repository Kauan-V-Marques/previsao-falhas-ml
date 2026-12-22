"""Treina o modelo e gera o relatório: python -m falhas.treinar"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.inspection import PartialDependenceDisplay  # noqa: E402
from sklearn.metrics import PrecisionRecallDisplay  # noqa: E402

from falhas import avaliacao, cartao, dados, experimentos, modelo  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent

log = logging.getLogger("falhas.treinar")


def montar_relatorio(
    resultado: modelo.Resultado, avaliacao_teste: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Content of metricas.json: chosen model, threshold, CV comparison, test metrics and evaluation."""
    relatorio = {
        "modelo_escolhido": resultado.nome,
        "limiar": resultado.limiar,
        "prevalencia_falhas": resultado.prevalencia,
        "validacao_cruzada_treino": resultado.comparacao,
        "teste": resultado.teste,
    }
    if avaliacao_teste is not None:
        relatorio["avaliacao"] = avaliacao_teste
    return relatorio


def salvar_graficos(resultado: modelo.Resultado, pasta: Path, avaliacao_teste: dict[str, Any]) -> None:
    """Charts of the report (PNG): PR curve, confusion matrix, importance, calibration, cost,
    failure modes and partial dependence."""
    pasta.mkdir(parents=True, exist_ok=True)
    prob = resultado.modelo.predict_proba(resultado.x_teste)[:, 1]

    fig, ax = plt.subplots(figsize=(6, 4.5))
    PrecisionRecallDisplay.from_predictions(resultado.y_teste, prob, ax=ax, name=resultado.nome)
    ax.axhline(resultado.prevalencia, linestyle="--", color="gray", label="random (prevalence)")
    ax.set_title("Precision-recall curve on the test set")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(pasta / "curva_precisao_recall.png", dpi=120)
    plt.close(fig)

    cm = resultado.teste["matriz_confusao"]
    matriz = [[cm["vn"], cm["fp"]], [cm["fn"], cm["vp"]]]
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(matriz, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                matriz[i][j],
                ha="center",
                va="center",
                fontsize=16,
                color="white" if matriz[i][j] > 500 else "black",
            )
    ax.set_xticks([0, 1], ["predicted OK", "predicted failure"])
    ax.set_yticks([0, 1], ["actual OK", "actual failure"])
    ax.set_title(f"Confusion matrix (threshold {resultado.limiar:.2f})")
    fig.tight_layout()
    fig.savefig(pasta / "matriz_confusao.png", dpi=120)
    plt.close(fig)

    importancia = list(avaliacao_teste["importancia_permutacao"].items())[::-1]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.barh(
        [nome for nome, _ in importancia],
        [imp["media"] for _, imp in importancia],
        xerr=[imp["desvio"] for _, imp in importancia],
        color="#f26b1d",
    )
    ax.set_title("Permutation importance (drop in PR-AUC)")
    fig.tight_layout()
    fig.savefig(pasta / "importancia_features.png", dpi=120)
    plt.close(fig)

    _grafico_calibracao(avaliacao_teste["calibracao"], prob, pasta)
    _grafico_custo(resultado, prob, avaliacao_teste["custo"], pasta)
    if "modos_de_falha" in avaliacao_teste:
        _grafico_modos_de_falha(avaliacao_teste["modos_de_falha"], pasta)
    principais = [nome for nome, _ in importancia[::-1] if nome in dados.NUMERICAS][:4]
    fig, axes = plt.subplots(1, len(principais), figsize=(3.2 * len(principais), 3.4), sharey=True)
    # PDP refuses integer columns (rpm, wear): cast to float, the pipeline doesn't care
    x_float = resultado.x_teste.astype(dict.fromkeys(dados.NUMERICAS, float))
    PartialDependenceDisplay.from_estimator(
        resultado.modelo,
        x_float,
        principais,
        ax=np.atleast_1d(axes),
        grid_resolution=40,
        line_kw={"color": "#f26b1d"},
    )
    fig.suptitle("Partial dependence: mean failure probability", fontsize=11)
    fig.tight_layout()
    fig.savefig(pasta / "dependencia_parcial.png", dpi=120)
    plt.close(fig)


def _grafico_calibracao(calibracao: dict[str, Any], prob: np.ndarray, pasta: Path) -> None:
    faixas = calibracao["faixas"]
    fig, (ax, ax_hist) = plt.subplots(
        2, 1, figsize=(5.5, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="perfectly calibrated")
    ax.plot(
        [f["probabilidade_media"] for f in faixas],
        [f["taxa_observada"] for f in faixas],
        marker="o",
        color="#f26b1d",
        label=f"model (ECE {calibracao['ece']:.3f})",
    )
    ax.set_ylabel("observed failure rate")
    ax.set_title(f"Calibration on the test set (Brier {calibracao['brier']:.4f})")
    ax.legend(loc="upper left")
    ax_hist.hist(prob, bins=20, range=(0, 1), color="#94a3b8", log=True)
    ax_hist.set_xlabel("predicted probability")
    ax_hist.set_ylabel("operations (log)")
    fig.tight_layout()
    fig.savefig(pasta / "calibracao.png", dpi=120)
    plt.close(fig)


def _grafico_custo(resultado: modelo.Resultado, prob: np.ndarray, custo: dict[str, Any], pasta: Path) -> None:
    y = resultado.y_teste.to_numpy()
    limiares = np.linspace(0.01, 0.99, 99)
    custos = [
        1000 * avaliacao.custo_total(y, prob, t, custo["custo_fn"], custo["custo_fp"]) / len(y)
        for t in limiares
    ]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(limiares, custos, color="#f26b1d")
    ax.axvline(
        custo["limiar_em_uso"], color="#2563eb", linestyle="--", label=f"F2 ({custo['limiar_em_uso']:.2f})"
    )
    ax.axvline(
        custo["limiar_otimo_custo"],
        color="#16a34a",
        linestyle=":",
        label=f"cost-optimal, tuned out-of-fold ({custo['limiar_otimo_custo']:.2f})",
    )
    ax.axhline(
        custo["custo_sem_modelo_por_1000_operacoes"],
        color="gray",
        linestyle="-.",
        label="no model (run to failure)",
    )
    ax.set_xlabel("decision threshold")
    ax.set_ylabel("cost per 1,000 operations")
    ax.set_title(f"Cost on the test set (missed failure = {custo['custo_fn']:g}x false alarm)")
    ax.set_ylim(bottom=0, top=1.35 * custo["custo_sem_modelo_por_1000_operacoes"])
    ax.legend(loc="upper center", fontsize=8)
    fig.tight_layout()
    fig.savefig(pasta / "curva_custo.png", dpi=120)
    plt.close(fig)


def _grafico_modos_de_falha(modos: dict[str, Any], pasta: Path) -> None:
    itens = [(f"{c}\n{m['descricao']}", m) for c, m in modos.items() if m["falhas"]]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    barras = ax.bar([r for r, _ in itens], [m["recall"] for _, m in itens], color="#f26b1d")
    for barra, (_, m) in zip(barras, itens, strict=True):
        ax.annotate(
            f"{m['detectadas']}/{m['falhas']}",
            (barra.get_x() + barra.get_width() / 2, barra.get_height()),
            ha="center",
            va="bottom",
        )
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("recall")
    ax.set_title("Failures detected by cause (test set)")
    fig.tight_layout()
    fig.savefig(pasta / "modos_de_falha.png", dpi=120)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    """Treina, salva o pacote do modelo e o relatório. Devolve o código de saída do processo."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dados", default=str(dados.ARQUIVO_PADRAO), help="CSV no formato do AI4I 2020")
    parser.add_argument("--modelo", default=str(RAIZ / "modelos" / "modelo.joblib"), help="saída .joblib")
    parser.add_argument("--relatorio", default=str(RAIZ / "relatorio"), help="pasta do metricas.json e PNGs")
    parser.add_argument("--dobras", type=int, default=5, help="dobras da validação cruzada (padrão 5)")
    parser.add_argument("--sem-graficos", action="store_true", help="não gera os gráficos (mais rápido)")
    parser.add_argument(
        "--custo-fn",
        type=float,
        default=avaliacao.CUSTO_FN_PADRAO,
        help="custo relativo de uma falha não detectada",
    )
    parser.add_argument(
        "--custo-fp", type=float, default=avaliacao.CUSTO_FP_PADRAO, help="custo relativo de um alarme falso"
    )
    parser.add_argument(
        "--bootstrap", type=int, default=1000, help="reamostragens dos intervalos de confiança (0 desliga)"
    )
    parser.add_argument(
        "--historico",
        default=str(experimentos.HISTORICO_PADRAO),
        help="histórico de experimentos (JSONL) onde a execução é registrada",
    )
    parser.add_argument("--sem-historico", action="store_true", help="não registra a execução no histórico")
    parser.add_argument("-q", "--quieto", action="store_true", help="mostra só avisos e erros no log")
    args = parser.parse_args(argv)
    if args.custo_fn <= 0 or args.custo_fp <= 0:
        parser.error("--custo-fn e --custo-fp devem ser positivos")
    if args.bootstrap and args.bootstrap < 10:
        parser.error("--bootstrap deve ser 0 (desliga) ou >= 10")

    logging.basicConfig(
        level=logging.WARNING if args.quieto else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    inicio = time.perf_counter()
    try:
        tabela = dados.carregar(args.dados)
        log.info(
            "%d leituras carregadas de %s (%.2f%% de falhas)",
            len(tabela),
            args.dados,
            100 * tabela[dados.ALVO].mean(),
        )
        log.info(
            "Comparando %d modelos em validação cruzada de %d dobras...",
            len(modelo.candidatos()),
            args.dobras,
        )
        resultado = modelo.treinar(tabela, dobras=args.dobras)
        modos = dados.carregar_modos_de_falha(args.dados)
    except (FileNotFoundError, ValueError) as erro:
        log.error("%s", erro)
        return 1
    log.info(
        "Escolhido: %s (limiar %.4f, PR-AUC de teste %.3f)",
        resultado.nome,
        resultado.limiar,
        resultado.teste["pr_auc"],
    )

    log.info("Avaliando no teste: calibração, custos, intervalos, grupos e modos de falha...")
    avaliacao_teste = avaliacao.avaliar(
        resultado, modos, custo_fn=args.custo_fn, custo_fp=args.custo_fp, repeticoes_bootstrap=args.bootstrap
    )

    caminho_modelo = Path(args.modelo)
    caminho_modelo.parent.mkdir(parents=True, exist_ok=True)
    pacote = modelo.empacotar(resultado)
    joblib.dump(pacote, caminho_modelo)
    log.info("Modelo salvo em %s", caminho_modelo)

    pasta = Path(args.relatorio)
    pasta.mkdir(parents=True, exist_ok=True)
    relatorio = montar_relatorio(resultado, avaliacao_teste)
    (pasta / "metricas.json").write_text(json.dumps(relatorio, indent=2, ensure_ascii=False) + "\n", "utf-8")
    (pasta / "model_card.md").write_text(
        cartao.gerar(relatorio, treinado_em=pacote["treinado_em"][:10], versao_sklearn=pacote["sklearn"]),
        "utf-8",
    )
    if not args.sem_graficos:
        salvar_graficos(resultado, pasta, avaliacao_teste)
    log.info("Relatório e model card salvos em %s", pasta)

    if not args.sem_historico:
        registro = experimentos.montar_registro(
            relatorio,
            parametros={"dobras": args.dobras, "custo_fn": args.custo_fn, "custo_fp": args.custo_fp},
            dados=Path(args.dados),
            linhas=len(tabela),
            duracao_s=time.perf_counter() - inicio,
            versoes={"sklearn": pacote["sklearn"]},
        )
        experimentos.registrar(registro, Path(args.historico))
        log.info("Execução %s registrada em %s", registro["id"], args.historico)

    print(json.dumps(relatorio, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
