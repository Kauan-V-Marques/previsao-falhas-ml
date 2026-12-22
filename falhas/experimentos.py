"""Lightweight experiment tracking: every training run appends one JSON line to a ledger.

Each record has what is needed to compare and reproduce runs: git commit, dataset fingerprint
(SHA-256 + rows), parameters, cross-validation scores of every candidate, the chosen model and threshold,
test metrics, cost and versions. It is a plain JSONL file (``experimentos/historico.jsonl``, ignored by
Git locally; CI publishes the run's ledger as a build artifact): MLflow-style tracking with zero
infrastructure, readable with any JSON tool.

    python -m falhas.experimentos               # table of the runs
    python -m falhas.experimentos --comparar    # what changed between the last two runs
"""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

HISTORICO_PADRAO = Path(__file__).resolve().parent.parent / "experimentos" / "historico.jsonl"
METRICAS_COMPARADAS = ["pr_auc", "roc_auc", "recall", "precisao", "f2"]


def impressao_digital(caminho: Path) -> str:
    """SHA-256 of the dataset file: two runs with the same hash saw exactly the same data."""
    resumo = hashlib.sha256()
    with Path(caminho).open("rb") as arquivo:
        for bloco in iter(lambda: arquivo.read(1 << 20), b""):
            resumo.update(bloco)
    return resumo.hexdigest()


def commit_git(pasta: Path) -> str | None:
    """Current commit (with a ``+sujo`` suffix if there are uncommitted changes), or None outside Git."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=pasta, capture_output=True, text=True, check=True
        ).stdout.strip()
        sujo = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=pasta,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return f"{commit}+sujo" if sujo else commit


def montar_registro(
    relatorio: dict[str, Any],
    parametros: dict[str, Any],
    dados: Path,
    linhas: int,
    duracao_s: float,
    versoes: dict[str, str],
) -> dict[str, Any]:
    """One ledger entry from the training report (``metricas.json`` content) and the run context."""
    agora = datetime.now(UTC)
    custo = relatorio.get("avaliacao", {}).get("custo", {})
    return {
        "id": f"{agora:%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}",
        "data": agora.isoformat(timespec="seconds"),
        "commit": commit_git(Path(__file__).resolve().parent),
        "dados": {"arquivo": Path(dados).name, "sha256": impressao_digital(dados), "linhas": linhas},
        "parametros": parametros,
        "validacao_cruzada": relatorio["validacao_cruzada_treino"],
        "modelo": relatorio["modelo_escolhido"],
        "limiar": relatorio["limiar"],
        "teste": {k: relatorio["teste"][k] for k in METRICAS_COMPARADAS},
        "custo_por_1000_operacoes": custo.get("custo_por_1000_operacoes"),
        "duracao_s": round(duracao_s, 1),
        "versoes": {"python": platform.python_version(), **versoes},
    }


def registrar(registro: dict[str, Any], historico: Path = HISTORICO_PADRAO) -> Path:
    historico.parent.mkdir(parents=True, exist_ok=True)
    with historico.open("a", encoding="utf-8") as arquivo:
        arquivo.write(json.dumps(registro, ensure_ascii=False, sort_keys=True) + "\n")
    return historico


def ler(historico: Path = HISTORICO_PADRAO) -> list[dict[str, Any]]:
    if not historico.is_file():
        return []
    return [json.loads(linha) for linha in historico.read_text("utf-8").splitlines() if linha.strip()]


def tabela(registros: list[dict[str, Any]]) -> str:
    cabecalho = (
        f"{'id':<23} {'commit':<14} {'modelo':<20} {'limiar':>7} {'pr_auc':>7} {'recall':>7} {'prec.':>7}"
    )
    linhas = [cabecalho, "-" * len(cabecalho)]
    for r in registros:
        t = r["teste"]
        linhas.append(
            f"{r['id']:<23} {(r['commit'] or '-'):<14} {r['modelo']:<20} {r['limiar']:>7.4f} "
            f"{t['pr_auc']:>7.4f} {t['recall']:>7.4f} {t['precisao']:>7.4f}"
        )
    return "\n".join(linhas)


def comparar(anterior: dict[str, Any], atual: dict[str, Any]) -> dict[str, Any]:
    """Differences between two runs: metrics deltas and what changed in data, parameters and model."""
    return {
        "de": anterior["id"],
        "para": atual["id"],
        "mesmos_dados": anterior["dados"]["sha256"] == atual["dados"]["sha256"],
        "parametros_alterados": {
            k: [anterior["parametros"].get(k), v]
            for k, v in atual["parametros"].items()
            if anterior["parametros"].get(k) != v
        },
        "modelo": [anterior["modelo"], atual["modelo"]]
        if anterior["modelo"] != atual["modelo"]
        else atual["modelo"],
        "delta_teste": {k: round(atual["teste"][k] - anterior["teste"][k], 4) for k in METRICAS_COMPARADAS},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m falhas.experimentos", description=__doc__.split("\n")[0])
    parser.add_argument("--historico", type=Path, default=HISTORICO_PADRAO, help="arquivo JSONL do histórico")
    parser.add_argument("--comparar", action="store_true", help="compara as duas últimas execuções")
    args = parser.parse_args(argv)
    registros = ler(args.historico)
    if not registros:
        print(f"Nenhuma execução registrada em {args.historico}", file=sys.stderr)
        return 1
    if args.comparar:
        if len(registros) < 2:
            print("São necessárias pelo menos duas execuções para comparar", file=sys.stderr)
            return 1
        print(json.dumps(comparar(registros[-2], registros[-1]), indent=2, ensure_ascii=False))
    else:
        print(tabela(registros))
    return 0


if __name__ == "__main__":
    sys.exit(main())
