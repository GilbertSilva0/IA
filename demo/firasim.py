"""Avaliações AO VIVO no FIRASim, sempre pelos scripts oficiais do projeto.

* UVF clássico -> ``tools/evaluate_uvf_baseline.py`` (o mesmo comando do orquestrador 24C)
* DDPG / TD3+BC -> ``ddpg/evaluate.py`` (sem ruído, sem atualização de pesos)

Nada aqui simula o simulador. Se o FIRASim não responder, a avaliação ao vivo
NÃO é feita, e o resultado histórico só aparece identificado como HISTÓRICO.
As saídas vão para ``saidas/`` (ignorada pelo Git); ``logs/`` e
``resultados/`` nunca são escritos.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from demo import caminhos as C

C.preparar_importacao()


def firasim_respondendo(espera_s: float = 3.0) -> bool:
    """True se chegar um quadro de visão do FIRASim em ``espera_s`` segundos."""

    from vsss_ai.firasim_client import FIRASimClient, FIRASimTimeout

    try:
        cliente = FIRASimClient(default_timeout=espera_s)
    except OSError as erro:
        print(f"  Não foi possível abrir a porta de visão do FIRASim: {erro}")
        return False
    try:
        cliente.receive_frame(timeout=espera_s)
        return True
    except FIRASimTimeout:
        return False
    finally:
        cliente.close()


def iniciar_firasim(janela: bool = True, espera_s: float = 30.0) -> bool:
    """Abre o FIRASim original (``scripts/run_firasim.sh``) em segundo plano."""

    script = C.RAIZ / "scripts" / "run_firasim.sh"
    binario = C.RAIZ / "third_party" / "FIRASim" / "bin" / "FIRASim"
    if os.name == "nt" or not binario.exists():
        print(f"  FIRASim não encontrado em {C.relativo(binario)} (ver README, seção Instalação).")
        return False
    C.SAIDAS.mkdir(exist_ok=True)
    log = (C.SAIDAS / "firasim.log").open("ab")
    argumentos = ["bash", str(script)] + ([] if janela else ["--headless"])
    subprocess.Popen(argumentos, cwd=str(C.RAIZ), stdout=log, stderr=log,
                     stdin=subprocess.DEVNULL, start_new_session=True)
    print(f"  FIRASim iniciado ({'janela gráfica' if janela else 'sem janela'}); aguardando quadros...",
          flush=True)
    limite = time.monotonic() + espera_s
    while time.monotonic() < limite:
        if firasim_respondendo(2.0):
            print("  FIRASim respondendo.")
            return True
    print("  O FIRASim não começou a enviar quadros. Veja saidas/firasim.log.")
    return False


def garantir_firasim(interativo: bool, iniciar: bool = False) -> bool:
    if firasim_respondendo():
        print("  FIRASim detectado (quadros de visão chegando em 224.0.0.1:10002).")
        return True
    print("\n  FIRASim NÃO está respondendo: a avaliação ao vivo não pode ser feita agora.")
    if iniciar:
        return iniciar_firasim(janela=False)
    resposta = C.perguntar(interativo, "  Abrir o FIRASim agora (janela gráfica, WSLg)? [s/N] ", "n").lower()
    if resposta.startswith("s"):
        return iniciar_firasim(janela=True)
    print("  Para abrir manualmente:  ./scripts/run_firasim.sh   (no WSL/Linux)")
    return False


def _rodar(comando: list[str]) -> int:
    ambiente = {**os.environ, "PYTHONPATH": str(C.SRC)}
    print("  Comando oficial: " + " ".join(Path(c).name if os.sep in c else c for c in comando), flush=True)
    return subprocess.call(comando, cwd=str(C.RAIZ), env=ambiente)


def _subconjunto(inicio: int, quantidade: int) -> Path:
    documento = C.ler_json(C.CENARIOS_DEV20)
    escolhidos = documento["scenarios"][inicio:inicio + quantidade]
    C.SAIDAS.mkdir(exist_ok=True)
    destino = C.SAIDAS / f"cenarios_dev20_{inicio:02d}_{inicio + quantidade - 1:02d}.json"
    destino.write_text(json.dumps({**documento, "scenarios": escolhidos}, indent=2), encoding="utf-8")
    return destino


def _comparar(agora: list[dict[str, Any]], historico: list[dict[str, Any]]) -> list[dict[str, Any]]:
    por_cenario = {item["scenario_id"]: item for item in historico}
    linhas = []
    print("\n  cenário                                  AO VIVO (agora)               HISTÓRICO")
    for episodio in agora:
        antigo = por_cenario.get(episodio["scenario_id"], {})
        print(f"  {episodio['scenario_id']:<40} {episodio['termination_reason']:<15} {episodio['steps']:4d} p."
              f"     {antigo.get('termination_reason', 'n/d'):<15} {antigo.get('steps', '')}")
        linhas.append({"cenario": episodio["scenario_id"], "agora": episodio["termination_reason"],
                       "historico": antigo.get("termination_reason")})
    sucessos = sum(e["termination_reason"] == "target_contact" for e in agora)
    print(f"\n  Contatos ao vivo: {sucessos}/{len(agora)}.")
    print("  O FIRASim em tempo real não é determinístico: o episódio novo pode diferir do histórico.")
    print("  Os resultados do trabalho são os históricos; esta execução é uma demonstração.")
    return linhas


def avaliar_uvf_classico(inicio: int = 0, quantidade: int = 1) -> dict[str, Any]:
    """UVF clássico ao vivo: mesmo script e mesma regra de colisão da referência 24C."""

    selo = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefixo = C.SAIDAS / f"uvf_classico_{selo}"
    C.SAIDAS.mkdir(exist_ok=True)
    codigo = _rodar([sys.executable, str(C.RAIZ / "tools" / "evaluate_uvf_baseline.py"),
                     "--scenarios", str(C.CENARIOS_DEV20), "--start", str(inicio), "--limit", str(quantidade),
                     "--collision-model", "v2_physical_contact", "--output-prefix", str(prefixo)])
    saida = Path(f"{prefixo}.json")
    if codigo != 0 or not saida.exists():
        return {"ok": False, "codigo": codigo}
    agora = C.ler_json(saida)["episodes"]
    historico = C.ler_json(C.UVF_CLASSICO)["episodes"]
    return {"ok": True, "saida": saida, "linhas": _comparar(agora, historico)}


def avaliar_checkpoint(chave: str, inicio: int = 0, quantidade: int = 1) -> dict[str, Any]:
    """DDPG ou TD3+BC ao vivo via ``ddpg/evaluate.py`` (avaliação determinística oficial)."""

    caminho, _descricao = C.CHECKPOINTS[chave]
    execucao, episodio = C.execucao_do_checkpoint(chave)
    selo = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefixo = C.SAIDAS / f"avaliacao_{chave}_{selo}"
    cenarios = _subconjunto(inicio, quantidade)
    codigo = _rodar([sys.executable, str(C.RAIZ / "ddpg" / "evaluate.py"), str(caminho),
                     "--scenarios", str(cenarios), "--output-prefix", str(prefixo)])
    saida = Path(f"{prefixo}.json")
    if codigo != 0 or not saida.exists():
        return {"ok": False, "codigo": codigo}
    agora = C.ler_json(saida)["episodes"]
    arquivo_historico = execucao / "evaluations" / f"episode_{episodio:04d}.json"
    historico = C.ler_json(arquivo_historico)["episodes"] if arquivo_historico.exists() else []
    return {"ok": True, "saida": saida, "linhas": _comparar(agora, historico)}


def escolher_cenarios(interativo: bool) -> tuple[int, int]:
    if not interativo:
        return 0, 1
    print("  Cada episódio leva até 60 s (600 decisões de 0,1 s). Os 20 cenários levam até 20 min.")
    inicio = C.perguntar(True, "  Primeiro cenário (0–19) [0]: ", "0")
    quantidade = C.perguntar(True, "  Quantos cenários [1]: ", "1")
    try:
        i, q = int(inicio), int(quantidade)
    except ValueError:
        return 0, 1
    i = min(max(i, 0), 19)
    return i, min(max(q, 1), 20 - i)
