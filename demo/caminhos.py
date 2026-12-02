"""Caminhos e utilidades do ``main.py``. Não contém nenhum algoritmo.

Tudo que é científico (ambiente, UVF, controlador, recompensas, DDPG, TD3+BC,
checkpoints) é importado de ``src/vsss_ai``. Este módulo só diz onde estão os
arquivos, calcula SHA-256, abre figuras e reabre o menu no WSL quando faltam
bibliotecas no Python atual.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

# ------------------------------------------------------------------ raízes
RAIZ = Path(__file__).resolve().parents[1]          # raiz do repositório
SRC = RAIZ / "src"
SAIDAS = RAIZ / "saidas"                             # único lugar onde o main.py grava (ignorado pelo Git)

# ---------------------------------------------------------- configurações
CONFIGS = RAIZ / "configs"
PERFIL_BASE = CONFIGS / "stage24c_pilot_ddpg_base_seed0_v1.json"
PERFIL_UVF = CONFIGS / "stage24c_pilot_ddpg_uvf_seed0_v1.json"
PERFIL_TD3BC_UVF = CONFIGS / "stage23_td3bc_uvf_seed0_v1.json"
CENARIOS_DEV20 = CONFIGS / "stage20b_pilot_evaluation_scenarios_v1.json"

# --------------------------------------------------- resultados versionados
RESULTADOS = RAIZ / "resultados"
DDPG = RESULTADOS / "ddpg"
RUN_BASE = DDPG / "base_seed0"            # Etapa 24D: 107 episódios
RUN_UVF = DDPG / "uvf_seed0"              # Etapa 27: 200 episódios
UVF_CLASSICO = DDPG / "uvf_classico" / "uvf_classic.json"
TD3BC = RESULTADOS / "td3bc_vi"           # campanha de 12.000 episódios no computador do Vi (sem pesos)
TD3BC_VALIDACAO = RESULTADOS / "td3bc_validacao400"
MANIFESTO = RESULTADOS / "MANIFESTO_SHA256.txt"

STAGE29_RESULTADOS = RAIZ / "analysis" / "stage29" / "results"
STAGE29_FIGURAS = RAIZ / "analysis" / "stage29" / "figures"

# Checkpoints copiados, byte a byte, de logs/ (conferidos pelo manifesto original).
CHECKPOINTS: dict[str, tuple[Path, str]] = {
    "base0": (RUN_BASE / "checkpoints" / "episode_0000.pt", "DDPG base, ep. 0 (pesos iniciais, iguais aos do UVF)"),
    "base20": (RUN_BASE / "checkpoints" / "episode_0020.pt", "DDPG base, ep. 20 (melhor avaliação do base: 2/20)"),
    "base100": (RUN_BASE / "checkpoints" / "episode_0100.pt", "DDPG base, ep. 100 (última avaliação: 0/20)"),
    "uvf0": (RUN_UVF / "checkpoints" / "episode_0000.pt", "DDPG + UVF, ep. 0 (pesos iniciais)"),
    "uvf60": (RUN_UVF / "checkpoints" / "episode_0060.pt", "DDPG + UVF, ep. 60 (pico: 16/20)"),
    "uvf200": (RUN_UVF / "checkpoints" / "episode_0200.pt", "DDPG + UVF, ep. 200 (final: 5/20)"),
    "td3bc_val_uvf100": (TD3BC_VALIDACAO / "val400_td3bc_uvf_seed0" / "checkpoints" / "episode_0100.pt",
                         "TD3+BC (validação de 400 ep., uvf seed 0), ep. 100"),
}


def execucao_do_checkpoint(chave: str) -> tuple[Path, int]:
    caminho = CHECKPOINTS[chave][0]
    return caminho.parent.parent, int(caminho.stem.split("_")[1])


# --------------------------------------------------------------- imports
def preparar_importacao() -> None:
    """Coloca ``src`` e a raiz no ``sys.path`` (``vsss_ai`` e ``demo``)."""

    for caminho in (str(SRC), str(RAIZ)):
        if caminho not in sys.path:
            sys.path.insert(0, caminho)


DEPENDENCIAS_CIENTIFICAS = ("numpy", "gymnasium", "google.protobuf")
DEPENDENCIAS_DDPG = (*DEPENDENCIAS_CIENTIFICAS, "torch")


def faltando(*modulos: str) -> list[str]:
    ausentes = []
    for nome in modulos:
        try:
            if importlib.util.find_spec(nome) is None:
                ausentes.append(nome)
        except ModuleNotFoundError:
            ausentes.append(nome)
    return ausentes


# ------------------------------------------------------------ integridade
def sha256(caminho: Path) -> str:
    digest = hashlib.sha256()
    with Path(caminho).open("rb") as fluxo:
        for bloco in iter(lambda: fluxo.read(1 << 20), b""):
            digest.update(bloco)
    return digest.hexdigest()


def conferir_manifesto_checkpoint(checkpoint: Path) -> tuple[bool, str, str]:
    """Compara o arquivo com o ``.sha256.json`` gravado pelo próprio treino."""

    manifesto = checkpoint.with_name(checkpoint.name + ".sha256.json")
    esperado = json.loads(manifesto.read_text(encoding="utf-8"))["sha256"]
    obtido = sha256(checkpoint)
    return obtido == esperado, esperado, obtido


COLETA_TD3BC = "01_coleta_final_20261117T073345_942874Z"
DOCUMENTACAO_TD3BC_PUBLICADA = {"LEIA_ME.md", "EVENTOS_OPERACIONAIS.md", "NOTAS_DE_FORMATO.md"}


def nao_publicado(relativo: str) -> bool:
    """Arquivos de ``td3bc_vi/`` que o ``.gitignore`` deixa fora do GitHub.

    Registram caminhos do computador do Vi; ficam só na cópia local e no backup.
    Espelha as regras do ``.gitignore``.
    """

    partes = relativo.split("/")
    if partes[0] != "td3bc_vi" or len(partes) < 2:
        return False
    if relativo in ("td3bc_vi/VALIDACAO.json", f"td3bc_vi/{COLETA_TD3BC}/proveniencia.json"):
        return True
    if relativo.startswith(f"td3bc_vi/{COLETA_TD3BC}/fontes/"):
        return True
    if partes[1] == "02_preregistro_e_perfis":
        return len(partes) > 2 and partes[2] != "pacote_original"
    if partes[1] == "03_documentacao_campanha":
        return len(partes) > 2 and partes[2] not in DOCUMENTACAO_TD3BC_PUBLICADA
    return partes[1] in ("04_queda_energia_diagnostico", "05_retomada_20261116")


def conferir_manifesto_resultados() -> tuple[int, list[str]]:
    """Confere os arquivos listados em ``resultados/MANIFESTO_SHA256.txt``.

    Num clone do GitHub, os arquivos não publicados (``nao_publicado``) estão ausentes
    e não são conferidos; todos os demais precisam existir e ter o SHA-256 registrado.
    """

    divergentes = []
    total = 0
    for linha in MANIFESTO.read_text(encoding="utf-8").splitlines():
        if not linha.strip():
            continue
        esperado, relativo = linha.split(maxsplit=1)
        caminho = RESULTADOS / relativo
        if not caminho.exists() and nao_publicado(relativo):
            continue
        total += 1
        if not caminho.exists() or sha256(caminho) != esperado:
            divergentes.append(relativo)
    return total, divergentes


# --------------------------------------------------------------- leitura
def ler_json(caminho: Path) -> Any:
    return json.loads(Path(caminho).read_text(encoding="utf-8"))


def ler_csv(caminho: Path) -> list[dict[str, str]]:
    with Path(caminho).open(encoding="utf-8", newline="") as fluxo:
        return list(csv.DictReader(fluxo))


def cenarios_dev20() -> list[dict[str, Any]]:
    return ler_json(CENARIOS_DEV20)["scenarios"]


# ------------------------------------------------------------- interface
def configurar_saida_utf8() -> None:
    for fluxo in (sys.stdout, sys.stderr):
        try:
            fluxo.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):
            pass


def titulo(texto: str) -> None:
    linha = "=" * 78
    print(f"\n{linha}\n  {texto}\n{linha}", flush=True)


def secao(texto: str) -> None:
    print(f"\n--- {texto} " + "-" * max(0, 72 - len(texto)), flush=True)


def aviso_historico(texto: str = "") -> None:
    print("\n  [HISTÓRICO] Valores lidos de arquivos gravados durante os experimentos."
          "\n              Nenhum treinamento é executado; nada é recalculado por treino.")
    if texto:
        print(f"              {texto}")


def pausar(interativo: bool) -> None:
    if interativo:
        try:
            input("\n  [Enter] para continuar...")
        except EOFError:
            pass


def perguntar(interativo: bool, texto: str, padrao: str = "") -> str:
    if not interativo:
        return padrao
    try:
        return input(texto).strip() or padrao
    except EOFError:
        return padrao


def relativo(caminho: Path) -> str:
    try:
        return str(Path(caminho).resolve().relative_to(RAIZ)).replace("\\", "/")
    except ValueError:
        return str(caminho)


# ---------------------------------------------------------------- sistema
def esta_no_wsl() -> bool:
    return "microsoft" in platform.uname().release.lower()


def wsl_disponivel() -> bool:
    return os.name == "nt" and shutil.which("wsl.exe") is not None


def venv_wsl_existe() -> bool:
    # bin/python é um link simbólico Linux, ilegível pelo Windows; pyvenv.cfg é um arquivo comum.
    return (RAIZ / ".venv" / "pyvenv.cfg").exists()


def caminho_wsl(caminho: Path) -> str:
    """``C:\\Users\\...`` -> ``/mnt/c/Users/...``; caminhos Linux voltam iguais."""

    texto = str(Path(caminho).resolve())
    if texto.startswith("/"):
        return texto
    return f"/mnt/{texto[0].lower()}{texto[2:].replace(chr(92), '/')}"


def executar_no_wsl(argumentos: list[str]) -> int:
    comando = (
        f"cd '{caminho_wsl(RAIZ)}' && '{caminho_wsl(RAIZ / '.venv' / 'bin' / 'python')}' "
        f"main.py " + " ".join(argumentos)
    )
    print("  Abrindo no WSL (.venv do projeto)...\n", flush=True)
    return subprocess.call(["wsl.exe", "-e", "bash", "-lc", comando])


def abrir_arquivo(caminho: Path) -> None:
    caminho = Path(caminho)
    try:
        if os.name == "nt":
            os.startfile(str(caminho))  # type: ignore[attr-defined]
            return
        if esta_no_wsl():
            convertido = subprocess.run(["wslpath", "-w", str(caminho)], capture_output=True,
                                        text=True, check=True).stdout.strip()
            subprocess.Popen(["explorer.exe", convertido])
            return
        if shutil.which("xdg-open"):
            subprocess.Popen(["xdg-open", str(caminho)])
            return
    except (OSError, subprocess.SubprocessError) as erro:
        print(f"  Não foi possível abrir automaticamente ({erro}).")
    print(f"  Abra manualmente: {caminho}")
