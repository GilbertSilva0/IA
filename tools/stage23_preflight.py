#!/usr/bin/env python3
"""Etapa 23: preflight do computador de destino -> READY ou NOT_READY (não treina).

Itens CRÍTICOS impedem o início; AVISOS são listados com a ação recomendada.
Grava logs/stage23/preflight.json. Com --quick (usado por 'start') pula o
benchmark e o teste de persistência; o 'check' completo inclui uma campanha
SINTÉTICA curta (ambiente falso, sem FIRASim, sem treino real) desacoplada do
terminal para validar a persistência do supervisor nesta máquina.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
STATE = ROOT / "logs" / "stage23"
MIN_FREE_GB_CRITICAL = 10.0
MIN_FREE_GB_WARN = 20.0


class Report:
    def __init__(self) -> None:
        self.items: list[dict[str, Any]] = []

    def add(self, name: str, ok: bool, detail: Any = "", *, critical: bool = True, fix: str = "") -> bool:
        level = "OK" if ok else ("CRITICAL" if critical else "WARN")
        self.items.append({"check": name, "level": level, "detail": detail, "fix": "" if ok else fix})
        return ok

    @property
    def ready(self) -> bool:
        return not any(i["level"] == "CRITICAL" for i in self.items)


def is_wsl() -> bool:
    return bool(os.environ.get("WSL_DISTRO_NAME")) or "microsoft" in platform.release().lower()


def run(cmd: list[str], timeout: float = 60) -> subprocess.CompletedProcess:
    # Programas do Windows (powercfg, powershell) respondem na página de código local
    # (ex.: cp850 em pt-BR); bytes não UTF-8 não podem derrubar o preflight.
    # stdin=DEVNULL: powershell.exe/powercfg.exe via interop do WSL consomem a entrada de quem
    # chamou e roubariam a confirmação SIM pedida depois pelo 'start'.
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
                          stdin=subprocess.DEVNULL)


def check_system(report: Report) -> None:
    info = {"platform": platform.platform(), "python": platform.python_version(), "wsl": is_wsl(),
            "cpu_count": os.cpu_count(), "distro": os.environ.get("WSL_DISTRO_NAME")}
    if Path("/etc/os-release").exists():
        match = re.search(r'PRETTY_NAME="([^"]+)"', Path("/etc/os-release").read_text(encoding="utf-8"))
        info["os"] = match.group(1) if match else "Linux"
    report.add("sistema operacional Linux/WSL2", sys.platform.startswith("linux"), info,
               fix="use Ubuntu (nativo ou WSL2); veja COMECE_AQUI_TREINAMENTO.md")
    report.add("Python >= 3.12", sys.version_info >= (3, 12), platform.python_version(),
               fix="rode bash scripts/install_external_linux.sh --install-system --device cpu")


def check_packages(report: Report) -> None:
    from remote_environment_check import check_python

    result = check_python()
    mismatched = {k: v for k, v in result["packages"].items() if not v.get("matches")}
    report.add("pacotes Python nas versões fixadas", not mismatched, mismatched or "todas conferem",
               fix="rode bash scripts/install_external_linux.sh --device cpu (recria o .venv)")
    try:
        import vsss_ai

        location = Path(vsss_ai.__file__).resolve()
        inside = (ROOT / "src").resolve() in location.parents
        report.add("projeto importado DESTA pasta", inside, str(location),
                   fix="o .venv aponta para outra cópia; rode o instalador nesta pasta")
    except Exception as error:  # noqa: BLE001
        report.add("projeto importável", False, f"{type(error).__name__}: {error}",
                   fix="rode bash scripts/install_external_linux.sh --device cpu")
    import torch

    report.add("PyTorch / dispositivo", True, {"torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
                                               "devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
                                               if torch.cuda.is_available() else [], "recommended": "cpu"}, critical=False)


def check_integrity(report: Report) -> None:
    from stage23_orchestrator import DEFAULT_PROTOCOL, load_json, validate_comparison, verify_hashes

    protocol = load_json(DEFAULT_PROTOCOL)
    hashes = verify_hashes(protocol)
    report.add("integridade SHA-256 (pré-registro, perfis, guardas, BC16, dados, cenários)", not hashes,
               hashes or f"{protocol['protocol_id']}: conferido",
               fix="arquivos alterados ou incompletos: extraia o ZIP original de novo (confira o .sha256)")
    comparison = validate_comparison(protocol)
    report.add("equivalência base x uvf (só a recompensa difere)", not comparison, comparison or "6 perfis equivalentes",
               fix="perfis divergentes do pré-registro: extraia o ZIP original de novo")
    manifest = ROOT / "PACKAGE_MANIFEST.sha256.json"
    if manifest.exists():
        import hashlib

        entries = json.loads(manifest.read_text(encoding="utf-8"))["files"]
        bad = [e["path"] for e in entries if not (ROOT / e["path"]).exists()
               or hashlib.sha256((ROOT / e["path"]).read_bytes()).hexdigest() != e["sha256"]]
        report.add("manifesto do pacote", not bad, bad[:10] or f"{len(entries)} arquivos conferidos",
                   fix="extraia o ZIP original de novo, sem editar arquivos")


def check_science_assets(report: Report) -> None:
    from stage23_orchestrator import DEFAULT_PROTOCOL, load_json, resolve
    from vsss_ai.ddpg.critic_warmup import module_fingerprint
    from vsss_ai.ddpg.initialization import apply_actor_initialization, reward_identity
    from vsss_ai.ddpg.td3 import TD3Agent, make_agent
    from vsss_ai.experiment_config import load_experiment_profile

    protocol = load_json(DEFAULT_PROTOCOL)
    try:
        profile = load_experiment_profile(resolve(protocol["runs"][0]["profile"]))
        agent = make_agent(profile.ddpg, profile.algorithm, seed=0, root=ROOT)
        info = apply_actor_initialization(agent, resolve(protocol["actor"]["checkpoint"]))
        ok = (isinstance(agent, TD3Agent) and info["actor_fingerprint"] == protocol["actor"]["weights_fingerprint"]
              and module_fingerprint(agent.actor_target) == protocol["actor"]["weights_fingerprint"])
        report.add("Actor BC16 carregado no TD3+BC (impressão digital)", ok, info["actor_fingerprint"][:16],
                   fix="checkpoint BC16 corrompido ou ausente: extraia o ZIP de novo")
        report.add("demonstrações do UVF (4.547 de treino)", len(agent.demonstrations) == 4547,
                   len(agent.demonstrations), fix="CSV de demonstrações ausente/alterado: extraia o ZIP de novo")
        rewards = {r["variant"]: reward_identity(load_experiment_profile(resolve(r["profile"])).environment_config())
                   for r in protocol["runs"][:2]}
        report.add("recompensa por variante", rewards == {"base": "base_original",
                                                          "uvf": "base_plus_uvf_shaping:uvf_v2_beta_0_01:beta=0.01"},
                   rewards, fix="perfis alterados: extraia o ZIP de novo")
        env = profile.environment_config()
        report.add("ambiente corrigido v2_physical_contact", env.collision_model == "v2_physical_contact",
                   env.collision_model, fix="perfis alterados: extraia o ZIP de novo")
    except Exception as error:  # noqa: BLE001
        report.add("ativos científicos (BC16, demonstrações, perfis)", False, f"{type(error).__name__}: {error}",
                   fix="extraia o ZIP original de novo e reinstale o .venv")


def check_firasim(report: Report, *, start: bool) -> None:
    binary = ROOT / "third_party" / "FIRASim" / "bin" / "FIRASim"
    if not report.add("FIRASim compilado", binary.exists() and os.access(binary, os.X_OK), str(binary),
                      fix="rode bash scripts/install_external_linux.sh --install-system --device cpu"):
        return
    display = os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    if not report.add("sessão gráfica (DISPLAY/WAYLAND)", bool(display), display,
                      fix="WSL: wsl --update (WSLg); Linux: rode dentro da sessão gráfica"):
        return
    if start:
        launch = run(["bash", str(ROOT / "scripts" / "start_external_firasim_gui.sh")], timeout=120)
        if launch.returncode != 0:
            report.add("FIRASim iniciado e validado", False, (launch.stdout + launch.stderr)[-800:],
                       fix="feche FIRASim duplicados (pkill -x FIRASim) e rode bash scripts/stage23_campaign.sh firasim")
            return
    instances = run(["pgrep", "-x", "FIRASim"]).stdout.split()
    report.add("exatamente UMA instância do FIRASim", len(instances) == 1, instances,
               fix="pkill -x FIRASim; depois bash scripts/stage23_campaign.sh firasim")
    if len(instances) != 1:
        return
    from remote_environment_check import check_firasim as simulator_check

    result = simulator_check(True, 20)
    gui = result.get("gui", {})
    report.add("comunicação com o simulador (janela, quadros de visão)", bool(gui.get("success")),
               {k: gui.get(k) for k in ("window", "vision")}, fix="reinicie: pkill -x FIRASim; bash scripts/stage23_campaign.sh firasim")
    sim = result.get("simulation") or {}
    report.add("passo do ambiente v2 no FIRASim", sim.get("collision_model") == "v2_physical_contact" and sim.get("steps", 0) > 0,
               {k: sim.get(k) for k in ("collision_model", "steps", "mean_step_s", "client_stats")},
               fix="verifique a janela do FIRASim e a rede local (multicast 224.0.0.1:10002)")
    renderer = gui.get("renderer") or {}
    report.add("renderizador gráfico", renderer.get("available", False) is not False,
               {k: renderer.get(k) for k in ("renderer", "software_renderer")}, critical=False,
               fix="renderização por software funciona, mas é mais lenta; atualize o driver/WSLg se possível")
    ports = run(["ss", "-lunp"]).stdout if shutil.which("ss") else ""
    owners = [line for line in ports.splitlines() if ":20011" in line]
    foreign = [line for line in owners if "FIRASim" not in line]
    report.add("porta de comandos 20011/UDP sem conflito", not foreign, owners or "sem conflito",
               fix="encerre o outro programa que usa a porta 20011")


def check_disk_and_writes(report: Report) -> None:
    free_gb = shutil.disk_usage(ROOT).free / 1e9
    report.add(f"espaço livre >= {MIN_FREE_GB_CRITICAL:.0f} GB", free_gb >= MIN_FREE_GB_CRITICAL, f"{free_gb:.1f} GB",
               fix="libere espaço no disco (a campanha usa até ~5 GB)")
    if free_gb >= MIN_FREE_GB_CRITICAL:
        report.add(f"espaço livre recomendado >= {MIN_FREE_GB_WARN:.0f} GB", free_gb >= MIN_FREE_GB_WARN, f"{free_gb:.1f} GB",
                   critical=False, fix="recomenda-se mais folga para checkpoints e resultados")
    if str(ROOT).startswith("/mnt/") and is_wsl():
        report.add("pasta no sistema de arquivos do Linux (não /mnt/c)", False, str(ROOT), critical=False,
                   fix="mais rápido e mais seguro extrair em ~/ (ex.: unzip ... -d ~/)")
    try:
        import numpy as np

        from vsss_ai.ddpg.checkpoint import read_checkpoint, save_checkpoint
        from vsss_ai.ddpg.config import DDPGConfig
        from vsss_ai.ddpg.replay_buffer import ReplayBuffer
        from vsss_ai.ddpg.td3 import AlgorithmConfig, TD3Agent

        STATE.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=STATE, prefix="preflight_") as temporary:
            agent = TD3Agent(DDPGConfig(batch_size=4, hidden_sizes=(8, 8), replay_capacity=16), AlgorithmConfig(name="td3"))
            replay = ReplayBuffer(16, 1, 16, seed=0)
            for _ in range(8):
                replay.add(np.zeros(16), np.zeros(1), 0.0, np.zeros(16), False, False)
            path = Path(temporary) / "probe.pt"
            save_checkpoint(path, agent, replay, {"seed": 0, "completed_episodes": 0, "next_episode": 0})
            read_checkpoint(path, require_integrity=True, require_episode_boundary=True)
        report.add("escrita atômica e leitura íntegra de checkpoint", True, str(STATE))
    except Exception as error:  # noqa: BLE001
        report.add("escrita atômica e leitura íntegra de checkpoint", False, f"{type(error).__name__}: {error}",
                   fix=f"verifique permissões de escrita em {STATE}")


def _powercfg_index(subgroup: str, setting: str) -> tuple[int | None, int | None]:
    result = run(["powercfg.exe", "/query", "SCHEME_CURRENT", subgroup, setting], timeout=30)
    values = re.findall(r"0x([0-9a-fA-F]{8})", result.stdout)
    # Saída: ... índice mínimo/máximo/incremento ... e por último AC e DC atuais.
    if len(values) < 2:
        return None, None
    return int(values[-2], 16), int(values[-1], 16)


def check_power(report: Report) -> None:
    if is_wsl():
        if not shutil.which("powercfg.exe"):
            report.add("interoperabilidade com o Windows (powercfg/powershell)", False, "powercfg.exe ausente no PATH",
                       fix="habilite a interop do WSL ([interop] enabled=true em /etc/wsl.conf) e reinicie: wsl --shutdown")
            return
        sleep_ac, sleep_dc = _powercfg_index("SUB_SLEEP", "STANDBYIDLE")
        hibernate_ac, _ = _powercfg_index("SUB_SLEEP", "HIBERNATEIDLE")
        report.add("Windows: suspensão na tomada = Nunca", sleep_ac == 0, {"ac_s": sleep_ac, "dc_s": sleep_dc}, critical=False,
                   fix="Configurações > Sistema > Energia > Suspender (na tomada) = Nunca. "
                       "A janela 'stage23 keepalive' também impede a suspensão por ociosidade")
        report.add("Windows: hibernação na tomada = Nunca", hibernate_ac in (0, None), {"ac_s": hibernate_ac}, critical=False,
                   fix="powercfg /change hibernate-timeout-ac 0 (PowerShell como administrador)")
        battery = run(["powershell.exe", "-NoProfile", "-Command",
                       "Get-CimInstance Win32_Battery | Select-Object -ExpandProperty BatteryStatus"], timeout=30).stdout.split()
        if battery:
            on_ac = "2" in battery
            report.add("notebook ligado na tomada", on_ac, {"BatteryStatus": battery},
                       fix="conecte o carregador; a campanha dura dias e a bateria acabaria")
        report.add("Windows Update não reinicia durante a campanha", False, "não verificável automaticamente", critical=False,
                   fix="Configurações > Windows Update > Pausar atualizações (1 a 5 semanas)")
        keepalive = run(["powershell.exe", "-NoProfile", "-Command", "Write-Output ok"], timeout=30)
        report.add("PowerShell acessível do WSL (manutenção da instância)", keepalive.stdout.strip() == "ok",
                   keepalive.stdout.strip() or keepalive.stderr[-200:],
                   fix="habilite a interop do WSL ([interop] enabled=true em /etc/wsl.conf) e rode wsl --shutdown")
    else:
        inhibit = shutil.which("systemd-inhibit") is not None
        report.add("Linux: inibidor de suspensão (systemd-inhibit)", inhibit, inhibit, critical=False,
                   fix="sem systemd-inhibit, desative a suspensão automática nas configurações de energia")
        linger = run(["loginctl", "show-user", os.environ.get("USER", ""), "-p", "Linger"]).stdout.strip() if shutil.which("loginctl") else ""
        report.add("Linux: processos sobrevivem ao logout (linger)", linger.endswith("yes"), linger or "desconhecido",
                   critical=False, fix="sudo loginctl enable-linger $USER (ou não faça logout durante a campanha)")


def check_campaign_state(report: Report) -> None:
    from stage23_orchestrator import DEFAULT_PROTOCOL, SYNTHETIC_MARKER, Campaign, campaign_status

    if (STATE / SYNTHETIC_MARKER).exists():
        report.add("diretório da campanha real limpo", False, str(STATE), fix="remova logs/stage23 (contém teste sintético)")
        return
    campaign = Campaign(DEFAULT_PROTOCOL, STATE)
    status = campaign_status(campaign)
    report.add("nenhuma campanha já em execução", not status["lock_held"], status["campaign_state"],
               fix="a campanha já está rodando: use status/stop em vez de start")
    report.add("estado da campanha", True, {"state": status["campaign_state"], "executed": status["executed_episodes"],
                                            "planned": status["planned_episodes"]}, critical=False)


def check_persistence(report: Report) -> None:
    """Campanha SINTÉTICA curta, desacoplada (setsid), em diretório temporário."""

    state = Path(tempfile.mkdtemp(prefix="stage23_persistence_"))
    try:
        cmd = ["bash", str(ROOT / "scripts" / "stage23_campaign.sh"), "start", "--synthetic", "--no-keepalive",
               "--state-dir", str(state), "--synthetic-episodes", "2", "--synthetic-every", "1", "--synthetic-runs", "2"]
        launched = run(cmd, timeout=120)
        if launched.returncode != 0:
            report.add("persistência do supervisor (campanha sintética desacoplada)", False,
                       (launched.stdout + launched.stderr)[-800:], fix="veja a mensagem; reinstale o .venv se necessário")
            return
        deadline = time.time() + 900
        final = {}
        while time.time() < deadline:
            path = state / "campaign_state.json"
            final = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            if final.get("state") in ("COMPLETED", "BLOCKED") and final.get("results_zip"):
                break
            time.sleep(5)
        from stage23_report import verify_pack

        ok = final.get("state") == "COMPLETED" and final.get("results_zip") and not verify_pack(Path(final["results_zip"]))
        report.add("persistência do supervisor (campanha sintética desacoplada)", bool(ok),
                   {"state": final.get("state"), "reason": final.get("reason")},
                   fix=f"veja {state}/supervisor.log")
    finally:
        if report.items and report.items[-1]["level"] == "OK":
            shutil.rmtree(state, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="pula benchmark e teste de persistência (usado por start)")
    parser.add_argument("--skip-persistence-test", action="store_true")
    parser.add_argument("--no-start-firasim", action="store_true", help="não tenta abrir o FIRASim")
    parser.add_argument("--offline", action="store_true", help="sem FIRASim (só integridade/pacote; nunca READY para treinar)")
    args = parser.parse_args()
    report = Report()
    check_system(report)
    check_packages(report)
    check_integrity(report)
    check_science_assets(report)
    if args.offline:
        report.add("FIRASim verificado", False, "modo --offline", fix="rode o check completo no computador de destino")
    else:
        check_firasim(report, start=not args.no_start_firasim)
    check_disk_and_writes(report)
    check_power(report)
    check_campaign_state(report)
    if not args.quick and not args.skip_persistence_test and report.ready:
        print("teste de persistência: campanha sintética desacoplada (ambiente falso, ~2-6 min)...", flush=True)
        check_persistence(report)
    verdict = "READY" if report.ready else "NOT_READY"
    document = {"verdict": verdict, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "root": str(ROOT),
                "quick": args.quick, "items": report.items}
    STATE.mkdir(parents=True, exist_ok=True)
    (STATE / "preflight.json").write_text(json.dumps(document, indent=2, ensure_ascii=False, default=str) + "\n",
                                          encoding="utf-8")
    for item in report.items:
        mark = {"OK": "  ok ", "WARN": "AVISO", "CRITICAL": "FALHA"}[item["level"]]
        print(f"[{mark}] {item['check']}")
        if item["level"] != "OK":
            print(f"         {item['detail']}")
            print(f"         -> {item['fix']}")
    problems = [i["check"] for i in report.items if i["level"] == "CRITICAL"]
    print()
    print(verdict if not problems else f"{verdict}: {len(problems)} item(ns) crítico(s): {problems}")
    return 0 if report.ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
