#!/usr/bin/env python3
"""Etapa 24C: supervisão do DDPG original (base x UVF) — piloto e campanha.

Reaproveita, sem alterar, as primitivas operacionais da Etapa 23
(``tools/stage23_orchestrator.py``): trava exclusiva por diretório, trava global
do simulador (compartilhada com a Etapa 23), estado/diário da campanha,
classificação das execuções (concluída, parada pela guarda, interrompida,
recomeço precoce), retomada do último checkpoint íntegro, FIRASim, status e stop.
Próprios desta etapa: validação científica do DDPG, comandos de treino SEM
inicialização (nenhum --init-*), referência do UVF clássico e relatório.

Subcomandos: validate | plan | supervise | status | stop | summary | pack
  --pilot     usa configs/stage24c_pilot_protocol_v1.json e logs/stage24c_ddpg_pilot
  (padrão)    campanha configs/stage24c_ddpg_protocol_v1.json e logs/stage24c_ddpg
A campanha é recusada enquanto os perfis tiverem execution_authorized=false.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from tools import stage23_orchestrator as s23  # noqa: E402
from tools.stage23_orchestrator import (  # noqa: E402
    GLOBAL_SIMULATOR_LOCK, LOCK_FILE, STOP_MARKER, SYNTHETIC_MARKER, CampaignLock, campaign_status, ensure_firasim,
    load_json, resolve, run_state, sha256, stop, utc_now,
)

PILOT_PROTOCOL = ROOT / "configs" / "stage24c_pilot_protocol_v1.json"
CAMPAIGN_PROTOCOL = ROOT / "configs" / "stage24c_ddpg_protocol_v1.json"
PILOT_STATE = ROOT / "logs" / "stage24c_ddpg_pilot"
CAMPAIGN_STATE = ROOT / "logs" / "stage24c_ddpg"
REAL_STATES = (PILOT_STATE, CAMPAIGN_STATE)
TEMPLATE_BLOCKS = ("methodology_contract", "environment_contract", "ddpg", "environment")
EXPECTED_REWARD = {
    "base": {"progress_scale": 1.0, "base_step_penalty": 0.01},
    "uvf": {"progress_scale": 0.0, "base_step_penalty": 0.0},
}
COMMON_REWARD = {"success_reward": 10.0, "collision_penalty": -10.0, "out_of_bounds_penalty": -10.0,
                 "uvf_reward_profile": "uvf_eq2_replaces_progress_v1", "uvf_beta": 1.0,
                 "uvf_relative_step_penalty": 0.01, "vmax_mps": 0.5}


class Campaign(s23.Campaign):
    def __init__(self, protocol_path: Path, state_dir: Path, *, synthetic: bool = False) -> None:
        super().__init__(protocol_path, state_dir, synthetic=synthetic)
        for real_state in REAL_STATES:
            real = real_state.resolve()
            if self.synthetic and (self.state_dir == real or real in self.state_dir.parents):
                raise SystemExit(f"modo sintético não pode usar {real.name} (resultados reais)")

    @property
    def is_pilot(self) -> bool:
        return self.protocol.get("kind") == "pilot"


# --------------------------------------------------------------- integridade
def hash_checks(protocol: dict[str, Any]) -> list[tuple[str, str]]:
    checks = [(protocol["preregistration"]["path"], protocol["preregistration"]["sha256"]),
              (protocol["reference_template"]["path"], protocol["reference_template"]["sha256"]),
              (protocol["evaluation"]["scenarios"], protocol["evaluation"]["scenarios_sha256"])]
    for run in protocol["runs"]:
        checks += [(run["profile"], run["profile_sha256"]), (run["guard"], run["guard_sha256"])]
        if "definitive_source_profile" in run:
            checks.append((run["definitive_source_profile"], run["definitive_source_sha256"]))
    if "definitive_protocol" in protocol:
        checks.append((protocol["definitive_protocol"]["path"], protocol["definitive_protocol"]["sha256"]))
    return checks


def verify_hashes(protocol: dict[str, Any]) -> list[str]:
    problems = []
    for relative, expected in hash_checks(protocol):
        path = resolve(relative)
        if not path.exists():
            problems.append(f"ausente: {relative}")
        elif sha256(path) != expected:
            problems.append(f"hash divergente: {relative}")
    return problems


def validate_comparison(protocol: dict[str, Any], *, require_full_budget: bool = True) -> list[str]:
    """DDPG original, inicialização aleatória; base e uvf diferem só na recompensa (pré-registro, seção 4)."""

    from vsss_ai.experiment_config import load_experiment_profile
    from vsss_ai.imitation.scenarios import assert_not_reserved

    problems: list[str] = []
    template = load_json(resolve(protocol["reference_template"]["path"]))
    documents = {r["run_key"]: load_json(resolve(r["profile"])) for r in protocol["runs"]}
    seeds = sorted({r["seed"] for r in protocol["runs"]})
    if sorted((r["variant"], r["seed"]) for r in protocol["runs"]) != sorted((v, s) for v in ("base", "uvf") for s in seeds):
        problems.append("o protocolo deve ter exatamente base e uvf para cada seed")
    if require_full_budget:
        if seeds != sorted(protocol["seeds"]["training"]):
            problems.append("seeds das execuções divergem do protocolo")
        if sum(r["episodes"] for r in protocol["runs"]) != protocol["budget"]["planned_training_episodes"]:
            problems.append("orçamento planejado divergente")
        if len({r["episodes"] for r in protocol["runs"]}) != 1:
            problems.append("todas as execuções devem ter o mesmo orçamento")
    for run in protocol["runs"]:
        key, doc = run["run_key"], documents[run["run_key"]]
        try:
            profile = load_experiment_profile(resolve(run["profile"]))
        except Exception as error:  # noqa: BLE001
            problems.append(f"{key}: perfil inválido: {error}")
            continue
        env = profile.environment_config()
        if "algorithm" in doc or profile.algorithm is not None:
            problems.append(f"{key}: perfil com bloco algorithm (o DDPG original não tem TD3/BC)")
        if (profile.execution.variant, profile.execution.seed, profile.execution.episodes) != (run["variant"], run["seed"], run["episodes"]):
            problems.append(f"{key}: variante/seed/episódios do perfil divergem do protocolo")
        if env.use_uvf_reward != (run["variant"] == "uvf"):
            problems.append(f"{key}: use_uvf_reward errado para a variante")
        if env.collision_model != "v2_physical_contact":
            problems.append(f"{key}: ambiente não é v2_physical_contact")
        for block in TEMPLATE_BLOCKS:
            if doc[block] != template[block]:
                problems.append(f"{key}: bloco {block} difere do template DDPG 19A")
        expected_reward = {**COMMON_REWARD, **EXPECTED_REWARD[run["variant"]]}
        if doc["reward"] != expected_reward:
            problems.append(f"{key}: bloco reward difere do pré-registrado para {run['variant']}")
        execution = doc["execution"]
        if (execution["checkpoint_every"], execution["evaluation_frequency"]) != (protocol["checkpoint_every"],
                                                                                   protocol["evaluation_every_episodes"]):
            problems.append(f"{key}: frequências de checkpoint/avaliação divergem do protocolo")
        if Path(run["guard"]).name != ("stage20b_guard_base_v1.json" if run["variant"] == "base" else "stage24c_guard_uvf_eq2_v1.json"):
            problems.append(f"{key}: guarda não corresponde à variante")
        else:
            guard = load_json(resolve(run["guard"]))
            if abs(guard["max_episode_mean_q"] - 2 * run["q_bound"]) > 1e-3:
                problems.append(f"{key}: guarda de Q diferente de 2x o limite teórico")
    for seed in seeds:
        pair = {r["variant"]: documents[r["run_key"]] for r in protocol["runs"] if r["seed"] == seed}
        if len(pair) != 2:
            continue
        strip = lambda d: {k: v for k, v in d.items() if k not in ("profile_id", "description", "reward", "execution")}  # noqa: E731
        if strip(pair["base"]) != strip(pair["uvf"]):
            problems.append(f"seed {seed}: base e uvf diferem fora de reward/execution/profile_id/description")
        eb, eu = dict(pair["base"]["execution"]), dict(pair["uvf"]["execution"])
        eb.pop("variant"); eu.pop("variant")
        if eb != eu:
            problems.append(f"seed {seed}: blocos execution diferem além da variante")
        differing = sorted(k for k in pair["base"]["reward"] if pair["base"]["reward"][k] != pair["uvf"]["reward"][k])
        if differing != ["base_step_penalty", "progress_scale"]:
            problems.append(f"seed {seed}: recompensas diferem em {differing} (esperado: progress_scale e base_step_penalty)")
    scenarios_path = resolve(protocol["evaluation"]["scenarios"])
    try:
        assert_not_reserved(scenarios_path, load_json(scenarios_path))
    except Exception as error:  # noqa: BLE001
        problems.append(f"cenários de avaliação reservados/inválidos: {error}")
    return problems


def authorization_problems(protocol: dict[str, Any]) -> list[str]:
    return [f"{r['run_key']}: execution_authorized=false (campanha bloqueada até a revisão do piloto)"
            for r in protocol["runs"] if not load_json(resolve(r["profile"]))["execution"]["execution_authorized"]]


# ------------------------------------------------------------------ execuções
def decide(campaign: Campaign, run: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    state = run_state(campaign.run_dir(run), run["episodes"])
    if state["state"] == "completed":
        return "skip_completed", state
    if state["state"] == "stopped_by_guard":
        return "skip_stopped_by_guard", state
    if state["state"] == "not_started":
        return "start", state
    if state["state"] == "early_abort":
        return "restart_after_early_abort", state
    return "resume", state


def trainer(campaign: Campaign) -> list[str]:
    if campaign.synthetic:
        return [sys.executable, str(ROOT / "tools" / "stage23_synthetic_trainer.py")]
    return [sys.executable, str(ROOT / "ddpg" / "train.py")]


def commands(campaign: Campaign, run: dict[str, Any], device: str) -> dict[str, list[str]]:
    protocol, run_dir = campaign.protocol, campaign.run_dir(run)
    evaluation = str(resolve(protocol["evaluation"]["scenarios"]))
    every = str(protocol["evaluation_every_episodes"])
    return {
        # Nenhum --init-actor/--init-critic/--init-replay: inicialização aleatória reprodutível.
        "start": trainer(campaign) + [
            "--experiment-config", str(resolve(run["profile"])), "--run-id", run["run_id"], "--output-dir", str(run_dir),
            "--guard-config", str(resolve(run["guard"])), "--evaluate-initial", "--evaluation-scenarios", evaluation,
            "--allow-long-training", "--device", device],
        "resume": trainer(campaign) + [
            "--recover", str(run_dir), "--episodes", str(run["episodes"]), "--variant", run["variant"],
            "--seed", str(run["seed"]), "--checkpoint-every", str(protocol["checkpoint_every"]),
            "--evaluation-frequency", every, "--evaluation-scenarios", evaluation, "--allow-long-training",
            "--device", device],
    }


def uvf_reference(campaign: Campaign) -> bool:
    """UVF clássico nos mesmos cenários e ambiente (sem aprendizado); uma vez por diretório."""

    target = campaign.state_dir / "uvf_reference"
    if (target / "uvf_classic.json").exists() or campaign.synthetic:
        return True
    target.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(ROOT / "tools" / "evaluate_uvf_baseline.py"),
               "--scenarios", str(resolve(campaign.protocol["evaluation"]["scenarios"])),
               "--collision-model", "v2_physical_contact", "--output-prefix", str(target / "uvf_classic")]
    result = subprocess.run(command, cwd=ROOT)
    campaign.journal({"event": "uvf_reference", "returncode": result.returncode})
    return result.returncode == 0


def supervise(campaign: Campaign, *, device: str, skip_environment_check: bool = False) -> int:
    lock = CampaignLock(campaign.state_dir / LOCK_FILE)
    if not lock.acquire():
        print("BLOQUEADO: outra instância já está em execução neste diretório", flush=True)
        return 3
    simulator_lock = None
    if not campaign.synthetic:
        simulator_lock = CampaignLock(GLOBAL_SIMULATOR_LOCK)
        if not simulator_lock.acquire():
            lock.release()
            print("BLOQUEADO: outra campanha (Etapa 23 ou 24C) já está usando o FIRASim", flush=True)
            return 3
    stop_heartbeat = threading.Event()
    try:
        if campaign.synthetic:
            (campaign.state_dir / SYNTHETIC_MARKER).write_text("resultados sintéticos de teste; não científicos\n",
                                                              encoding="utf-8")
        (campaign.state_dir / STOP_MARKER).unlink(missing_ok=True)
        problems = verify_hashes(campaign.protocol) + validate_comparison(campaign.protocol,
                                                                          require_full_budget=not campaign.synthetic)
        if not campaign.synthetic:
            problems += authorization_problems(campaign.protocol)
        if problems:
            campaign.set_state(state="BLOCKED", reason=f"integridade/autorização reprovada: {problems}")
            print(f"BLOQUEADO: {problems}", flush=True)
            return 2
        campaign.set_state(state="RUNNING", supervisor_pid=s23.os.getpid(), host=s23.socket.gethostname(),
                           started_utc=utc_now(), heartbeat_utc=utc_now(), reason=None)
        threading.Thread(target=s23._heartbeat, args=(campaign, stop_heartbeat, 2.0 if campaign.synthetic else 30.0),
                         daemon=True).start()
        campaign.journal({"event": "supervisor_start", "pid": s23.os.getpid(), "device": device})
        if not campaign.synthetic and not skip_environment_check:
            if not ensure_firasim(campaign):
                return _finish(campaign, "BLOCKED", "FIRASim não pôde ser iniciado/validado")
            if not uvf_reference(campaign):
                return _finish(campaign, "BLOCKED", "avaliação de referência do UVF clássico falhou")
        max_attempts = int(campaign.protocol["operational_policy"]["max_recovery_attempts_without_progress"])
        for run in campaign.runs:
            attempts, best_episodes = 0, None
            while True:
                if (campaign.state_dir / STOP_MARKER).exists():
                    return _finish(campaign, "STOPPED_BY_REQUEST", "parada solicitada; use resume")
                action, state = decide(campaign, run)
                best_episodes = state.get("episodes", 0) if best_episodes is None else best_episodes
                campaign.set_state(active_run=run["run_key"], active_action=action)
                campaign.journal({"event": "decision", "run": run["run_key"], "action": action, "state": state})
                print(f"[{run['order']}/{len(campaign.runs)}] {run['run_key']}: {action} "
                      f"({state['state']}, {state.get('episodes', 0)} episódios)", flush=True)
                if action.startswith("skip"):
                    break
                cmd = commands(campaign, run, device)
                run_dir = campaign.run_dir(run)
                if action == "restart_after_early_abort":
                    preserved = run_dir.with_name(f"{run_dir.name}_early_abort_{time.strftime('%Y%m%d_%H%M%S')}")
                    run_dir.rename(preserved)
                    campaign.journal({"event": "early_abort_preserved", "run": run["run_key"], "path": str(preserved)})
                    action = "start"
                returncode = subprocess.run(cmd[action], cwd=ROOT).returncode if ensure_firasim(campaign) else 99
                after = run_state(run_dir, run["episodes"])
                campaign.journal({"event": "run_exit", "run": run["run_key"], "returncode": returncode, "after": after})
                if after["state"] in ("completed", "stopped_by_guard"):
                    if after["state"] == "stopped_by_guard":
                        print(f"GUARDA interrompeu {run['run_key']}: {after['guard_events']}; seguindo", flush=True)
                    break
                if after["state"] == "stopped_by_request":
                    return _finish(campaign, "STOPPED_BY_REQUEST", "parada solicitada; use resume")
                if after.get("episodes", 0) > best_episodes:
                    attempts, best_episodes = 0, after["episodes"]
                attempts += 1
                campaign.journal({"event": "operational_failure", "run": run["run_key"], "returncode": returncode,
                                  "state": after["state"], "episodes": after.get("episodes"),
                                  "attempt_without_progress": attempts})
                print(f"FALHA OPERACIONAL em {run['run_key']} (código {returncode}, {after['state']}); "
                      f"tentativa {attempts}/{max_attempts}", flush=True)
                if attempts >= max_attempts:
                    return _finish(campaign, "BLOCKED", f"{run['run_key']}: {attempts} falhas operacionais seguidas "
                                                        f"sem progresso (último estado {after['state']}); rode resume")
                time.sleep(0 if campaign.synthetic else 30)
        return _finish(campaign, "COMPLETED", "todas as posições processadas (concluídas ou paradas pela guarda)")
    finally:
        stop_heartbeat.set()
        if simulator_lock is not None:
            simulator_lock.release()
        lock.release()


def _finish(campaign: Campaign, state: str, reason: str) -> int:
    campaign.set_state(state=state, reason=reason, finished_utc=utc_now(), active_run=None, active_action=None)
    campaign.journal({"event": "supervisor_finish", "state": state, "reason": reason})
    print(f"{'PILOTO' if campaign.is_pilot else 'CAMPANHA'} {state}: {reason}", flush=True)
    from tools import stage24c_report

    try:
        report = stage24c_report.generate(campaign)
        archive = stage24c_report.pack(campaign)
        campaign.set_state(report=str(report), results_zip=str(archive))
        print(f"relatório: {report}\npacote: {archive}", flush=True)
    except Exception as error:  # noqa: BLE001
        campaign.journal({"event": "report_failed", "error": f"{type(error).__name__}: {error}"})
        print(f"falha ao gerar relatório/pacote: {error}; rode 'summary' e 'pack'", flush=True)
    return {"COMPLETED": 0, "STOPPED_BY_REQUEST": 0, "BLOCKED": 2}.get(state, 1)


def print_status(campaign: Campaign) -> int:
    status = campaign_status(campaign)
    recorded = status["recorded_state"]
    label = "PILOTO DDPG" if campaign.is_pilot else "CAMPANHA DDPG"
    print(f"{label}: {status['campaign_state']}" + ("  [SINTÉTICA]" if status["synthetic"] else ""))
    if status["campaign_state"] == "OPERATIONAL_DROP":
        print("  >>> o supervisor não está ativo, mas não registrou término. Rode resume.")
    if recorded.get("reason"):
        print(f"  motivo: {recorded['reason']}")
    if recorded.get("heartbeat_utc"):
        print(f"  último sinal do supervisor: {recorded['heartbeat_utc']}  (PID {recorded.get('supervisor_pid')})")
    print(f"  episódios de treino: {status['executed_episodes']} executados de {status['planned_episodes']} planejados")
    print(f"{'#':>2} {'execução':24s} {'estado':20s} {'episódios':>11s} {'guarda':>6s}")
    for row in status["runs"]:
        print(f"{row['order']:>2} {row['run_key']:24s} {row['state']:20s} {row['episodes']:>5d}/{row['target']:<5d} "
              f"{row['guard_events']:>6d}")
    return 0


def synthetic_protocol(state_dir: Path, source: Path, episodes: int, every: int) -> Path:
    """Cópia do protocolo com perfis reduzidos e autorizados (só para testar a automação)."""

    target = state_dir / "synthetic_protocol.json"
    if target.exists():
        return target
    protocol = json.loads(Path(source).read_text(encoding="utf-8"))
    configs = state_dir / "synthetic_configs"
    configs.mkdir(parents=True, exist_ok=True)
    for run in protocol["runs"]:
        document = load_json(resolve(run["profile"]))
        document["profile_id"] += "-synthetic"
        document["execution"].update({"episodes": episodes, "checkpoint_every": every, "evaluation_frequency": every,
                                      "execution_authorized": True})
        path = configs / Path(run["profile"]).name
        path.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        run.pop("definitive_source_profile", None)
        run.pop("definitive_source_sha256", None)
        run.update({"profile": str(path), "profile_sha256": sha256(path), "episodes": episodes})
    protocol.pop("definitive_protocol", None)
    protocol.update({"synthetic": True, "protocol_id": protocol["protocol_id"] + "-SYNTHETIC",
                     "checkpoint_every": every, "evaluation_every_episodes": every})
    protocol["budget"]["planned_training_episodes"] = episodes * len(protocol["runs"])
    s23.write_json(target, protocol)
    return target


def build_campaign(args: argparse.Namespace) -> Campaign:
    source = Path(args.protocol) if args.protocol else (PILOT_PROTOCOL if args.pilot else CAMPAIGN_PROTOCOL)
    state_dir = Path(args.state_dir) if args.state_dir else (PILOT_STATE if args.pilot else CAMPAIGN_STATE)
    if args.synthetic:
        if not args.state_dir:
            raise SystemExit("--synthetic exige --state-dir fora de logs/stage24c_*")
        source = synthetic_protocol(state_dir, source, args.synthetic_episodes, args.synthetic_every)
    return Campaign(source, state_dir, synthetic=args.synthetic)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("validate", "plan", "supervise", "status", "stop", "summary", "pack"))
    parser.add_argument("--pilot", action="store_true", help="piloto de validação (2 x 200 episódios)")
    parser.add_argument("--protocol")
    parser.add_argument("--state-dir")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--i-authorize-stage24c-ddpg", action="store_true")
    parser.add_argument("--skip-environment-check", action="store_true", help="somente testes sem FIRASim")
    parser.add_argument("--synthetic", action="store_true", help="teste da automação (nunca científico)")
    parser.add_argument("--synthetic-episodes", type=int, default=4)
    parser.add_argument("--synthetic-every", type=int, default=2)
    parser.add_argument("--with-checkpoints", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    campaign = build_campaign(args)
    if args.command == "validate":
        problems = verify_hashes(campaign.protocol) + validate_comparison(campaign.protocol,
                                                                          require_full_budget=not campaign.synthetic)
        blocked = [] if campaign.synthetic else authorization_problems(campaign.protocol)
        print(json.dumps({"ok": not problems, "problems": problems, "authorized_to_run": not blocked,
                          "authorization_blockers": blocked, "protocol_id": campaign.protocol["protocol_id"],
                          "kind": campaign.protocol.get("kind"), "runs": len(campaign.runs),
                          "planned_training_episodes": sum(r["episodes"] for r in campaign.runs)},
                         indent=2, ensure_ascii=False))
        return 0 if not problems else 1
    if args.command == "plan":
        rows = [{"order": r["order"], "run_key": r["run_key"], "action": decide(campaign, r)[0]} for r in campaign.runs]
        print(json.dumps({"hash_problems": verify_hashes(campaign.protocol), "runs": rows}, indent=2, ensure_ascii=False))
        return 0
    if args.command == "supervise":
        if not args.i_authorize_stage24c_ddpg:
            raise SystemExit("confirmação ausente: --i-authorize-stage24c-ddpg")
        return supervise(campaign, device=args.device, skip_environment_check=args.skip_environment_check)
    if args.command == "status":
        if args.json:
            print(json.dumps(campaign_status(campaign), indent=2, ensure_ascii=False, default=str))
            return 0
        return print_status(campaign)
    if args.command == "stop":
        return stop(campaign)
    from tools import stage24c_report

    if args.command == "summary":
        print(f"relatório: {stage24c_report.generate(campaign)}")
        return 0
    print(f"pacote: {stage24c_report.pack(campaign, with_checkpoints=args.with_checkpoints)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
