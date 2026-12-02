#!/usr/bin/env python3
"""Etapa 23: campanha TD3+BC online (base x uvf, seeds 0-2, 6 x 2.000 episódios).

Subcomandos:
  validate   integridade (SHA-256) + equivalência científica das 6 execuções
  plan       o que 'supervise' faria agora (nada é executado)
  supervise  executa/retoma a campanha inteira (exige --i-authorize-stage23-campaign);
             trava contra duplicação, recupera falhas operacionais, segue a política
             da guarda e gera relatório + ZIP ao terminar
  status     estado da campanha, detecção de queda operacional e tabela por execução
  stop       parada segura da execução ativa; nenhuma nova execução é iniciada
  summary    relatório consolidado (JSON, CSV, PNG, Markdown)
  pack       ZIP de resultados + SHA-256

Modo sintético (``--synthetic``): só para testes da automação. Usa
``tools/stage23_synthetic_trainer.py`` (o ddpg/train.py real com ambiente falso),
exige um diretório de estado fora de logs/stage23 e marca tudo como SINTÉTICO.
Resultados sintéticos nunca entram nos relatórios científicos reais.
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import os
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DEFAULT_PROTOCOL = ROOT / "configs" / "stage23_protocol_v1.json"
DEFAULT_STATE = ROOT / "logs" / "stage23"
SYNTHETIC_MARKER = "SYNTHETIC_CAMPAIGN"
STOP_MARKER = "STOP_CAMPAIGN"
STATE_FILE = "campaign_state.json"
LOCK_FILE = "campaign.lock"
GLOBAL_SIMULATOR_LOCK = ROOT / "logs" / ".stage23_simulator.lock"
VALIDATION_PROTOCOL = ROOT / "configs" / "stage23_validation400_protocol_v1.json"
VALIDATION_STATE = ROOT / "logs" / "stage23_validation_400"
REFERENCE_DEMO_SEED_BASE = 2310
REFERENCE_WARMUP_SEED_BASE = 2300


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        stream.write(json.dumps(document, indent=2, ensure_ascii=False, default=str) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def resolve(relative: str | Path) -> Path:
    path = Path(relative)
    return path if path.is_absolute() else ROOT / path


# ------------------------------------------------------------------ campanha
class Campaign:
    def __init__(self, protocol_path: Path, state_dir: Path, *, synthetic: bool = False) -> None:
        self.protocol_path = Path(protocol_path).resolve()
        self.protocol = load_json(self.protocol_path)
        self.state_dir = Path(state_dir).resolve()
        self.synthetic = synthetic or bool(self.protocol.get("synthetic"))
        for real_state in (DEFAULT_STATE.resolve(), VALIDATION_STATE.resolve()):
            if self.synthetic and (self.state_dir == real_state or real_state in self.state_dir.parents):
                raise SystemExit(f"modo sintético não pode usar {real_state.name} (resultados reais)")
        if not self.synthetic and (self.state_dir / SYNTHETIC_MARKER).exists():
            raise SystemExit(f"{self.state_dir} contém uma campanha SINTÉTICA; não é um diretório científico")
        self._state_lock = threading.Lock()  # heartbeat x thread principal (ler-modificar-gravar)

    @property
    def runs(self) -> list[dict[str, Any]]:
        return sorted(self.protocol["runs"], key=lambda r: r["order"])

    def run_dir(self, run: dict[str, Any]) -> Path:
        return self.state_dir / "runs" / run["run_key"]

    def init_dir(self, run: dict[str, Any]) -> Path:
        return self.state_dir / "init" / run["run_key"]

    def journal(self, event: dict[str, Any]) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        with (self.state_dir / "campaign_journal.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"utc": utc_now(), **event}, ensure_ascii=False, default=str) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def set_state(self, **fields: Any) -> dict[str, Any]:
        path = self.state_dir / STATE_FILE
        with self._state_lock:
            document = load_json(path) if path.exists() else {}
            document.update(fields)
            document.update({"protocol_id": self.protocol["protocol_id"], "synthetic": self.synthetic,
                             "updated_utc": utc_now()})
            write_json(path, document)
        return document

    def read_state(self) -> dict[str, Any]:
        path = self.state_dir / STATE_FILE
        return load_json(path) if path.exists() else {"state": "NOT_STARTED"}


# --------------------------------------------------------------- integridade
def hash_checks(protocol: dict[str, Any]) -> list[tuple[str, str]]:
    checks = [(protocol["preregistration"]["path"], protocol["preregistration"]["sha256"]),
              (protocol["actor"]["checkpoint"], protocol["actor"]["sha256"]),
              (protocol["warmup_dataset"]["path"], protocol["warmup_dataset"]["sha256"]),
              (protocol["evaluation"]["scenarios"], protocol["evaluation"]["scenarios_sha256"]),
              (protocol["reference_variant"]["profile"], protocol["reference_variant"]["profile_sha256"])]
    checks += list(zip(protocol["demonstrations"]["sources"], protocol["demonstrations"]["sha256"]))
    for run in protocol["runs"]:
        checks += [(run["profile"], run["profile_sha256"]), (run["guard"], run["guard_sha256"])]
        if "definitive_source_profile" in run:  # bateria de validação: perfis definitivos intactos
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
    """Equivalência pré-registrada (seção 5): base e uvf diferem só na recompensa."""

    from vsss_ai.ddpg.initialization import reward_identity
    from vsss_ai.experiment_config import load_experiment_profile
    from vsss_ai.imitation.scenarios import assert_not_reserved

    problems: list[str] = []
    reference = load_json(resolve(protocol["reference_variant"]["profile"]))
    documents = {r["run_key"]: load_json(resolve(r["profile"])) for r in protocol["runs"]}
    profiles = {r["run_key"]: load_experiment_profile(resolve(r["profile"])) for r in protocol["runs"]}
    seeds = sorted({r["seed"] for r in protocol["runs"]})
    if sorted((r["variant"], r["seed"]) for r in protocol["runs"]) != sorted((v, s) for v in ("base", "uvf") for s in seeds):
        problems.append("o protocolo deve ter exatamente base e uvf para cada seed")
    if require_full_budget:
        declared_seeds = sorted(protocol["seeds"]["training"])
        planned = protocol["budget"]["planned_training_episodes"]
        if seeds != declared_seeds or len(protocol["runs"]) != 2 * len(declared_seeds):
            problems.append(f"o protocolo declara seeds {declared_seeds}; execuções têm {seeds}")
        if sum(r["episodes"] for r in protocol["runs"]) != planned:
            problems.append(f"orçamento planejado deve ser {planned} episódios")
        episodes = {r["episodes"] for r in protocol["runs"]}
        if len(episodes) != 1:
            problems.append("todas as execuções devem ter o mesmo orçamento de episódios")
    for run in protocol["runs"]:
        doc, profile, key = documents[run["run_key"]], profiles[run["run_key"]], run["run_key"]
        env = profile.environment_config()
        if profile.execution.variant != run["variant"] or profile.execution.seed != run["seed"]:
            problems.append(f"{key}: variante/seed do perfil divergem do protocolo")
        if profile.execution.episodes != run["episodes"]:
            problems.append(f"{key}: episódios do perfil divergem do protocolo")
        if env.use_uvf_reward != (run["variant"] == "uvf"):
            problems.append(f"{key}: recompensa errada para a variante")
        expected_reward = "base_original" if run["variant"] == "base" else "base_plus_uvf_shaping:uvf_v2_beta_0_01:beta=0.01"
        if reward_identity(env) != expected_reward:
            problems.append(f"{key}: identidade de recompensa {reward_identity(env)!r}")
        if env.collision_model != "v2_physical_contact":
            problems.append(f"{key}: ambiente não é v2_physical_contact")
        if profile.algorithm is None or profile.algorithm.name != "td3_bc_online":
            problems.append(f"{key}: algoritmo deve ser td3_bc_online")
        elif profile.algorithm.demo_seed != REFERENCE_DEMO_SEED_BASE + run["seed"] or run["demo_seed"] != profile.algorithm.demo_seed:
            problems.append(f"{key}: demo_seed fora da regra 2310 + seed")
        if run["warmup_seed"] != REFERENCE_WARMUP_SEED_BASE + run["seed"]:
            problems.append(f"{key}: warmup_seed fora da regra 2300 + seed")
        for block in ("methodology_contract", "environment_contract", "environment", "reward", "ddpg"):
            if doc[block] != reference[block]:
                problems.append(f"{key}: bloco {block} difere da variante C da Etapa 22")
        algorithm = dict(doc["algorithm"]); expected_algorithm = dict(reference["algorithm"])
        algorithm.pop("demo_seed"); expected_algorithm.pop("demo_seed")
        if algorithm != expected_algorithm:
            problems.append(f"{key}: bloco algorithm difere da variante C (além de demo_seed)")
        execution = doc["execution"]
        if (execution["checkpoint_every"], execution["evaluation_frequency"]) != (protocol["checkpoint_every"],
                                                                                   protocol["evaluation"]["every_episodes"]):
            problems.append(f"{key}: frequências de checkpoint/avaliação divergem do protocolo")
        guard_name = Path(run["guard"]).name
        if guard_name != f"stage20b_guard_{run['variant']}_v1.json":
            problems.append(f"{key}: guarda {guard_name} não corresponde à variante")
    for seed in seeds:
        pair = {r["variant"]: r for r in protocol["runs"] if r["seed"] == seed}
        if len(pair) != 2:
            continue
        b, u = documents[pair["base"]["run_key"]], documents[pair["uvf"]["run_key"]]
        strip = lambda d: {k: v for k, v in d.items() if k not in ("profile_id", "description", "execution")}  # noqa: E731
        if strip(b) != strip(u):
            problems.append(f"seed {seed}: base e uvf diferem fora de execution/profile_id/description")
        eb, eu = dict(b["execution"]), dict(u["execution"])
        if {k: v for k, v in eb.items() if k != "variant"} != {k: v for k, v in eu.items() if k != "variant"}:
            problems.append(f"seed {seed}: blocos execution diferem além da variante")
        if pair["base"]["warmup_seed"] != pair["uvf"]["warmup_seed"] or pair["base"]["demo_seed"] != pair["uvf"]["demo_seed"]:
            problems.append(f"seed {seed}: seeds de aquecimento/demonstração não pareadas")
    if len({r["warmup_seed"] for r in protocol["runs"]}) != len(seeds):
        problems.append("seeds de aquecimento devem ser distintas entre seeds")
    scenarios_path = resolve(protocol["evaluation"]["scenarios"])
    try:
        assert_not_reserved(scenarios_path, load_json(scenarios_path))
    except Exception as error:  # noqa: BLE001
        problems.append(f"cenários de avaliação reservados/ inválidos: {error}")
    return problems


# ------------------------------------------------------------------ execuções
def checkpoint_progress(run_dir: Path) -> int:
    """Maior número de episódios num checkpoint de fronteira posterior ao episódio 0."""

    best = 0
    for path in (run_dir / "checkpoints").glob("*.pt") if (run_dir / "checkpoints").exists() else []:
        name = path.stem
        if name.startswith("interrupted_diagnostic"):
            continue
        digits = "".join(ch for ch in name.rsplit("_", 1)[-1] if ch.isdigit())
        if name == "final":
            best = max(best, 1)
        elif digits:
            best = max(best, int(digits))
    return best


def run_state(run_dir: Path, target: int) -> dict[str, Any]:
    summary_path = run_dir / "summary.json"
    if not summary_path.exists():
        has_checkpoint = (run_dir / "checkpoints").exists() and any((run_dir / "checkpoints").glob("*.pt"))
        return {"state": "early_abort" if has_checkpoint else "not_started", "episodes": 0, "guard_events": []}
    summary = load_json(summary_path)
    guard_events = (summary.get("guard") or {}).get("events") or []
    episodes = len(summary.get("episodes", []))
    status = summary.get("status")
    base = {"status": status, "episodes": episodes, "guard_events": guard_events,
            "recovery_events": summary.get("recovery_events", [])}
    if status == "completed" and episodes >= target:
        return {"state": "completed", **base}
    if guard_events:
        return {"state": "stopped_by_guard", **base}
    if checkpoint_progress(run_dir) == 0:
        # Sem checkpoint posterior à avaliação do episódio 0: retomar perderia a
        # referência BC16 da guarda. Pré-registro: preservar e recomeçar.
        return {"state": "early_abort", **base}
    if status == "stopped_safely":
        return {"state": "stopped_by_request", **base}
    if status == "failed":
        return {"state": "failed", **base}
    return {"state": "interrupted", **base}  # 'running' sem processo: energia, kill etc.


def decide(campaign: Campaign, run: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    state = run_state(campaign.run_dir(run), run["episodes"])
    init_ready = (campaign.init_dir(run) / "critic_init.pt").exists()
    if state["state"] == "completed":
        return "skip_completed", state
    if state["state"] == "stopped_by_guard":
        return "skip_stopped_by_guard", state
    if state["state"] == "not_started":
        return ("start" if init_ready else "prepare_then_start"), state
    if state["state"] == "early_abort":
        return ("restart_after_early_abort" if init_ready else "prepare_then_start"), state
    return "resume", state


def trainer(campaign: Campaign) -> list[str]:
    script = "stage23_synthetic_trainer.py" if campaign.synthetic else None
    if script:
        return [sys.executable, str(ROOT / "tools" / script)]
    return [sys.executable, str(ROOT / "ddpg" / "train.py")]


def commands(campaign: Campaign, run: dict[str, Any], device: str) -> dict[str, list[str]]:
    protocol, init_dir, run_dir = campaign.protocol, campaign.init_dir(run), campaign.run_dir(run)
    evaluation = str(resolve(protocol["evaluation"]["scenarios"]))
    every = str(protocol["evaluation"]["every_episodes"])
    prepare = [sys.executable, str(ROOT / "tools" / "stage22_prepare_initialization.py"),
               "--protocol", str(campaign.protocol_path), "--profile", str(resolve(run["profile"])),
               "--output-dir", str(init_dir), "--warmup-seed", str(run["warmup_seed"])]
    if campaign.synthetic:
        prepare += ["--updates", str(protocol.get("synthetic_warmup_updates", 20))]
    return {
        "prepare": prepare,
        "start": trainer(campaign) + [
            "--experiment-config", str(resolve(run["profile"])), "--run-id", run["run_id"], "--output-dir", str(run_dir),
            "--init-actor", str(resolve(protocol["actor"]["checkpoint"])),
            "--init-critic", str(init_dir / "critic_init.pt"), "--init-replay", str(init_dir / "replay_init.npz"),
            "--guard-config", str(resolve(run["guard"])), "--evaluate-initial", "--evaluation-scenarios", evaluation,
            "--allow-long-training", "--device", device, "--stage22-probe", str(campaign.protocol_path)],
        "resume": trainer(campaign) + [
            "--recover", str(run_dir), "--episodes", str(run["episodes"]), "--variant", run["variant"],
            "--seed", str(run["seed"]), "--checkpoint-every", str(protocol["checkpoint_every"]),
            "--evaluation-frequency", every, "--evaluation-scenarios", evaluation, "--allow-long-training",
            "--device", device],
    }


# ------------------------------------------------------------------ FIRASim
def firasim_running() -> bool:
    result = subprocess.run(["pgrep", "-x", "FIRASim"], capture_output=True, text=True)
    return result.returncode == 0 and bool(result.stdout.strip())


def ensure_firasim(campaign: Campaign) -> bool:
    if campaign.synthetic:
        return True
    result = subprocess.run(["bash", str(ROOT / "scripts" / "start_external_firasim_gui.sh")], cwd=ROOT,
                            capture_output=True, text=True)
    campaign.journal({"event": "ensure_firasim", "returncode": result.returncode,
                      "output_tail": (result.stdout + result.stderr)[-2000:]})
    return result.returncode == 0


# --------------------------------------------------------------- supervisão
class CampaignLock:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.stream = None

    def acquire(self) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("a+")
        try:
            fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.stream.close()
            self.stream = None
            return False
        self.stream.seek(0)
        self.stream.truncate()
        self.stream.write(json.dumps({"pid": os.getpid(), "host": socket.gethostname(), "since": utc_now()}) + "\n")
        self.stream.flush()
        return True

    def release(self) -> None:
        if self.stream is not None:
            fcntl.flock(self.stream.fileno(), fcntl.LOCK_UN)
            self.stream.close()
            self.stream = None


def lock_is_held(state_dir: Path) -> bool:
    path = state_dir / LOCK_FILE
    if not path.exists():
        return False
    with path.open("a+") as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
    return False


def _heartbeat(campaign: Campaign, stop_event: threading.Event, interval: float) -> None:
    while not stop_event.wait(interval):
        try:
            campaign.set_state(heartbeat_utc=utc_now(), supervisor_pid=os.getpid())
        except OSError:
            pass


def supervise(campaign: Campaign, *, device: str, skip_environment_check: bool = False) -> int:
    lock = CampaignLock(campaign.state_dir / LOCK_FILE)
    if not lock.acquire():
        print("BLOQUEADO: outra instância da campanha já está em execução neste diretório", flush=True)
        return 3
    # Uma única instância do FIRASim: campanha definitiva e bateria de validação nunca
    # rodam ao mesmo tempo (diretórios de estado diferentes, mesma trava global).
    simulator_lock = None
    if not campaign.synthetic:
        simulator_lock = CampaignLock(GLOBAL_SIMULATOR_LOCK)
        if not simulator_lock.acquire():
            lock.release()
            print("BLOQUEADO: outra campanha/bateria da Etapa 23 já está usando o FIRASim", flush=True)
            return 3
    stop_heartbeat = threading.Event()
    try:
        if campaign.synthetic:
            (campaign.state_dir / SYNTHETIC_MARKER).write_text("resultados sintéticos de teste; não científicos\n",
                                                              encoding="utf-8")
        (campaign.state_dir / STOP_MARKER).unlink(missing_ok=True)
        problems = verify_hashes(campaign.protocol) + validate_comparison(
            campaign.protocol, require_full_budget=not campaign.synthetic)
        if problems:
            campaign.set_state(state="BLOCKED", reason=f"integridade/equivalência reprovada: {problems}")
            print(f"BLOQUEADO: {problems}", flush=True)
            return 2
        campaign.set_state(state="RUNNING", supervisor_pid=os.getpid(), host=socket.gethostname(),
                           started_utc=utc_now(), heartbeat_utc=utc_now(), reason=None)
        threading.Thread(target=_heartbeat, args=(campaign, stop_heartbeat, 2.0 if campaign.synthetic else 30.0),
                         daemon=True).start()
        campaign.journal({"event": "supervisor_start", "pid": os.getpid(), "device": device})
        if not campaign.synthetic and not skip_environment_check:
            if not ensure_firasim(campaign):
                return _finish(campaign, "BLOCKED", "FIRASim não pôde ser iniciado/validado")
            check = subprocess.run([sys.executable, str(ROOT / "tools" / "remote_environment_check.py"),
                                    "--with-firasim", "--network-updates", "50",
                                    "--output", str(campaign.state_dir / "environment_check.json")], cwd=ROOT)
            if check.returncode != 0:
                return _finish(campaign, "BLOCKED", "verificação do ambiente/FIRASim reprovada (environment_check.json)")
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
                if action == "restart_after_early_abort" or (action == "prepare_then_start" and run_dir.exists()):
                    preserved = run_dir.with_name(f"{run_dir.name}_early_abort_{time.strftime('%Y%m%d_%H%M%S')}")
                    run_dir.rename(preserved)
                    campaign.journal({"event": "early_abort_preserved", "run": run["run_key"], "path": str(preserved)})
                    action = "start" if action == "restart_after_early_abort" else action
                if action == "prepare_then_start":
                    if subprocess.run(cmd["prepare"], cwd=ROOT).returncode != 0:
                        return _finish(campaign, "BLOCKED", f"aquecimento dos Critics falhou em {run['run_key']}")
                    action = "start"
                if not ensure_firasim(campaign):
                    returncode = 99
                else:
                    returncode = subprocess.run(cmd[action], cwd=ROOT).returncode
                after = run_state(run_dir, run["episodes"])
                campaign.journal({"event": "run_exit", "run": run["run_key"], "returncode": returncode, "after": after})
                if after["state"] in ("completed", "stopped_by_guard"):
                    if after["state"] == "stopped_by_guard":
                        print(f"GUARDA interrompeu {run['run_key']}: {after['guard_events']}; seguindo", flush=True)
                    break
                if after["state"] == "stopped_by_request":
                    return _finish(campaign, "STOPPED_BY_REQUEST", "parada solicitada; use resume")
                # Falha operacional: retomada do último checkpoint íntegro.
                if after.get("episodes", 0) > best_episodes:
                    attempts, best_episodes = 0, after["episodes"]
                attempts += 1
                campaign.journal({"event": "operational_failure", "run": run["run_key"], "returncode": returncode,
                                  "state": after["state"], "episodes": after.get("episodes"),
                                  "attempt_without_progress": attempts})
                print(f"FALHA OPERACIONAL em {run['run_key']} (código {returncode}, {after['state']}); "
                      f"tentativa {attempts}/{max_attempts}", flush=True)
                if attempts >= max_attempts:
                    return _finish(campaign, "BLOCKED",
                                   f"{run['run_key']}: {attempts} falhas operacionais seguidas sem progresso "
                                   f"(último estado {after['state']}); verifique o FIRASim e os logs e rode resume")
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
    print(f"CAMPANHA {state}: {reason}", flush=True)
    from tools import stage23_report

    try:
        report = stage23_report.generate(campaign)
        archive = stage23_report.pack(campaign)
        campaign.set_state(report=str(report), results_zip=str(archive))
        print(f"relatório: {report}\npacote: {archive}", flush=True)
    except Exception as error:  # noqa: BLE001 - o estado da campanha já foi registrado
        campaign.journal({"event": "report_failed", "error": f"{type(error).__name__}: {error}"})
        print(f"falha ao gerar relatório/pacote: {error}; rode 'summary' e 'pack'", flush=True)
    return {"COMPLETED": 0, "STOPPED_BY_REQUEST": 0, "BLOCKED": 2}.get(state, 1)


# ------------------------------------------------------------- status/stop
def campaign_status(campaign: Campaign) -> dict[str, Any]:
    state = campaign.read_state()
    held = lock_is_held(campaign.state_dir)
    effective = state.get("state", "NOT_STARTED")
    if effective == "RUNNING" and not held:
        effective = "OPERATIONAL_DROP"  # supervisor morreu sem registrar término
    rows = []
    planned = executed = 0
    for run in campaign.runs:
        info = run_state(campaign.run_dir(run), run["episodes"])
        runtime_path = campaign.run_dir(run) / "runtime.json"
        runtime = load_json(runtime_path) if runtime_path.exists() else {}
        planned += run["episodes"]
        executed += info.get("episodes", 0)
        rows.append({"order": run["order"], "run_key": run["run_key"], "state": info["state"],
                     "episodes": info.get("episodes", 0), "target": run["episodes"],
                     "runtime_status": runtime.get("status"), "guard_events": len(info.get("guard_events") or [])})
    return {"campaign_state": effective, "recorded_state": state, "lock_held": held, "planned_episodes": planned,
            "executed_episodes": executed, "runs": rows, "synthetic": campaign.synthetic}


def print_status(campaign: Campaign) -> int:
    status = campaign_status(campaign)
    recorded = status["recorded_state"]
    print(f"CAMPANHA: {status['campaign_state']}" + ("  [SINTÉTICA]" if status["synthetic"] else ""))
    if status["campaign_state"] == "OPERATIONAL_DROP":
        print("  >>> o supervisor não está ativo, mas a campanha não registrou término (queda de energia, "
              "kill, reinício). Rode: bash scripts/stage23_campaign.sh resume")
    if recorded.get("reason"):
        print(f"  motivo: {recorded['reason']}")
    if recorded.get("heartbeat_utc"):
        print(f"  último sinal do supervisor: {recorded['heartbeat_utc']}  (PID {recorded.get('supervisor_pid')})")
    print(f"  episódios de treino: {status['executed_episodes']} executados de {status['planned_episodes']} planejados")
    print(f"{'#':>2} {'execução':18s} {'estado':20s} {'episódios':>11s} {'guarda':>6s}")
    for row in status["runs"]:
        print(f"{row['order']:>2} {row['run_key']:18s} {row['state']:20s} {row['episodes']:>5d}/{row['target']:<5d} "
              f"{row['guard_events']:>6d}")
    return 0


def stop(campaign: Campaign) -> int:
    from vsss_ai.ddpg.run_control import request_safe_stop

    campaign.state_dir.mkdir(parents=True, exist_ok=True)
    (campaign.state_dir / STOP_MARKER).write_text(utc_now() + "\n", encoding="utf-8")
    active = []
    for run in campaign.runs:
        runtime = campaign.run_dir(run) / "runtime.json"
        if runtime.exists() and load_json(runtime).get("status") in ("running", "stopping_safely"):
            print(request_safe_stop(campaign.run_dir(run), requested_by="stage23 stop"))
            active.append(run["run_key"])
    campaign.journal({"event": "stop_requested", "active": active})
    print(f"parada segura solicitada; execução ativa: {active or 'nenhuma'}. O supervisor termina após o episódio atual.")
    return 0


# ------------------------------------------------------------------ sintético
def synthetic_protocol(state_dir: Path, episodes: int, every: int, runs: int = 6,
                       source: Path = DEFAULT_PROTOCOL) -> Path:
    """Cópia de um protocolo real com perfis reduzidos (só para testar a automação)."""

    target = state_dir / "synthetic_protocol.json"
    if target.exists():
        return target
    protocol = copy.deepcopy(load_json(source))
    if runs not in (2, 4, 6) or runs > len(protocol["runs"]):
        raise SystemExit("--synthetic-runs deve ser 2, 4 ou 6 (pares base/uvf) e caber no protocolo")
    protocol["runs"] = sorted(protocol["runs"], key=lambda r: r["order"])[:runs]
    protocol["seeds"]["training"] = sorted({r["seed"] for r in protocol["runs"]})
    configs = state_dir / "synthetic_configs"
    configs.mkdir(parents=True, exist_ok=True)
    for run in protocol["runs"]:
        document = load_json(resolve(run["profile"]))
        document["profile_id"] += "-synthetic"
        document["execution"].update({"episodes": episodes, "checkpoint_every": every, "evaluation_frequency": every})
        path = configs / Path(run["profile"]).name
        path.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        run.update({"profile": str(path), "profile_sha256": sha256(path), "episodes": episodes})
    protocol.update({"synthetic": True, "protocol_id": protocol["protocol_id"] + "-SYNTHETIC",
                     "checkpoint_every": every, "synthetic_warmup_updates": 20})
    protocol["evaluation"]["every_episodes"] = every
    protocol["budget"]["planned_training_episodes"] = episodes * len(protocol["runs"])
    state_dir.mkdir(parents=True, exist_ok=True)
    write_json(target, protocol)
    return target


def build_campaign(args: argparse.Namespace) -> Campaign:
    state_dir = Path(args.state_dir) if args.state_dir else DEFAULT_STATE
    protocol = Path(args.protocol) if args.protocol else DEFAULT_PROTOCOL
    if args.synthetic:
        if not args.state_dir:
            raise SystemExit("--synthetic exige --state-dir fora de logs/stage23")
        protocol = synthetic_protocol(Path(state_dir), args.synthetic_episodes, args.synthetic_every,
                                      args.synthetic_runs, source=Path(args.protocol) if args.protocol else DEFAULT_PROTOCOL)
    return Campaign(protocol, state_dir, synthetic=args.synthetic)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("validate", "plan", "supervise", "status", "stop", "summary", "pack"))
    parser.add_argument("--protocol")
    parser.add_argument("--state-dir")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--i-authorize-stage23-campaign", action="store_true")
    parser.add_argument("--skip-environment-check", action="store_true", help="somente testes sem FIRASim")
    parser.add_argument("--synthetic", action="store_true", help="teste da automação (nunca científico)")
    parser.add_argument("--synthetic-episodes", type=int, default=4)
    parser.add_argument("--synthetic-every", type=int, default=2)
    parser.add_argument("--synthetic-runs", type=int, default=6)
    parser.add_argument("--with-checkpoints", action="store_true", help="pack: inclui checkpoints selecionados")
    parser.add_argument("--json", action="store_true", help="status em JSON")
    args = parser.parse_args()
    campaign = build_campaign(args)
    if args.command == "validate":
        problems = verify_hashes(campaign.protocol) + validate_comparison(
            campaign.protocol, require_full_budget=not campaign.synthetic)
        print(json.dumps({"ok": not problems, "problems": problems, "protocol_id": campaign.protocol["protocol_id"],
                          "runs": len(campaign.runs),
                          "planned_training_episodes": sum(r["episodes"] for r in campaign.runs)},
                         indent=2, ensure_ascii=False))
        return 0 if not problems else 1
    if args.command == "plan":
        rows = [{"order": r["order"], "run_key": r["run_key"], "action": decide(campaign, r)[0],
                 "state": decide(campaign, r)[1]["state"]} for r in campaign.runs]
        print(json.dumps({"hash_problems": verify_hashes(campaign.protocol), "runs": rows}, indent=2, ensure_ascii=False))
        return 0
    if args.command == "supervise":
        if not args.i_authorize_stage23_campaign:
            raise SystemExit("confirmação ausente: --i-authorize-stage23-campaign")
        return supervise(campaign, device=args.device, skip_environment_check=args.skip_environment_check)
    if args.command == "status":
        if args.json:
            print(json.dumps(campaign_status(campaign), indent=2, ensure_ascii=False, default=str))
            return 0
        return print_status(campaign)
    if args.command == "stop":
        return stop(campaign)
    from tools import stage23_report

    if args.command == "summary":
        print(f"relatório: {stage23_report.generate(campaign)}")
        return 0
    print(f"pacote: {stage23_report.pack(campaign, with_checkpoints=args.with_checkpoints)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
