"""Etapa 23: protocolo congelado, equivalência base x uvf e automação integral (sintética).

Os testes de integração rodam o ddpg/train.py REAL com ambiente falso
(tools/stage23_synthetic_trainer.py) em diretórios temporários. Nenhum
resultado sintético toca logs/stage23.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tools import stage23_orchestrator as orch
from tools import stage23_report as report
from vsss_ai.ddpg.initialization import reward_identity
from vsss_ai.experiment_config import load_experiment_profile

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = json.loads((ROOT / "configs" / "stage23_protocol_v1.json").read_text(encoding="utf-8"))
ACTOR = ROOT / PROTOCOL["actor"]["checkpoint"]
ASSETS = ACTOR.exists() and all((ROOT / p).exists() for p in PROTOCOL["demonstrations"]["sources"])
needs_assets = pytest.mark.skipif(not ASSETS, reason="BC16/demonstrações ausentes")
PY = sys.executable


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sem_logs_locais(problemas: list[str]) -> list[str]:
    """Num clone do GitHub não há ``logs/`` (não versionado): a ausência dos insumos do
    BC16 não é divergência. Com ``logs/`` presente, qualquer problema continua contando."""
    if (ROOT / "logs").exists():
        return problemas
    return [p for p in problemas if not p.startswith("ausente: logs/")]


# ------------------------------------------------------------- protocolo/perfis
def test_protocol_frozen_and_complete():
    assert not _sem_logs_locais(orch.verify_hashes(PROTOCOL))
    assert _sha(ROOT / PROTOCOL["preregistration"]["path"]) == PROTOCOL["preregistration"]["sha256"]
    runs = sorted(PROTOCOL["runs"], key=lambda r: r["order"])
    assert [(r["variant"], r["seed"]) for r in runs] == [("base", 0), ("uvf", 0), ("base", 1), ("uvf", 1), ("base", 2), ("uvf", 2)]
    assert sum(r["episodes"] for r in runs) == 12000 == PROTOCOL["budget"]["planned_training_episodes"]
    assert PROTOCOL["checkpoint_every"] == PROTOCOL["evaluation"]["every_episodes"] == 100


def test_comparison_is_valid_and_differs_only_in_reward():
    assert orch.validate_comparison(PROTOCOL) == []
    for run in PROTOCOL["runs"]:
        profile = load_experiment_profile(ROOT / run["profile"])
        env = profile.environment_config()
        assert env.use_uvf_reward == (run["variant"] == "uvf")
        assert reward_identity(env) == ("base_original" if run["variant"] == "base"
                                        else "base_plus_uvf_shaping:uvf_v2_beta_0_01:beta=0.01")
        assert profile.algorithm.name == "td3_bc_online" and profile.algorithm.demo_seed == 2310 + run["seed"]
        assert run["warmup_seed"] == 2300 + run["seed"]
        assert Path(run["guard"]).name == f"stage20b_guard_{run['variant']}_v1.json"
        assert env.collision_model == "v2_physical_contact"
    reference = json.loads((ROOT / PROTOCOL["reference_variant"]["profile"]).read_text(encoding="utf-8"))
    document = json.loads((ROOT / PROTOCOL["runs"][0]["profile"]).read_text(encoding="utf-8"))
    for block in ("ddpg", "reward", "environment", "environment_contract", "methodology_contract"):
        assert document[block] == reference[block]


def _mutated_protocol(tmp_path: Path, run_index: int, mutate) -> dict:
    protocol = copy.deepcopy(PROTOCOL)
    run = protocol["runs"][run_index]
    document = json.loads((ROOT / run["profile"]).read_text(encoding="utf-8"))
    mutate(document)
    path = tmp_path / Path(run["profile"]).name
    path.write_text(json.dumps(document), encoding="utf-8")
    run.update({"profile": str(path), "profile_sha256": _sha(path)})
    return protocol


@pytest.mark.parametrize("mutation, expected", [
    (lambda d: d["ddpg"].__setitem__("critic_learning_rate", 1e-3), "bloco ddpg"),
    (lambda d: d["reward"].__setitem__("uvf_beta", 0.02), "bloco reward"),
    (lambda d: d["algorithm"].__setitem__("bc_alpha", 5.0), "bloco algorithm"),
    (lambda d: d["algorithm"].__setitem__("demo_seed", 9), "demo_seed"),
    (lambda d: d["execution"].__setitem__("variant", "uvf"), "variante/seed"),
])
def test_comparison_detects_divergence(tmp_path, mutation, expected):
    problems = orch.validate_comparison(_mutated_protocol(tmp_path, 0, mutation))
    assert any(expected in p for p in problems), problems


def test_hash_divergence_detected(tmp_path):
    protocol = copy.deepcopy(PROTOCOL)
    protocol["runs"][0]["profile_sha256"] = "0" * 64
    assert any("hash divergente" in p for p in orch.verify_hashes(protocol))


def test_historical_protocols_untouched():
    for name in ("stage20b_pilot_protocol_v1.json", "stage21_definitive_protocol_v1.json"):
        protocol = json.loads((ROOT / "configs" / name).read_text(encoding="utf-8"))
        entries = protocol["variants"].values() if "variants" in protocol else protocol["runs"]
        for entry in entries:
            assert _sha(ROOT / entry["profile"]) == entry["profile_sha256"]
    stage22 = json.loads((ROOT / "configs" / "stage22_protocol_v1.json").read_text(encoding="utf-8"))
    assert _sha(ROOT / stage22["preregistration"]["path"]) == stage22["preregistration"]["sha256"]
    for info in stage22["variants"].values():
        assert _sha(ROOT / info["profile"]) == info["profile_sha256"]


def test_package_excludes_final60():
    from scripts import build_stage23_package as builder

    assert "configs/independent_final_scenarios_v1.json" in builder.EXCLUDED
    for relative in builder.PAYLOAD:
        assert (ROOT / relative).exists() or not ASSETS


def test_preflight_tolerates_windows_codepage_output():
    from tools import stage23_preflight

    result = stage23_preflight.run(["printf", "\\207 \\x87 cp850"])   # bytes não UTF-8 (powercfg em pt-BR)
    assert result.returncode == 0 and "cp850" in result.stdout


def test_preflight_children_never_consume_callers_stdin():
    """powershell.exe via interop roubava o 'SIM' que o start lê depois do preflight."""

    from tools import stage23_preflight

    script = ("import subprocess,sys; sys.path.insert(0, %r); from tools import stage23_preflight as p; "
              "p.run(['cat']); print('restante=' + sys.stdin.read().strip())") % str(ROOT)
    result = subprocess.run([PY, "-c", script], input="SIM\n", capture_output=True, text=True, timeout=60)
    assert result.stdout.strip().endswith("restante=SIM"), result.stdout + result.stderr
    assert stage23_preflight.run(["cat"]).stdout == ""


# ------------------------------------------------------------- estado/decisão
def _write_run(run_dir: Path, *, episodes: int, status: str, guard: bool = False, checkpoints=("episode_0000.pt",)):
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    for name in checkpoints:
        (run_dir / "checkpoints" / name).write_bytes(b"x")
    summary = {"status": status, "episodes": [{}] * episodes,
               "guard": {"events": [{"episode": episodes, "reason": "Q médio"}] if guard else []}}
    (run_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")


def test_run_state_rules(tmp_path):
    assert orch.run_state(tmp_path / "missing", 10)["state"] == "not_started"
    run = tmp_path / "r"
    _write_run(run, episodes=0, status="failed")
    assert orch.run_state(run, 10)["state"] == "early_abort"           # perderia a referência BC16
    _write_run(run, episodes=7, status="running", checkpoints=("episode_0000.pt", "episode_0005.pt"))
    assert orch.run_state(run, 10)["state"] == "interrupted"           # queda de energia/kill
    _write_run(run, episodes=7, status="failed", checkpoints=("episode_0000.pt", "episode_0005.pt"))
    assert orch.run_state(run, 10)["state"] == "failed"
    _write_run(run, episodes=3, status="stopped_safely", guard=True)
    assert orch.run_state(run, 10)["state"] == "stopped_by_guard"      # nunca retomada
    _write_run(run, episodes=10, status="completed", checkpoints=("episode_0010.pt",))
    assert orch.run_state(run, 10)["state"] == "completed"
    fresh = tmp_path / "fresh"
    _write_run(fresh, episodes=4, status="running", checkpoints=("episode_0000.pt", "interrupted_diagnostic_x.pt"))
    assert orch.run_state(fresh, 10)["state"] == "early_abort"


def test_synthetic_mode_cannot_touch_real_results(tmp_path):
    with pytest.raises(SystemExit, match="sintético"):
        orch.Campaign(ROOT / "configs" / "stage23_protocol_v1.json", orch.DEFAULT_STATE / "x", synthetic=True)
    (tmp_path / orch.SYNTHETIC_MARKER).write_text("1", encoding="utf-8")
    with pytest.raises(SystemExit, match="SINTÉTICA"):
        orch.Campaign(ROOT / "configs" / "stage23_protocol_v1.json", tmp_path, synthetic=False)


# ------------------------------------------------------- automação integral
def _cli(state: Path, *extra: str, episodes: int = 6, every: int = 3, runs: int = 6) -> list[str]:
    return [PY, str(ROOT / "tools" / "stage23_orchestrator.py"), *extra, "--synthetic", "--state-dir", str(state),
            "--synthetic-episodes", str(episodes), "--synthetic-every", str(every), "--synthetic-runs", str(runs)]


def _env(state: Path, **values: str) -> dict[str, str]:
    env = dict(os.environ, STAGE23_SYNTH_MARKERS=str(state / "markers"), PYTHONPATH=str(ROOT / "src"))
    env.update(values)
    return env


def _wait(predicate, timeout: float, message: str) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return
        time.sleep(0.5)
    raise AssertionError(message)


def _episodes(state: Path, key: str) -> int:
    path = state / "runs" / key / "summary.json"
    return len(json.loads(path.read_text(encoding="utf-8"))["episodes"]) if path.exists() else 0


@needs_assets
def test_full_synthetic_campaign_cycle(tmp_path):
    """Seção 8, passos 1-14: falha operacional, morte abrupta, parada solicitada, queda do
    supervisor, trava contra duplicação, guarda, conclusão das 6 posições, relatório e ZIP."""

    state = tmp_path / "campaign"
    env = _env(state, STAGE23_SYNTH_UPDATES="1", STAGE23_SYNTH_SLEEP="0.4",
               STAGE23_SYNTH_CRASH="td3bc_base_seed0:5",      # falha de comunicação após checkpoint do ep. 3
               STAGE23_SYNTH_KILL="td3bc_base_seed1:5",       # SIGKILL com ep. 4 já registrado após o checkpoint 3
               STAGE23_SYNTH_GUARD="td3bc_uvf_seed1")         # parada científica
    supervise = _cli(state, "supervise", "--i-authorize-stage23-campaign")
    first = subprocess.Popen(supervise, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, start_new_session=True)
    try:
        _wait(lambda: orch.lock_is_held(state), 120, "supervisor não adquiriu a trava")
        duplicate = subprocess.run(supervise, cwd=ROOT, env=env, capture_output=True, text=True)
        assert duplicate.returncode == 3 and "já está em execução" in duplicate.stdout   # passo: duplicação bloqueada
        _wait(lambda: _episodes(state, "td3bc_uvf_seed0") >= 1, 900, "uvf_seed0 não começou")
        assert subprocess.run(_cli(state, "stop"), cwd=ROOT, env=env).returncode == 0     # parada segura
        output, _ = first.communicate(timeout=600)
        assert "STOPPED_BY_REQUEST" in output, output[-3000:]
    finally:
        if first.poll() is None:
            os.killpg(first.pid, signal.SIGKILL)
    assert "FALHA OPERACIONAL em td3bc_base_seed0" in output                              # recuperada
    assert json.loads((state / "campaign_state.json").read_text())["state"] == "STOPPED_BY_REQUEST"

    second = subprocess.Popen(supervise, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, start_new_session=True)
    _wait(lambda: _episodes(state, "td3bc_base_seed2") >= 1, 1500, "base_seed2 não começou")
    os.killpg(second.pid, signal.SIGKILL)                                                 # queda do supervisor
    second.wait(timeout=60)
    status = json.loads(subprocess.run(_cli(state, "status", "--json"), cwd=ROOT, env=env, capture_output=True,
                                       text=True).stdout)
    assert status["campaign_state"] == "OPERATIONAL_DROP" and not status["lock_held"]

    final = subprocess.run(supervise, cwd=ROOT, env=env, capture_output=True, text=True, timeout=1500)
    assert final.returncode == 0, final.stdout[-3000:]
    assert "CAMPANHA COMPLETED" in final.stdout
    states = {r["run_key"]: r for r in json.loads(subprocess.run(_cli(state, "status", "--json"), cwd=ROOT, env=env,
                                                                  capture_output=True, text=True).stdout)["runs"]}
    assert states["td3bc_uvf_seed1"]["state"] == "stopped_by_guard" and states["td3bc_uvf_seed1"]["episodes"] == 5
    for key, info in states.items():
        if key != "td3bc_uvf_seed1":
            assert info["state"] == "completed" and info["episodes"] == 6, (key, info)
            lines = (state / "runs" / key / "episodes.csv").read_text(encoding="utf-8").strip().splitlines()[1:]
            assert [int(line.split(",")[0]) for line in lines] == list(range(6)), key   # sem duplicação
    for key in ("td3bc_base_seed0", "td3bc_base_seed1"):                                 # episódios pós-checkpoint
        assert any((state / "runs" / key / "recovery_archive").glob("*")), key            # arquivados, não recontados
    journal = (state / "campaign_journal.jsonl").read_text(encoding="utf-8")
    assert journal.count('"operational_failure"') >= 2
    assert journal.count('"action": "resume"') >= 2
    assert "skip_stopped_by_guard" in journal                                             # guarda não retomada
    summary = json.loads((state / "results" / "summary.json").read_text(encoding="utf-8"))
    assert summary["SYNTHETIC"] is True
    assert summary["episodes"]["planned"] == 36 and summary["episodes"]["executed"] == 35
    assert summary["episodes"]["not_executed_by_guard"] == 1
    assert summary["runs"]["td3bc_uvf_seed1"]["label"] == "interrompida"
    assert "SINTÉTICO" in (state / "results" / "report.md").read_text(encoding="utf-8")
    for name in ("runs.csv", "evaluations.csv", "training_blocks.csv", "guard_events.csv", "paired_by_seed.csv",
                 "critic_probe_blocks.csv", "evaluation_contact.png", "q_per_episode.png"):
        assert (state / "results" / name).exists(), name
    archive = Path(json.loads((state / "campaign_state.json").read_text())["results_zip"])
    assert archive.name.startswith("results_stage23_SYNTHETIC_") and report.verify_pack(archive) == []
    assert not (orch.DEFAULT_STATE / "results" / "summary.json").exists() or \
        not json.loads((orch.DEFAULT_STATE / "results" / "summary.json").read_text()).get("SYNTHETIC")


@needs_assets
def test_persistent_failure_blocks_without_pretending(tmp_path):
    state = tmp_path / "blocked"
    env = _env(state, STAGE23_SYNTH_ALWAYS_CRASH="td3bc_base_seed0:3")
    result = subprocess.run(_cli(state, "supervise", "--i-authorize-stage23-campaign", episodes=4, every=1, runs=2),
                            cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
    assert result.returncode == 2, result.stdout[-2000:]
    recorded = json.loads((state / "campaign_state.json").read_text())
    assert recorded["state"] == "BLOCKED" and "sem progresso" in recorded["reason"]
    summary = json.loads((state / "results" / "summary.json").read_text())
    assert summary["runs"]["td3bc_base_seed0"]["label"] == "interrompida"
    assert summary["runs"]["td3bc_uvf_seed0"]["state"] == "not_started"
    assert summary["episodes"]["executed"] == 2


@needs_assets
def test_detached_start_survives_invoking_shell(tmp_path):
    """'start' devolve o terminal na hora; o supervisor (setsid) conclui sozinho."""

    state = tmp_path / "detached"
    started = time.time()
    launched = subprocess.run(["bash", str(ROOT / "scripts" / "stage23_campaign.sh"), "start", "--synthetic",
                               "--no-keepalive", "--state-dir", str(state), "--synthetic-episodes", "2",
                               "--synthetic-every", "1", "--synthetic-runs", "2"],
                              cwd=ROOT, env=_env(state), capture_output=True, text=True, timeout=180)
    assert launched.returncode == 0, launched.stdout + launched.stderr
    assert "segundo plano" in launched.stdout and time.time() - started < 120
    duplicate = subprocess.run(["bash", str(ROOT / "scripts" / "stage23_campaign.sh"), "start", "--synthetic",
                                "--no-keepalive", "--state-dir", str(state)], cwd=ROOT, env=_env(state),
                               capture_output=True, text=True, timeout=60)
    assert duplicate.returncode == 3
    _wait(lambda: (state / "campaign_state.json").exists()
          and json.loads((state / "campaign_state.json").read_text()).get("results_zip"), 900, "não concluiu")
    recorded = json.loads((state / "campaign_state.json").read_text())
    assert recorded["state"] == "COMPLETED" and recorded["supervisor_pid"] != os.getpid()
    assert report.verify_pack(Path(recorded["results_zip"])) == []
