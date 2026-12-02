"""Etapa 24C: DDPG original (base x UVF Eq. 2), piloto e campanha — sem FIRASim."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import stage23_orchestrator as s23  # noqa: E402
from tools import stage24c_orchestrator as orch  # noqa: E402
from tools import stage24c_report as report  # noqa: E402
from vsss_ai.config import RewardConfig  # noqa: E402
from vsss_ai.ddpg.agent import DDPGAgent  # noqa: E402
from vsss_ai.ddpg.checkpoint import build_from_checkpoint, save_checkpoint  # noqa: E402
from vsss_ai.ddpg.replay_buffer import ReplayBuffer  # noqa: E402
from vsss_ai.ddpg.seeding import seed_everything  # noqa: E402
from vsss_ai.ddpg.td3 import make_agent  # noqa: E402
from vsss_ai.experiment_config import load_experiment_profile  # noqa: E402
from vsss_ai.rewards import base_reward, uvf_reward  # noqa: E402

PY = sys.executable
PILOT = orch.load_json(orch.PILOT_PROTOCOL)
CAMPAIGN = orch.load_json(orch.CAMPAIGN_PROTOCOL)


def _profile(variant: str, seed: int = 0, pilot: bool = False):
    protocol = PILOT if pilot else CAMPAIGN
    run = next(r for r in protocol["runs"] if (r["variant"], r["seed"]) == (variant, seed))
    return load_experiment_profile(orch.resolve(run["profile"]))


def _sem_logs_locais(problemas: list[str]) -> list[str]:
    """Num clone do GitHub não há ``logs/`` (não versionado): a ausência dos insumos do
    BC16 não é divergência. Com ``logs/`` presente, qualquer problema continua contando."""
    if (ROOT / "logs").exists():
        return problemas
    return [p for p in problemas if not p.startswith("ausente: logs/")]


def _agent(variant: str, seed: int = 0) -> DDPGAgent:
    profile = _profile(variant, seed)
    seed_everything(seed)
    return make_agent(profile.ddpg, profile.algorithm, seed=seed, root=ROOT)


# ----------------------------------------------------------------- integridade
def test_configs_are_exactly_the_generated_ones():
    result = subprocess.run([PY, str(ROOT / "tools" / "stage24c_make_configs.py"), "--check"],
                            capture_output=True, text=True, cwd=ROOT)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("protocol", [PILOT, CAMPAIGN], ids=["pilot", "campaign"])
def test_hashes_and_comparison_valid(protocol):
    assert orch.verify_hashes(protocol) == []
    assert orch.validate_comparison(protocol) == []


def test_budgets_and_authorization_gate():
    assert [(r["variant"], r["seed"], r["episodes"]) for r in PILOT["runs"]] == [("base", 0, 200), ("uvf", 0, 200)]
    assert sum(r["episodes"] for r in CAMPAIGN["runs"]) == 12000
    assert sorted((r["variant"], r["seed"]) for r in CAMPAIGN["runs"]) == sorted((v, s) for v in ("base", "uvf") for s in (0, 1, 2))
    assert orch.authorization_problems(PILOT) == []
    assert len(orch.authorization_problems(CAMPAIGN)) == 6  # campanha bloqueada até a revisão do piloto
    for run in PILOT["runs"]:  # piloto = perfil definitivo da seed 0 exceto o bloco execution
        pilot_doc, final_doc = orch.load_json(orch.resolve(run["profile"])), orch.load_json(orch.resolve(run["definitive_source_profile"]))
        strip = lambda d: {k: v for k, v in d.items() if k not in ("profile_id", "description", "execution")}  # noqa: E731
        assert strip(pilot_doc) == strip(final_doc)


@pytest.mark.parametrize("mutation, expected", [
    (lambda d: d["reward"].update(uvf_beta=0.01), "reward"),
    (lambda d: d["ddpg"].update(critic_learning_rate=3e-4), "ddpg"),
    (lambda d: d.update(algorithm={"name": "td3"}), "algorithm"),
    (lambda d: d["environment"].update(max_steps=300), "environment"),
])
def test_divergence_detected(tmp_path, mutation, expected):
    protocol = copy.deepcopy(PILOT)
    run = protocol["runs"][1]
    document = orch.load_json(orch.resolve(run["profile"]))
    mutation(document)
    path = tmp_path / "mutated.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    run["profile"] = str(path)
    problems = orch.validate_comparison(protocol)
    assert problems and any(expected in p or "inválido" in p for p in problems), problems


# ------------------------------------------------------------- algoritmo DDPG
def test_original_ddpg_without_td3_or_bc():
    for variant in ("base", "uvf"):
        profile = _profile(variant)
        assert profile.algorithm is None
        agent = _agent(variant)
        assert type(agent) is DDPGAgent and not hasattr(agent, "critic_2")
        linear = [m for m in agent.actor.modules() if isinstance(m, torch.nn.Linear)]
        assert [(m.in_features, m.out_features) for m in linear] == [(16, 256), (256, 256), (256, 1)]
        critic = [m for m in agent.critic.modules() if isinstance(m, torch.nn.Linear)]
        assert [(m.in_features, m.out_features) for m in critic] == [(17, 256), (256, 256), (256, 1)]
        assert sum(isinstance(m, torch.nn.ReLU) for m in agent.actor.modules()) == 2
        c = agent.config
        assert (c.actor_learning_rate, c.critic_learning_rate, c.gamma, c.replay_capacity, c.batch_size) == (1e-4, 1e-3, 0.99, 100_000, 128)
        assert (c.exploration_noise_start, c.exploration_noise_end, c.warmup_steps, c.update_after_steps) == (0.5, 0.05, 256, 256)
        assert profile.environment_config().max_steps == 600


def test_random_initialization_reproducible_and_paired():
    base0, uvf0, base1 = _agent("base", 0), _agent("uvf", 0), _agent("base", 1)
    for name in ("actor", "critic"):
        a, b, c = (getattr(x, name).state_dict() for x in (base0, uvf0, base1))
        assert all(torch.equal(a[k], b[k]) for k in a)          # mesma seed: mesma inicialização nas duas variantes
        assert not all(torch.equal(a[k], c[k]) for k in a)      # seeds diferentes: pesos diferentes
    for x in (base0, base1):  # redes-alvo começam como cópias
        assert all(torch.equal(x.actor.state_dict()[k], x.actor_target.state_dict()[k]) for k in x.actor.state_dict())


def test_commands_never_initialize_from_bc16_or_stage23(tmp_path):
    campaign = orch.Campaign(orch.PILOT_PROTOCOL, tmp_path / "state")
    for run in campaign.runs:
        for command in orch.commands(campaign, run, "cpu").values():
            joined = " ".join(command)
            assert "--init-" not in joined and "--stage22-probe" not in joined and "bc16" not in joined
            assert "stage23" not in joined.replace("stage23_synthetic_trainer", "")


# ----------------------------------------------------------------- recompensas
def test_rewards_match_preregistration():
    base_cfg = _profile("base").environment_config()
    uvf_cfg = _profile("uvf").environment_config()
    assert not base_cfg.use_uvf_reward and uvf_cfg.use_uvf_reward
    # base: progresso - 0,01 + terminal
    assert base_reward(0.50, 0.46, None, base_cfg.reward) == pytest.approx(0.04 - 0.01)
    assert base_reward(0.10, 0.06, "target_contact", base_cfg.reward) == pytest.approx(0.04 - 0.01 + 10)
    # uvf: componente base = só o terminal (progresso substituído)
    assert base_reward(0.50, 0.46, None, uvf_cfg.reward) == 0.0
    assert base_reward(0.50, 0.46, "collision", uvf_cfg.reward) == -10.0
    assert base_reward(0.50, 0.46, "wall_collision", uvf_cfg.reward) == -10.0
    assert base_reward(0.50, 0.46, "target_contact", uvf_cfg.reward) == 10.0
    # uvf: Eq. 2 literal (F̂·v)/vmax - c, beta 1, c 0,01, vmax 0,5
    assert uvf_reward((1.0, 0.0), (0.5, 0.0), uvf_cfg.reward) == pytest.approx(0.99)
    assert uvf_reward((0.0, 2.0), (0.5, 0.0), uvf_cfg.reward) == pytest.approx(-0.01)
    assert uvf_reward((1.0, 0.0), (-0.36, 0.0), uvf_cfg.reward) == pytest.approx(-0.72 - 0.01)
    # historical defaults untouched
    assert RewardConfig().uvf_beta == 0.01 and RewardConfig().progress_scale == 1.0


def test_q_bounds_and_guards():
    assert CAMPAIGN["q_theoretical_bound"] == {"base": pytest.approx(11.98494), "uvf": pytest.approx(109.0)}
    for run in CAMPAIGN["runs"]:
        guard = orch.load_json(orch.resolve(run["guard"]))
        assert guard["max_episode_mean_q"] == pytest.approx(2 * run["q_bound"], abs=1e-3)


# ------------------------------------------------- gradientes, ação, checkpoint
def _filled_replay(seed: int = 0) -> ReplayBuffer:
    rng = np.random.default_rng(seed)
    replay = ReplayBuffer(16, 1, 100_000, seed=seed + 1)  # capacidade do perfil (a restauração confere)
    for _ in range(300):
        replay.add(rng.normal(size=16), rng.uniform(-math.pi, math.pi, size=1), float(rng.normal()),
                   rng.normal(size=16), bool(rng.random() < 0.05), False)
    return replay


def test_finite_gradients_and_real_updates():
    agent, replay = _agent("uvf"), _filled_replay()
    before = {n: copy.deepcopy(getattr(agent, n).state_dict()) for n in ("actor", "critic", "actor_target", "critic_target")}
    for _ in range(5):
        metrics = agent.update(replay)
        assert all(math.isfinite(v) for v in metrics.__dict__.values())
        for p in list(agent.actor.parameters()) + list(agent.critic.parameters()):
            assert p.grad is None or torch.isfinite(p.grad).all()
    for name in before:
        after = getattr(agent, name).state_dict()
        assert any(not torch.equal(before[name][k], after[k]) for k in after), f"{name} não mudou"
    assert agent.update_steps == 5


def test_angular_action_bounds():
    agent = _agent("base")
    rng = np.random.default_rng(3)
    for _ in range(200):
        state = rng.normal(scale=5.0, size=16).astype(np.float32)
        for explore in (False, True):
            action = agent.select_action(state, explore=explore)
            assert action.shape == (1,) and -math.pi <= float(action[0]) <= math.pi
    random_actions = np.array([agent.random_action()[0] for _ in range(500)])
    assert random_actions.min() >= -math.pi and random_actions.max() <= math.pi and np.ptp(random_actions) > 5.0


def test_checkpoint_roundtrip(tmp_path):
    agent, replay = _agent("uvf"), _filled_replay()
    agent.update(replay)
    path = tmp_path / "episode_0001.pt"
    save_checkpoint(path, agent, replay, {"seed": 0, "completed_episodes": 1, "next_episode": 1, "run_id": "t",
                                          "variant": "ddpg_with_uvf_reward"}, include_replay=True, episode_boundary=True)
    restored, restored_replay, state, _ = build_from_checkpoint(path, restore_rng=True, require_integrity=True,
                                                               require_episode_boundary=True)
    for name in ("actor", "critic", "actor_target", "critic_target"):
        a, b = getattr(agent, name).state_dict(), getattr(restored, name).state_dict()
        assert all(torch.equal(a[k], b[k]) for k in a)
    assert len(restored_replay) == len(replay) and restored.update_steps == agent.update_steps
    assert type(restored) is DDPGAgent


# ------------------------------------------------------------------- relatório
def test_square_circle_gap_geometry():
    assert report.square_circle_gap(0, 0, 0.0, 0.059, 0.0) == pytest.approx(0.0, abs=1e-12)   # contato frontal
    assert report.square_circle_gap(0, 0, 0.0, 0.109, 0.0) == pytest.approx(0.05)
    assert report.square_circle_gap(0, 0, math.pi / 2, 0.0, 0.109) == pytest.approx(0.05)
    corner = 0.0375 * math.sqrt(2) + 0.0215
    assert report.square_circle_gap(0, 0, 0.0, corner / math.sqrt(2), corner / math.sqrt(2)) == pytest.approx(0.0, abs=1e-12)
    assert 0.05 < 0.059  # "centro a < 5 cm" é inatingível sem penetração


def _criteria(**overrides):
    values = {k: True for k in ("P1_completed", "P2_numeric", "P3_real_updates", "P4_reward", "P5_q_bound")}
    values.update({"P6_evolution": False})
    values.update(overrides)
    return {"criteria": values}


def test_pilot_verdict_rules():
    assert report.pilot_verdict({"b": _criteria(P6_evolution=True), "u": _criteria()})["verdict"] == "APTO_PARA_REVISAO_DA_CAMPANHA"
    assert report.pilot_verdict({"b": _criteria(), "u": _criteria()})["verdict"] == "FUNCIONAL_SEM_SINAL_DE_APRENDIZADO"
    assert report.pilot_verdict({"b": _criteria(P6_evolution=True), "u": _criteria(P5_q_bound=False)})["verdict"] == "NAO_APROVADO"


# ------------------------------------------------------- isolamento e preservação
def test_isolation_from_stage23_and_previous_stages():
    assert orch.PILOT_STATE != orch.CAMPAIGN_STATE and "stage24c" in orch.PILOT_STATE.name
    assert orch.GLOBAL_SIMULATOR_LOCK == s23.GLOBAL_SIMULATOR_LOCK      # nunca no mesmo FIRASim
    assert _sem_logs_locais(s23.verify_hashes(orch.load_json(s23.DEFAULT_PROTOCOL))) == []  # campanha TD3+BC intacta
    assert s23.validate_comparison(orch.load_json(s23.DEFAULT_PROTOCOL)) == []
    for protocol in (PILOT, CAMPAIGN):
        text = json.dumps(protocol)
        assert "stage19b_bc" not in text and "warmup_transitions" not in text and "independent_final" not in text
    with pytest.raises(SystemExit, match="sintético"):
        orch.Campaign(orch.PILOT_PROTOCOL, orch.PILOT_STATE / "x", synthetic=True)


def test_synthetic_pilot_cycle(tmp_path):
    """Supervisor real + ddpg/train.py real (ambiente falso): start, checkpoints, relatório, ZIP."""

    state = tmp_path / "pilot"
    # Sem atualizações no ambiente falso: sem replay pré-preenchido não há batch de 128
    # (as atualizações reais são testadas em test_finite_gradients_and_real_updates).
    env = dict(os.environ, STAGE23_SYNTH_MARKERS=str(state / "markers"), STAGE23_SYNTH_UPDATES="0",
               PYTHONPATH=str(ROOT / "src"))
    result = subprocess.run([PY, str(ROOT / "tools" / "stage24c_orchestrator.py"), "supervise", "--pilot", "--synthetic",
                             "--state-dir", str(state), "--synthetic-episodes", "4", "--synthetic-every", "2",
                             "--i-authorize-stage24c-ddpg"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    recorded = json.loads((state / "campaign_state.json").read_text(encoding="utf-8"))
    assert recorded["state"] == "COMPLETED" and recorded["synthetic"] is True
    summary = json.loads((state / "results" / "summary.json").read_text(encoding="utf-8"))
    assert summary["SYNTHETIC"] and summary["executed_training_episodes"] == 8
    assert summary["pilot_verdict"]["verdict"] in ("NAO_APROVADO", "FUNCIONAL_SEM_SINAL_DE_APRENDIZADO",
                                                   "APTO_PARA_REVISAO_DA_CAMPANHA")
    for key in ("pilot_ddpg_base_seed0", "pilot_ddpg_uvf_seed0"):
        run_dir = state / "runs" / key
        episodes = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))["episodes"]
        assert [e["episode"] for e in episodes] == [0, 1, 2, 3]
        assert (run_dir / "checkpoints" / "episode_0000.pt").exists() and (run_dir / "evaluations" / "episode_0000.json").exists()
        snapshot = json.loads((run_dir / "experiment_profile.snapshot.json").read_text(encoding="utf-8"))
        assert "algorithm" not in snapshot or snapshot.get("algorithm") is None
    assert report.verify_pack(Path(recorded["results_zip"])) == []
    second = subprocess.run([PY, str(ROOT / "tools" / "stage24c_orchestrator.py"), "plan", "--pilot", "--synthetic",
                             "--state-dir", str(state)], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert '"skip_completed"' in second.stdout


def test_campaign_supervisor_refuses_unauthorized_profiles(tmp_path):
    campaign = orch.Campaign(orch.CAMPAIGN_PROTOCOL, tmp_path / "campaign")
    lock_path = tmp_path / "simlock"
    original = orch.GLOBAL_SIMULATOR_LOCK
    orch.GLOBAL_SIMULATOR_LOCK = lock_path
    try:
        assert orch.supervise(campaign, device="cpu", skip_environment_check=True) == 2
    finally:
        orch.GLOBAL_SIMULATOR_LOCK = original
    assert "execution_authorized=false" in campaign.read_state()["reason"]
    assert not (tmp_path / "campaign" / "runs").exists()


def test_stage23_package_untouched():
    digest = hashlib.sha256((ROOT / "dist" / "academic_ai_stage23_training.zip").read_bytes()).hexdigest() \
        if (ROOT / "dist" / "academic_ai_stage23_training.zip").exists() else None
    if digest is None:
        pytest.skip("pacote da Etapa 23 ausente nesta cópia")
    assert digest == "0811d66cd67172cce31ce073bfad2a5fda5953c8c9dce347ededcfffd373a6d6"
