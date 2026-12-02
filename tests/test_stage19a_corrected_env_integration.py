"""Etapa 19A: integração do ambiente v2_physical_contact ao pipeline DDPG.

Nenhum teste treina de verdade: ``train_episode`` e o ambiente FIRASim são
substituídos por dublês controlados.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from conftest import FakeClient, robot, world
from ddpg import evaluate, train
from vsss_ai.config import (
    COLLISION_MODEL_V1_LEGACY,
    COLLISION_MODEL_V2_PHYSICAL,
    EnvironmentConfig,
    RewardConfig,
)
from vsss_ai.ddpg.agent import DDPGAgent
from vsss_ai.ddpg.checkpoint import read_checkpoint, save_checkpoint
from vsss_ai.ddpg.config import DDPGConfig
from vsss_ai.ddpg.replay_buffer import ReplayBuffer
from vsss_ai.ddpg.training import EpisodeResult
from vsss_ai.diagnostics.collector import DiagnosticCollector, DiagnosticIdentity
from vsss_ai.diagnostics.config import DiagnosticsConfig
from vsss_ai.env import VSSSNavigationEnv
from vsss_ai.environment_identity import (
    ORIGIN_LEGACY_INFERRED,
    ORIGIN_RECORDED,
    VALIDATED_V2_TOLERANCE_M,
    EnvironmentCompatibilityError,
    check_evaluation_compatibility,
    checkpoint_environment_identity,
    environment_identity,
)
from vsss_ai.experiment_config import (
    ExperimentConfigError,
    load_environment_profile,
    load_experiment_profile,
)
from vsss_ai.firasim_client import BallState

ROOT = Path(__file__).resolve().parents[1]
BASE_V2 = ROOT / "configs" / "stage19a_ddpg_base_v2env_template_v1.json"
UVF_V2 = ROOT / "configs" / "stage19a_ddpg_uvf_v2env_template_v1.json"
ENV_19B = ROOT / "configs" / "stage19b_actor_pretraining_environment_v1.json"
STAGE17 = ROOT / "configs" / "stage17_control_v1.json"
HISTORICAL_PROFILES = [
    "configs/stage8a_experiment_template_v1.json",
    "configs/stage8b1/E00_control_256_seed101.json",
    "configs/stage8b1/E01_network_64_seed101.json",
    "configs/stage8b1/E03_critic_lr_3e4_seed101.json",
    "configs/stage16_experimental_navigation_v1.json",
    "configs/stage17_control_v1.json",
    "configs/stage17_experimental_v1.json",
]


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(tmp_path: Path, name: str, document: dict) -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


# ------------------------------------------------------------------ perfis

@pytest.mark.parametrize("relative", HISTORICAL_PROFILES)
def test_historical_profiles_still_load_as_v1_legacy(relative):
    profile = load_experiment_profile(ROOT / relative)
    assert profile.environment.collision_model == COLLISION_MODEL_V1_LEGACY
    assert profile.environment_config().collision_model == COLLISION_MODEL_V1_LEGACY


def test_default_environment_remains_historical():
    assert EnvironmentConfig().collision_model == COLLISION_MODEL_V1_LEGACY


@pytest.mark.parametrize("path", [BASE_V2, UVF_V2])
def test_stage19a_profiles_select_validated_v2_and_are_not_authorized(path):
    profile = load_experiment_profile(path)
    config = profile.environment_config()
    assert config.collision_model == COLLISION_MODEL_V2_PHYSICAL
    assert config.collision_contact_tolerance_m == VALIDATED_V2_TOLERANCE_M
    assert profile.environment_contract["collision_model"] == COLLISION_MODEL_V2_PHYSICAL
    assert not profile.execution.execution_authorized


def test_stage19a_profiles_are_paired_and_copy_frozen_blocks_verbatim():
    base, uvf, stage17 = _load_json(BASE_V2), _load_json(UVF_V2), _load_json(STAGE17)
    for key in ("ddpg", "reward", "methodology_contract"):
        assert base[key] == uvf[key] == stage17[key]
    assert base["environment"] == uvf["environment"]
    assert base["environment_contract"] == uvf["environment_contract"]
    assert {k: v for k, v in base["execution"].items() if k != "variant"} == {
        k: v for k, v in uvf["execution"].items() if k != "variant"
    }
    assert (base["execution"]["variant"], uvf["execution"]["variant"]) == ("base", "uvf")
    assert load_experiment_profile(UVF_V2).environment_config().use_uvf_reward
    assert not load_experiment_profile(BASE_V2).environment_config().use_uvf_reward


def test_stage19b_environment_profile_selects_v2():
    profile = load_environment_profile(ENV_19B)
    assert profile.environment_config().collision_model == COLLISION_MODEL_V2_PHYSICAL
    assert profile.document["execution_authorized"] is False


@pytest.mark.parametrize(
    "mutation,message",
    [
        (lambda d: d["environment"].__setitem__("collision_model", "v3"), "desconhecido"),
        (lambda d: d["environment"].__setitem__("collision_contact_tolerance_m", 0.001), "validado"),
        (lambda d: d["environment"].__setitem__("collision_model", "v1_legacy"), "só se aplica"),
        (lambda d: d["environment"].__setitem__("unknown_key", 1), "campos desconhecidos"),
        (lambda d: d["environment_contract"].__setitem__("collision_model", "v1_legacy"), "diverge"),
        (lambda d: d["environment_contract"].__setitem__("success_criterion", "near_5cm"), "diverge"),
        (lambda d: d["environment_contract"].__setitem__("collision_contact_tolerance_m", 0.0), "diverge"),
    ],
)
def test_profiles_reject_invalid_or_inconsistent_environment(tmp_path, mutation, message):
    document = _load_json(BASE_V2)
    mutation(document)
    with pytest.raises(ExperimentConfigError, match=message):
        load_experiment_profile(_write(tmp_path, "bad.json", document))


def test_environment_initializes_with_profile_collision_model():
    config = replace(load_experiment_profile(BASE_V2).environment_config(), max_steps=1)
    env = VSSSNavigationEnv(config=config, client=FakeClient())
    _, info = env.reset(seed=19)
    assert env.uses_physical_collision_model
    assert info["methodology"]["collision_model"] == COLLISION_MODEL_V2_PHYSICAL
    assert info["methodology"]["collision_contact_tolerance_m"] == VALIDATED_V2_TOLERANCE_M
    env.close()


# --------------------------------------------------------------- identidade

def test_identity_v1_and_v2_are_explicit():
    v1 = environment_identity(EnvironmentConfig())
    v2 = environment_identity(replace(EnvironmentConfig(), collision_model=COLLISION_MODEL_V2_PHYSICAL))
    assert v1["collision_model"] == COLLISION_MODEL_V1_LEGACY
    assert v1["collision_contact_tolerance_m"] == 0.0 and not v1["corner_faces_modeled"]
    assert v2["collision_contact_tolerance_m"] == VALIDATED_V2_TOLERANCE_M
    assert v2["corner_faces_modeled"]
    for key in ("success_criterion", "termination_priority", "timeout_semantics", "observation_dimension"):
        assert v1[key] == v2[key]
    assert v1["metadata_origin"] == v2["metadata_origin"] == ORIGIN_RECORDED


def test_checkpoint_without_metadata_is_explicit_legacy():
    identity = checkpoint_environment_identity({"run_id": "old", "seed": 0})
    assert identity["collision_model"] == COLLISION_MODEL_V1_LEGACY
    assert identity["metadata_origin"] == ORIGIN_LEGACY_INFERRED
    with pytest.raises(EnvironmentCompatibilityError):
        checkpoint_environment_identity({"environment_identity": {"collision_model": "v9"}})


def test_compatibility_accepts_match_and_rejects_silent_mismatch():
    v2_config = replace(EnvironmentConfig(), collision_model=COLLISION_MODEL_V2_PHYSICAL)
    v2_identity = environment_identity(v2_config)
    ok = check_evaluation_compatibility(v2_identity, v2_config, allow_cross_environment=False)
    assert ok["collision_rule_matches_training"] and not ok["cross_environment_evaluation"]
    with pytest.raises(EnvironmentCompatibilityError, match="diverge"):
        check_evaluation_compatibility(v2_identity, EnvironmentConfig(), allow_cross_environment=False)
    crossed = check_evaluation_compatibility(v2_identity, EnvironmentConfig(), allow_cross_environment=True)
    assert crossed["cross_environment_evaluation"]
    assert crossed["cross_environment_explicitly_authorized"]
    other_tolerance = replace(v2_config, collision_contact_tolerance_m=0.001)
    with pytest.raises(EnvironmentCompatibilityError):
        check_evaluation_compatibility(v2_identity, other_tolerance, allow_cross_environment=False)
    legacy = check_evaluation_compatibility(
        checkpoint_environment_identity({}), EnvironmentConfig(), allow_cross_environment=False
    )
    assert legacy["checkpoint_identity_inferred_from_legacy"]


# ---------------------------------------------------------- treino (dublês)

class CapturingEnvironment:
    created: list[EnvironmentConfig] = []

    def __init__(self, *, config):
        self.config = config
        CapturingEnvironment.created.append(config)

    def close(self):
        pass


def _fake_train_episode(env, agent, replay, *, episode, training_seed, variant, **_kwargs):
    agent.record_environment_step()
    return EpisodeResult(
        episode=episode, scenario_id="synthetic", reset_seed=10_000_000 + episode,
        total_reward=-0.01, steps=1, success=False, termination_reason="time_limit",
        collision=False, wall_collision=False, mean_actor_loss=None, mean_critic_loss=None,
        mean_q=None, mean_target_q=None, noise_start=0.5, noise_end=0.5,
        total_environment_steps=agent.environment_steps, total_update_steps=agent.update_steps,
        wall_time_s=0.0, base_reward_total=-0.01, uvf_reward_total=0.0,
    )


@pytest.fixture()
def v2_run(tmp_path, monkeypatch):
    CapturingEnvironment.created = []
    document = _load_json(BASE_V2)
    document["profile_id"] = "test-stage19a-v2-run"
    document["execution"].update({"episodes": 2, "checkpoint_every": 1, "execution_authorized": True})
    profile_path = _write(tmp_path, "profile.json", document)
    run = tmp_path / "run_v2"
    monkeypatch.setattr(train, "VSSSNavigationEnv", CapturingEnvironment)
    monkeypatch.setattr(train, "train_episode", _fake_train_episode)
    monkeypatch.setattr(sys, "argv", [
        "train.py", "--experiment-config", str(profile_path), "--run-id", "test_v2",
        "--output-dir", str(run),
    ])
    assert train.main() == 0
    return run, profile_path


def test_training_propagates_v2_from_profile_and_keeps_reward(v2_run):
    run, profile_path = v2_run
    config = CapturingEnvironment.created[-1]
    profile = load_experiment_profile(profile_path)
    assert config.collision_model == COLLISION_MODEL_V2_PHYSICAL
    assert config.collision_contact_tolerance_m == VALIDATED_V2_TOLERANCE_M
    assert config.reward == profile.reward == RewardConfig.from_mapping(_load_json(STAGE17)["reward"])
    assert config.controller == EnvironmentConfig().controller
    assert config.max_steps == 600 and config.use_uvf_reward is False


def test_new_checkpoints_and_summary_persist_scientific_metadata(v2_run):
    run, _ = v2_run
    payload = read_checkpoint(run / "checkpoints" / "final.pt", require_integrity=True)
    state = payload["training_state"]
    assert state["run_id"] == "test_v2" and state["seed"] == 0
    assert state["protocol_id"] == "test-stage19a-v2-run"
    assert state["variant"] == "ddpg_without_uvf_reward"
    assert state["completed_episodes"] == 2
    assert state["total_environment_steps"] == 2 and "total_update_steps" in state
    assert len(state["experiment_profile_sha256"]) == 64
    identity = state["environment_identity"]
    assert identity["collision_model"] == COLLISION_MODEL_V2_PHYSICAL
    assert identity["collision_contact_tolerance_m"] == VALIDATED_V2_TOLERANCE_M
    assert state["environment_runtime"]["collision_model"] == COLLISION_MODEL_V2_PHYSICAL
    assert set(state["code_version"]) == {"repository_commit", "repository_dirty", "scientific_source_sha256"}
    assert state["experiment_profile"]["environment"]["collision_model"] == COLLISION_MODEL_V2_PHYSICAL
    assert checkpoint_environment_identity(state)["metadata_origin"] == ORIGIN_RECORDED
    summary = _load_json(run / "summary.json")
    assert summary["environment_identity"]["collision_model"] == COLLISION_MODEL_V2_PHYSICAL
    assert summary["protocol_id"] == "test-stage19a-v2-run"


def test_resume_of_v2_checkpoint_keeps_v2(v2_run, monkeypatch):
    run, _ = v2_run
    CapturingEnvironment.created = []
    monkeypatch.setattr(sys, "argv", [
        "train.py", "--episodes", "3", "--variant", "base", "--seed", "0", "--recover", str(run),
        "--checkpoint-every", "1",
    ])
    assert train.main() == 0
    assert CapturingEnvironment.created[-1].collision_model == COLLISION_MODEL_V2_PHYSICAL
    state = read_checkpoint(run / "checkpoints" / "final.pt")["training_state"]
    assert state["completed_episodes"] == 3
    assert state["environment_identity"]["collision_model"] == COLLISION_MODEL_V2_PHYSICAL
    assert state["inherited_checkpoint_environment_identity"]["collision_model"] == COLLISION_MODEL_V2_PHYSICAL
    assert state["protocol_id"] == "test-stage19a-v2-run"


def _legacy_checkpoint(tmp_path: Path) -> Path:
    config = DDPGConfig()
    agent = DDPGAgent(config, seed=0)
    replay = ReplayBuffer(config.state_dim, config.action_dim, config.replay_capacity, seed=1)
    state = {
        "run_id": "legacy_run", "seed": 0, "completed_episodes": 0, "next_episode": 0,
        "variant": "ddpg_without_uvf_reward", "use_uvf_reward": False,
        "reward_config": {}, "environment_runtime": {"max_steps": 600, "control_interval_s": 0.1},
        "episode_results": [], "periodic_evaluations": [], "started_utc": "2026-11-01T00:00:00+00:00",
    }
    state["reward_config"] = json.loads(json.dumps(RewardConfig().__dict__))
    path = tmp_path / "legacy_run" / "checkpoints" / "episode_0000.pt"
    path.parent.mkdir(parents=True)
    save_checkpoint(path, agent, replay, state, include_replay=True, episode_boundary=True)
    return path


def test_resume_of_legacy_checkpoint_stays_v1_and_is_labelled(tmp_path, monkeypatch):
    legacy = _legacy_checkpoint(tmp_path)
    CapturingEnvironment.created = []
    monkeypatch.setattr(train, "VSSSNavigationEnv", CapturingEnvironment)
    monkeypatch.setattr(train, "train_episode", _fake_train_episode)
    monkeypatch.setattr(sys, "argv", [
        "train.py", "--episodes", "1", "--variant", "base", "--seed", "0", "--resume", str(legacy),
        "--checkpoint-every", "1",
    ])
    assert train.main() == 0
    assert CapturingEnvironment.created[-1].collision_model == COLLISION_MODEL_V1_LEGACY
    state = read_checkpoint(legacy.parent / "final.pt")["training_state"]
    assert state["environment_identity"]["collision_model"] == COLLISION_MODEL_V1_LEGACY
    assert state["inherited_checkpoint_environment_identity"]["metadata_origin"] == ORIGIN_LEGACY_INFERRED


@pytest.mark.parametrize(
    "relative",
    [
        "logs/stage17_navigation_reward_comparison_v1/control_training/checkpoints/final.pt",
        "logs/ddpg_base/stage7_base_seed0/checkpoints/final.pt",
    ],
)
def test_real_historical_checkpoints_are_intact_and_recognized_as_legacy(relative):
    path = ROOT / relative
    if not path.exists():
        pytest.skip("checkpoint histórico ausente nesta cópia")
    payload = read_checkpoint(path, require_integrity=True)
    identity = checkpoint_environment_identity(payload["training_state"])
    assert identity["collision_model"] == COLLISION_MODEL_V1_LEGACY
    assert identity["metadata_origin"] == ORIGIN_LEGACY_INFERRED


# ----------------------------------------------------------- avaliação (dublês)

class FakeEvaluationEnvironment:
    created: list[EnvironmentConfig] = []

    def __init__(self, *, config):
        self.config = config
        self.client = type("C", (), {"stats": type("S", (), {
            "valid_frames": 0, "invalid_datagrams": 0, "stale_or_repeated_frames": 0})()})()
        FakeEvaluationEnvironment.created.append(config)

    def close(self):
        pass


def _run_evaluate(monkeypatch, tmp_path, checkpoint, *extra):
    FakeEvaluationEnvironment.created = []
    scenarios = _write(tmp_path, "scenarios.json", {"scenarios": []})
    monkeypatch.setattr(evaluate, "VSSSNavigationEnv", FakeEvaluationEnvironment)
    row = {"episode_index": 0, "step": 1}
    monkeypatch.setattr(evaluate, "evaluate_scenarios", lambda *a, **k: ([], [row]))
    prefix = tmp_path / f"eval_{len(list(tmp_path.glob('eval_*')))}"
    monkeypatch.setattr(sys, "argv", [
        "evaluate.py", str(checkpoint), "--scenarios", str(scenarios), "--output-prefix", str(prefix), *extra,
    ])
    assert evaluate.main() == 0
    return _load_json(Path(f"{prefix}.json")), Path(f"{prefix}.csv").read_text(encoding="utf-8")


def test_evaluation_uses_checkpoint_model_and_records_it(v2_run, monkeypatch, tmp_path):
    run, _ = v2_run
    report, csv_text = _run_evaluate(monkeypatch, tmp_path, run / "checkpoints" / "final.pt")
    assert FakeEvaluationEnvironment.created[-1].collision_model == COLLISION_MODEL_V2_PHYSICAL
    assert report["collision_model"] == COLLISION_MODEL_V2_PHYSICAL
    assert report["cross_environment_evaluation"] is False
    assert report["environment_compatibility"]["collision_rule_matches_training"]
    assert "collision_model" in csv_text.splitlines()[0]


def test_evaluation_rejects_incompatible_model_without_authorization(v2_run, monkeypatch, tmp_path):
    run, _ = v2_run
    with pytest.raises(SystemExit, match="diverge"):
        _run_evaluate(monkeypatch, tmp_path, run / "checkpoints" / "final.pt",
                      "--collision-model", COLLISION_MODEL_V1_LEGACY)


def test_cross_environment_evaluation_requires_flag_and_is_marked(v2_run, monkeypatch, tmp_path):
    run, _ = v2_run
    report, csv_text = _run_evaluate(
        monkeypatch, tmp_path, run / "checkpoints" / "final.pt",
        "--collision-model", COLLISION_MODEL_V1_LEGACY, "--allow-cross-environment",
    )
    assert FakeEvaluationEnvironment.created[-1].collision_model == COLLISION_MODEL_V1_LEGACY
    assert report["cross_environment_evaluation"] is True
    assert report["environment_compatibility"]["cross_environment_explicitly_authorized"]
    assert ",True" in csv_text.splitlines()[1]


def test_legacy_checkpoint_evaluates_in_v1_and_rejects_silent_v2(tmp_path, monkeypatch):
    legacy = _legacy_checkpoint(tmp_path)
    report, _ = _run_evaluate(monkeypatch, tmp_path, legacy)
    assert FakeEvaluationEnvironment.created[-1].collision_model == COLLISION_MODEL_V1_LEGACY
    assert report["environment_compatibility"]["checkpoint_identity_inferred_from_legacy"]
    with pytest.raises(SystemExit, match="diverge"):
        _run_evaluate(monkeypatch, tmp_path, legacy, "--collision-model", COLLISION_MODEL_V2_PHYSICAL)


# ------------------------------------------------- equivalência v1 × v2 (sem contato)

class ScriptedClient(FakeClient):
    """Devolve uma sequência fixa de quadros, igual para v1 e v2."""

    def __init__(self, frames):
        super().__init__(frames[0])
        self.frames = list(frames[1:])
        self.commands = []

    def hold_wheels_until_frame(self, robot_id, left, right, **_kwargs):
        self.commands.append((robot_id, left, right))
        self.frame = self.frames.pop(0)
        return self.frame


def _frames(seed: int, count: int):
    rng = np.random.default_rng(seed)
    obstacles = (robot(0, True, -0.3, 0.35), robot(1, True, 0.2, -0.35), robot(2, True, 0.4, 0.3))
    x, y, theta = -0.4, 0.0, 0.0
    frames = []
    for step in range(count):
        frames.append(world(step=16 * (step + 1), agent=robot(0, False, x, y, theta, 0.1, 0.02),
                            ball=BallState(0.5, -0.1), obstacles=obstacles))
        x += rng.uniform(0.0, 0.02)
        y += rng.uniform(-0.01, 0.01)
        theta = math.atan2(math.sin(theta + rng.uniform(-0.2, 0.2)), math.cos(theta + rng.uniform(-0.2, 0.2)))
    return frames


@pytest.mark.parametrize("use_uvf_reward", [False, True])
def test_v1_and_v2_are_equivalent_without_contact(use_uvf_reward):
    frames = _frames(19, 12)
    rng = np.random.default_rng(7)
    actions = [np.array([rng.uniform(-math.pi, math.pi)], dtype=np.float32) for _ in range(10)]
    results = {}
    for model in (COLLISION_MODEL_V1_LEGACY, COLLISION_MODEL_V2_PHYSICAL):
        config = replace(EnvironmentConfig(), collision_model=model, use_uvf_reward=use_uvf_reward, max_steps=10)
        client = ScriptedClient(frames)
        env = VSSSNavigationEnv(config=config, client=client)
        env._frame = frames[0]
        trace = []
        for action in actions:
            observation, reward, terminated, truncated, info = env.step(action)
            filtered = {k: v for k, v in info.items() if k not in ("collision_model", "boundary_contact")}
            trace.append((observation.tolist(), reward, terminated, truncated, json.dumps(filtered, default=str)))
        results[model] = (trace, client.commands)
        env.close()
    v1, v2 = results[COLLISION_MODEL_V1_LEGACY], results[COLLISION_MODEL_V2_PHYSICAL]
    assert v1[1] == v2[1]  # comandos de roda enviados ao FIRASim
    assert v1[0] == v2[0]  # observação, recompensa, término, truncamento e info
    assert v1[0][-1][3] is True and v1[0][-1][2] is False  # timeout = truncamento


def test_termination_difference_is_intentional_and_localized():
    frame = world(agent=robot(0, False, 0.75 - 0.0375 - 0.00004, 0.38, 0.0), ball=BallState(-0.3, 0.0),
                  obstacles=(robot(0, True, -0.5, 0.45), robot(1, True, -0.5, -0.45), robot(2, True, 0.0, -0.45)))
    v1 = VSSSNavigationEnv(config=EnvironmentConfig(), client=FakeClient())
    v2 = VSSSNavigationEnv(
        config=replace(EnvironmentConfig(), collision_model=COLLISION_MODEL_V2_PHYSICAL), client=FakeClient()
    )
    assert np.array_equal(v1._observation(frame), v2._observation(frame))
    assert v1._target_contact(frame) == v2._target_contact(frame)
    assert v1._termination_reason(frame) is None
    assert v2._termination_reason(frame) == "wall_collision"
    v1.close()
    v2.close()


# ------------------------------------------------------- diagnóstico

def test_diagnostic_metadata_persists_environment_identity(tmp_path):
    config = DiagnosticsConfig(
        enabled=True, diagnostics_id="stage19a-test", output_dir=tmp_path / "diag",
        protocol_id="p", collection_policy="training_behavior_policy",
    )
    identity = DiagnosticIdentity(
        run_id="r", protocol_id="p", variant="v", training_seed=0,
        collection_policy="training_behavior_policy", checkpoint_id="live",
    )
    environment = environment_identity(replace(EnvironmentConfig(), collision_model=COLLISION_MODEL_V2_PHYSICAL))
    collector = DiagnosticCollector(config, identity, environment=environment)
    collector.close()
    metadata = _load_json(tmp_path / "diag" / "trajectory_metadata.json")
    assert metadata["environment"]["collision_model"] == COLLISION_MODEL_V2_PHYSICAL
