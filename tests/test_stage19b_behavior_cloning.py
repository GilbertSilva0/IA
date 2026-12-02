"""Etapa 19B: contratos de observação, Behavior Cloning e integridade."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from conftest import FakeClient, robot, world
from vsss_ai.config import COLLISION_MODEL_V2_PHYSICAL, EnvironmentConfig
from vsss_ai.ddpg.agent import DDPGAgent
from vsss_ai.ddpg.config import DDPGConfig
from vsss_ai.env import VSSSNavigationEnv
from vsss_ai.experiment_config import ExperimentConfigError, load_experiment_profile
from vsss_ai.firasim_client import BallState
from vsss_ai.imitation.behavior_cloning import (
    ActorPolicy,
    BCConfig,
    SupervisedCheckpointError,
    SupervisedDataset,
    actor_state_for_ddpg_initialization,
    build_actor,
    circular_error,
    circular_loss,
    load_demonstrations,
    load_supervised_actor,
    save_supervised_actor,
    train_behavior_cloning,
)
from vsss_ai.imitation.rollout import run_episode
from vsss_ai.imitation.scenarios import (
    CATEGORIES,
    ReservedScenarioError,
    assert_not_reserved,
    generate_set,
    stratified_split,
)
from vsss_ai.observation_contracts import (
    OBSERVATION_14_NO_UVF,
    OBSERVATION_16_UVF,
    ObservationContractWrapper,
    get_contract,
)
from vsss_ai.policy import UVFPolicy

ROOT = Path(__file__).resolve().parents[1]
C16 = get_contract(OBSERVATION_16_UVF)
C14 = get_contract(OBSERVATION_14_NO_UVF)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ------------------------------------------------------------- contratos

def test_contract_16_is_exact_historical_observation():
    frame = world(agent=robot(0, False, -0.4, -0.2, orientation=0.7, vx=0.1, vy=-0.2), ball=BallState(0.2, 0.3))
    env = VSSSNavigationEnv(client=FakeClient(frame))
    observation = env._observation(frame)
    assert np.array_equal(C16.project(observation), observation)
    assert C16.dimension == 16 and C16.includes_uvf_heading
    env.close()


def test_contract_14_removes_only_uvf_and_preserves_order():
    observation = np.arange(16, dtype=np.float32)
    projected = C14.project(observation)
    assert projected.tolist() == [0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15]
    assert C14.dimension == 14 and not C14.includes_uvf_heading
    names = [element["name"] for element in C14.definition()["elements"]]
    assert "uvf_x" not in names and "uvf_y" not in names
    assert names[7:9] == ["target_dy", "obstacle_0_dx"]


def test_contract_metadata_and_hashes():
    for contract in (C16, C14):
        meta = contract.metadata()
        assert meta["normalization"] == "none"
        assert len(meta["definition_sha256"]) == 64
        assert all({"name", "meaning", "unit"} <= set(e) for e in meta["elements"])
    assert C16.sha256 != C14.sha256
    assert C14.sha256 == get_contract(OBSERVATION_14_NO_UVF).sha256
    with pytest.raises(ValueError):
        get_contract("observation_15")
    with pytest.raises(ValueError):
        C14.project(np.zeros(14, dtype=np.float32))


def test_observation_wrapper_exposes_contract_dimension():
    config = replace(EnvironmentConfig(), max_steps=1)
    env = ObservationContractWrapper(VSSSNavigationEnv(config=config, client=FakeClient()), C14)
    observation, _ = env.reset(seed=3)
    assert observation.shape == (14,) and env.observation_space.shape == (14,)
    assert env.observation_space.contains(observation)
    env.close()


# --------------------------------------------------------- rede e perda

def test_actor_dimensions_follow_contract():
    config = BCConfig(max_epochs=1)
    for contract in (C16, C14):
        actor = build_actor(contract, config)
        assert actor.backbone[0].in_features == contract.dimension
        output = actor(torch.zeros(5, contract.dimension))
        assert output.shape == (5, 1) and torch.all(output.abs() < math.pi)


def test_circular_error_and_loss_handle_wraparound():
    assert circular_error(math.pi - 0.01, -math.pi + 0.01) == pytest.approx(0.02, abs=1e-9)
    assert circular_error(0.3, 0.3) == pytest.approx(0.0)
    target = torch.tensor([math.pi - 0.01, 0.0])
    assert float(circular_loss(target, target)) == pytest.approx(0.0, abs=1e-7)
    wrapped = torch.tensor([-math.pi + 0.01, 2 * math.pi])
    assert float(circular_loss(wrapped, target)) == pytest.approx(
        float(torch.mean(1 - torch.cos(torch.tensor([0.02, 0.0])))), abs=1e-6
    )
    assert float(circular_loss(torch.tensor([math.pi]), torch.tensor([0.0]))) == pytest.approx(2.0)


# --------------------------------------------------------------- dados

FIELDS = ["role", "split", "scenario_id", "category", "episode_outcome", "label_heading",
          *[f"obs16_{i}" for i in range(16)]]


def _write_demo(path: Path, rows: list[dict]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _synthetic_rows(rng, scenario, split, n, *, outcome="target_contact", role="expert"):
    rows = []
    for _ in range(n):
        obs = rng.normal(size=16).astype(np.float32)
        angle = rng.uniform(-math.pi, math.pi)
        obs[8], obs[9] = math.cos(angle), math.sin(angle)
        rows.append({"role": role, "split": split, "scenario_id": scenario, "category": "clear_line",
                     "episode_outcome": outcome, "label_heading": angle,
                     **{f"obs16_{i}": float(obs[i]) for i in range(16)}})
    return rows


def test_loader_filters_failed_expert_episodes_and_detects_leakage(tmp_path):
    rng = np.random.default_rng(0)
    rows = (_synthetic_rows(rng, "a", "train", 10) + _synthetic_rows(rng, "b", "validation", 5)
            + _synthetic_rows(rng, "c", "train", 7, outcome="wall_collision")
            + _synthetic_rows(rng, "d", "train", 4, outcome="time_limit", role="dagger"))
    dataset = load_demonstrations([_write_demo(tmp_path / "ok.csv", rows)])
    assert len(dataset.subset("train")) == 14 and len(dataset.subset("validation")) == 5
    leak = _synthetic_rows(rng, "a", "train", 3) + _synthetic_rows(rng, "a", "validation", 3)
    with pytest.raises(ValueError, match="vazamento"):
        load_demonstrations([_write_demo(tmp_path / "leak.csv", leak)])
    bad = _synthetic_rows(rng, "e", "train", 1)
    bad[0]["label_heading"] = 7.0
    with pytest.raises(ValueError, match="inválida"):
        load_demonstrations([_write_demo(tmp_path / "bad.csv", bad)])


def test_stratified_split_is_by_scenario_and_deterministic():
    scenarios = generate_set("t", 5_000_000, 6)
    first = stratified_split(scenarios, validation_per_category=2, seed=1)
    assert first == stratified_split(scenarios, validation_per_category=2, seed=1)
    for category in CATEGORIES:
        ids = [s["scenario_id"] for s in scenarios if s["category"] == category]
        assert sum(first[i] == "validation" for i in ids) == 2


def _dataset(seed=0, n_train=300, n_val=80, noisy_validation=False, distractor_scale=1.0):
    rng = np.random.default_rng(seed)
    obs = (distractor_scale * rng.normal(size=(n_train + n_val, 16))).astype(np.float32)
    angles = rng.uniform(-math.pi, math.pi, size=n_train + n_val)
    obs[:, 8], obs[:, 9] = np.cos(angles), np.sin(angles)
    labels = angles.astype(np.float32)
    if noisy_validation:
        labels[n_train:] = rng.uniform(-math.pi, math.pi, size=n_val)
    splits = np.array(["train"] * n_train + ["validation"] * n_val)
    ids = np.array([f"s{i // 20}" if i < n_train else f"v{i // 20}" for i in range(n_train + n_val)])
    return SupervisedDataset(obs, labels, ids, np.array(["clear_line"] * len(labels)), splits)


def test_training_is_deterministic_with_seed():
    config = BCConfig(max_epochs=5, early_stopping_patience=5, batch_size=64, seed=7)
    first = train_behavior_cloning(_dataset(), C16, config)
    second = train_behavior_cloning(_dataset(), C16, config)
    for key, value in first.actor.state_dict().items():
        assert torch.equal(value, second.actor.state_dict()[key])
    assert first.history == second.history


def test_sixteen_dimensional_sanity_task_is_learnable():
    config = BCConfig(max_epochs=60, early_stopping_patience=60, batch_size=64, seed=3)
    result = train_behavior_cloning(_dataset(n_train=600, distractor_scale=0.0), C16, config)
    assert result.validation_metrics["mean_error_rad"] < 0.35


def test_early_stopping_selects_best_validation_epoch():
    config = BCConfig(max_epochs=200, early_stopping_patience=4, batch_size=64, seed=5)
    result = train_behavior_cloning(_dataset(noisy_validation=True), C14, config)
    assert result.stopped_epoch < 200
    assert result.stopped_epoch - result.best_epoch == 4
    best = min(result.history, key=lambda h: (h["validation_loss"], h["epoch"]))
    assert best["epoch"] == result.best_epoch


# ----------------------------------------------------------- checkpoints

@pytest.fixture()
def trained_checkpoints(tmp_path):
    config = BCConfig(max_epochs=2, early_stopping_patience=2, batch_size=64, seed=11)
    paths = {}
    for contract in (C16, C14):
        result = train_behavior_cloning(_dataset(), contract, config)
        path = tmp_path / contract.name / "actor_best.pt"
        save_supervised_actor(path, result, contract=contract, config=config, metadata={"run_id": "t"})
        paths[contract.name] = path
    return paths


def test_supervised_checkpoint_roundtrip_and_contract_check(trained_checkpoints):
    path14 = trained_checkpoints[OBSERVATION_14_NO_UVF]
    actor, contract, payload = load_supervised_actor(path14, expected_contract=OBSERVATION_14_NO_UVF)
    assert contract is C14 and payload["architecture"]["state_dim"] == 14
    assert payload["is_reinforcement_learning"] is False and payload["critic_included"] is False
    with pytest.raises(SupervisedCheckpointError, match="incompatível"):
        load_supervised_actor(path14, expected_contract=OBSERVATION_16_UVF)
    with pytest.raises(FileExistsError):
        save_supervised_actor(path14, None, contract=C14, config=BCConfig(), metadata={})


def test_tampered_checkpoint_is_rejected(trained_checkpoints):
    path = trained_checkpoints[OBSERVATION_16_UVF]
    with path.open("ab") as stream:
        stream.write(b"x")
    with pytest.raises(SupervisedCheckpointError, match="SHA-256"):
        load_supervised_actor(path)


def test_ddpg_initialization_refuses_dimension_conversion(trained_checkpoints):
    with pytest.raises(SupervisedCheckpointError, match="state_dim=16"):
        actor_state_for_ddpg_initialization(
            trained_checkpoints[OBSERVATION_14_NO_UVF], state_dim=16, hidden_sizes=(256, 256)
        )
    with pytest.raises(SupervisedCheckpointError, match="hidden_sizes"):
        actor_state_for_ddpg_initialization(
            trained_checkpoints[OBSERVATION_16_UVF], state_dim=16, hidden_sizes=(64, 64)
        )
    state = actor_state_for_ddpg_initialization(
        trained_checkpoints[OBSERVATION_16_UVF], state_dim=16, hidden_sizes=(256, 256)
    )
    agent = DDPGAgent(DDPGConfig(), seed=0)
    agent.actor.load_state_dict(state)  # mesma classe/arquitetura do DDPG histórico


# ------------------------------------------------------ rollout sem fallback

SCENARIO = {
    "scenario_id": "unit-clear", "category": "clear_line", "seed": 1, "split": "evaluation",
    "agent": {"x": -0.4, "y": 0.0, "orientation_rad": 0.0}, "target": {"x": 0.4, "y": 0.1},
    "obstacles": [{"x": 0.0, "y": 0.45}, {"x": 0.0, "y": -0.45}, {"x": -0.5, "y": 0.4}],
}


def _v2_env(max_steps=3):
    config = replace(EnvironmentConfig(), collision_model=COLLISION_MODEL_V2_PHYSICAL, max_steps=max_steps,
                     use_uvf_reward=False)
    return VSSSNavigationEnv(config=config, client=FakeClient())


def test_evaluation_executes_only_the_actor_action(trained_checkpoints):
    actor, contract, _ = load_supervised_actor(trained_checkpoints[OBSERVATION_14_NO_UVF])
    policy = ActorPolicy(actor, contract, "bc14")
    env = _v2_env()
    rows, summary = run_episode(env, SCENARIO, policy.predict, mode="evaluate", max_steps=3, base_row={})
    assert summary["fallback_violations"] == 0
    for row in rows:
        observation = np.array([row[f"obs16_{i}"] for i in range(16)], dtype=np.float32)
        expected = float(policy.predict(observation)[0])
        assert row["executed_action"] == row["policy_output"] == pytest.approx(expected, abs=1e-6)
        assert row["label_heading"] == ""
        assert row["collision_model"] == COLLISION_MODEL_V2_PHYSICAL
    assert rows[-1]["truncated"] and rows[-1]["termination_reason"] == "time_limit"
    env.close()


def test_dagger_labels_with_uvf_but_learner_acts(trained_checkpoints):
    actor, contract, _ = load_supervised_actor(trained_checkpoints[OBSERVATION_14_NO_UVF])
    policy = ActorPolicy(actor, contract, "learner")
    env = _v2_env()
    rows, _ = run_episode(env, {**SCENARIO, "split": "train"}, policy.predict, mode="dagger", max_steps=3,
                          base_row={})
    uvf = UVFPolicy()
    for row in rows:
        observation = np.array([row[f"obs16_{i}"] for i in range(16)], dtype=np.float32)
        assert row["label_heading"] == pytest.approx(float(uvf.predict(observation)[0]))
        assert row["executed_action"] == pytest.approx(float(policy.predict(observation)[0]), abs=1e-6)
        assert [row[f"obs14_{i}"] for i in range(14)] == pytest.approx(C14.project(observation).tolist())
    env.close()


def test_expert_demonstration_label_equals_executed_action():
    env = _v2_env()
    rows, _ = run_episode(env, {**SCENARIO, "split": "train"}, UVFPolicy().predict, mode="expert",
                          max_steps=3, base_row={})
    assert all(row["label_heading"] == row["executed_action"] for row in rows)
    env.close()


# ------------------------------------------------------- final60 e arquivos

def test_reserved_final_scenarios_are_rejected():
    with pytest.raises(ReservedScenarioError):
        assert_not_reserved("configs/independent_final_scenarios_v1.json", {"reserved_final_scenarios_used": False})
    with pytest.raises(ReservedScenarioError):
        assert_not_reserved("x.json", {})
    with pytest.raises(ReservedScenarioError):
        assert_not_reserved("x.json", {"reserved_final_scenarios_used": False,
                                       "scenarios": [{"scenario_id": "independent-03"}]})


def test_stage19b_scenario_files_are_disjoint_and_match_protocol():
    protocol = json.loads((ROOT / "configs" / "stage19b_protocol_v1.json").read_text(encoding="utf-8"))
    ids, seeds = set(), set()
    for key, info in protocol["scenario_files"].items():
        if not isinstance(info, dict):
            continue
        path = ROOT / info["path"]
        assert _sha(path) == info["sha256"]
        document = json.loads(path.read_text(encoding="utf-8"))
        assert_not_reserved(path, document)
        for scenario in document["scenarios"]:
            assert scenario["scenario_id"] not in ids and scenario["seed"] not in seeds
            ids.add(scenario["scenario_id"])
            seeds.add(scenario["seed"])
            assert not 63_000 <= scenario["seed"] <= 63_059
    demo = json.loads((ROOT / "configs" / "stage19b_demonstration_scenarios_v1.json").read_text(encoding="utf-8"))
    assert sum(s["pilot"] for s in demo["scenarios"]) == 20
    assert {s["split"] for s in demo["scenarios"]} == {"train", "validation"}


# ------------------------------------------------------- preservação histórica

def test_historical_ddpg_contract_and_profiles_are_preserved():
    assert DDPGConfig().state_dim == 16
    assert _sha(ROOT / "configs" / "stage17_control_v1.json").startswith("b61f372c")
    assert _sha(ROOT / "configs" / "stage17_experimental_v1.json").startswith("438f4e4e")
    assert load_experiment_profile(ROOT / "configs" / "stage17_control_v1.json").ddpg.state_dim == 16
    document = json.loads((ROOT / "configs" / "stage19a_ddpg_base_v2env_template_v1.json").read_text(encoding="utf-8"))
    document["methodology_contract"]["observation_dimension"] = 14
    path = ROOT / "configs" / "stage19a_ddpg_base_v2env_template_v1.json"
    assert json.loads(path.read_text(encoding="utf-8"))["methodology_contract"]["observation_dimension"] == 16
