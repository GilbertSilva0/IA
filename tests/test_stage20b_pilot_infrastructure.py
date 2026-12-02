"""Etapa 20A.3/20B: infraestrutura do piloto (sem FIRASim, sem treino real)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from ddpg import train
from tools import stage20b_prepare_initialization as prepare
from tools.stage20b_analyze_pilot import select_checkpoint
from vsss_ai.ddpg.checkpoint import read_checkpoint
from vsss_ai.ddpg.critic_warmup import module_fingerprint
from vsss_ai.ddpg.initialization import GuardConfig, TrainingGuard, ddpg_config_signature
from vsss_ai.ddpg.training import EpisodeResult
from vsss_ai.experiment_config import load_experiment_profile
from vsss_ai.imitation.scenarios import assert_not_reserved

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = json.loads((ROOT / "configs" / "stage20b_pilot_protocol_v1.json").read_text(encoding="utf-8"))
ACTOR = ROOT / PROTOCOL["actor"]["checkpoint"]
needs_actor = pytest.mark.skipif(not ACTOR.exists(), reason="checkpoint BC16 ausente nesta cópia")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_protocol_hashes_and_paired_profiles():
    for variant, info in PROTOCOL["variants"].items():
        assert _sha(ROOT / info["profile"]) == info["profile_sha256"]
        assert _sha(ROOT / info["guard"]) == info["guard_sha256"]
    assert _sha(ROOT / PROTOCOL["warmup_dataset"]["path"]) == PROTOCOL["warmup_dataset"]["sha256"]
    assert _sha(ROOT / PROTOCOL["evaluation"]["scenarios"]) == PROTOCOL["evaluation"]["scenarios_sha256"]
    base = load_experiment_profile(ROOT / PROTOCOL["variants"]["base"]["profile"])
    uvf = load_experiment_profile(ROOT / PROTOCOL["variants"]["uvf"]["profile"])
    assert base.environment_config().collision_model == uvf.environment_config().collision_model == "v2_physical_contact"
    assert not base.environment_config().use_uvf_reward and uvf.environment_config().use_uvf_reward
    assert ddpg_config_signature(base.ddpg) == ddpg_config_signature(uvf.ddpg)
    assert base.execution.seed == uvf.execution.seed == 2002
    frozen = load_experiment_profile(ROOT / "configs" / "stage19a_ddpg_base_v2env_template_v1.json").ddpg
    for name in ("actor_learning_rate", "critic_learning_rate", "gamma", "tau", "batch_size", "hidden_sizes",
                 "exploration_noise_start", "exploration_noise_end", "exploration_decay_steps", "replay_capacity"):
        assert getattr(base.ddpg, name) == getattr(frozen, name)
    document = json.loads((ROOT / PROTOCOL["evaluation"]["scenarios"]).read_text(encoding="utf-8"))
    assert_not_reserved(ROOT / PROTOCOL["evaluation"]["scenarios"], document)


@pytest.fixture(scope="module")
def initializations(tmp_path_factory):
    if not ACTOR.exists():
        pytest.skip("checkpoint BC16 ausente nesta cópia")
    root = tmp_path_factory.mktemp("init")
    outputs = {}
    for variant in ("base", "uvf"):
        out = root / variant
        sys_argv = sys.argv
        sys.argv = ["prepare", "--profile", str(ROOT / PROTOCOL["variants"][variant]["profile"]),
                    "--output-dir", str(out), "--updates", "30"]
        try:
            assert prepare.main() == 0
        finally:
            sys.argv = sys_argv
        outputs[variant] = out
    return outputs


@needs_actor
def test_critic_initialization_is_equivalent_between_variants(initializations):
    reports = {v: json.loads((p / "report.json").read_text(encoding="utf-8")) for v, p in initializations.items()}
    assert reports["base"]["seed"] == reports["uvf"]["seed"] and reports["base"]["updates"] == reports["uvf"]["updates"] == 30
    assert reports["base"]["actor_fingerprint"] == reports["uvf"]["actor_fingerprint"] == PROTOCOL["actor"]["weights_fingerprint"]
    with np.load(initializations["base"] / "replay_init.npz") as b, np.load(initializations["uvf"] / "replay_init.npz") as u:
        assert b["states"].shape[0] == u["states"].shape[0] == 2249
        for key in ("states", "actions", "next_states", "terminated", "truncated"):
            assert np.array_equal(b[key], u[key])
        assert not np.allclose(b["rewards"], u["rewards"])
        assert np.max(np.abs(b["rewards"] - u["rewards"])) < 0.02  # diferença = só o shaping


class FakeEnv:
    def __init__(self, *, config):
        self.config = config

    def close(self):
        pass


def _episode(mean_q):
    def fake(env, agent, replay, *, episode, training_seed, variant, **_):
        agent.record_environment_step()
        return EpisodeResult(episode=episode, scenario_id="s", reset_seed=0, total_reward=0.0, steps=1, success=True,
                             termination_reason="target_contact", collision=False, wall_collision=False,
                             mean_actor_loss=None, mean_critic_loss=None, mean_q=mean_q, mean_target_q=None,
                             noise_start=0.5, noise_end=0.5, total_environment_steps=agent.environment_steps,
                             total_update_steps=agent.update_steps, wall_time_s=0.0)
    return fake


def _evaluation(successes):
    calls = {"n": 0}

    def fake(env, agent, scenarios, *, max_steps, diagnostics=None):
        rate = successes[min(calls["n"], len(successes) - 1)]
        calls["n"] += 1
        episodes = [{"scenario_id": f"e{i}", "success": i < rate, "collision": False, "wall_collision": i >= rate,
                     "termination_reason": "target_contact" if i < rate else "wall_collision", "steps": 1}
                    for i in range(10)]
        return episodes, [{"step": 1}]
    return fake


def _run_pilot(tmp_path, monkeypatch, init, variant, *, mean_q, successes, episodes=6):
    document = json.loads((ROOT / PROTOCOL["variants"][variant]["profile"]).read_text(encoding="utf-8"))
    document["execution"].update({"episodes": episodes, "checkpoint_every": 2, "evaluation_frequency": 2})
    profile = tmp_path / f"profile_{variant}.json"
    profile.write_text(json.dumps(document), encoding="utf-8")
    monkeypatch.setattr(train, "VSSSNavigationEnv", FakeEnv)
    monkeypatch.setattr(train, "train_episode", _episode(mean_q))
    monkeypatch.setattr(train, "evaluate_scenarios", _evaluation(successes))
    run = tmp_path / f"run_{variant}"
    monkeypatch.setattr(sys, "argv", [
        "train.py", "--experiment-config", str(profile), "--run-id", f"t_{variant}", "--output-dir", str(run),
        "--init-actor", str(ACTOR), "--init-critic", str(init / "critic_init.pt"),
        "--init-replay", str(init / "replay_init.npz"),
        "--guard-config", str(ROOT / PROTOCOL["variants"][variant]["guard"]), "--evaluate-initial",
        "--evaluation-scenarios", str(ROOT / PROTOCOL["evaluation"]["scenarios"])])
    assert train.main() == 0
    return run


@needs_actor
def test_training_starts_from_bc16_warm_critic_and_prefilled_replay(tmp_path, monkeypatch, initializations):
    run = _run_pilot(tmp_path, monkeypatch, initializations["base"], "base", mean_q=3.0, successes=[9, 9, 9, 9])
    initial = read_checkpoint(run / "checkpoints" / "episode_0000.pt", require_integrity=True)
    state = initial["training_state"]
    assert state["initialization"]["actor"]["actor_fingerprint"] == PROTOCOL["actor"]["weights_fingerprint"]
    assert state["initialization"]["replay"]["transitions"] == 2249
    assert initial["replay"]["size"] == 2249
    critic_init = torch.load(initializations["base"] / "critic_init.pt", weights_only=False)
    for key, value in critic_init["critic_state_dict"].items():
        assert torch.equal(initial["agent"]["critic"][key], value)
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    assert summary["periodic_evaluations"][0]["after_episode"] == 0  # antes de atualizar o Actor
    assert summary["guard"]["baseline_contact_rate"] == pytest.approx(0.9)
    assert summary["status"] == "completed"


@needs_actor
def test_critic_from_other_variant_is_refused(tmp_path, monkeypatch, initializations):
    with pytest.raises(SystemExit, match="recompensa"):
        _run_pilot(tmp_path, monkeypatch, initializations["uvf"], "base", mean_q=3.0, successes=[9])


@needs_actor
def test_guard_stops_on_q_growth(tmp_path, monkeypatch, initializations):
    run = _run_pilot(tmp_path, monkeypatch, initializations["base"], "base", mean_q=1e3, successes=[9], episodes=10)
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "stopped_safely"
    assert summary["aggregate"]["episodes"] == 5
    assert "Q médio" in summary["guard"]["events"][0]["reason"]


@needs_actor
def test_guard_stops_on_policy_degradation_and_resume_restores_guard(tmp_path, monkeypatch, initializations):
    run = _run_pilot(tmp_path, monkeypatch, initializations["uvf"], "uvf", mean_q=3.0, successes=[9, 5, 4, 9], episodes=8)
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "stopped_safely" and summary["aggregate"]["episodes"] == 4
    assert "contato determinístico" in summary["guard"]["events"][0]["reason"]
    monkeypatch.setattr(train, "evaluate_scenarios", _evaluation([9]))
    monkeypatch.setattr(sys, "argv", ["train.py", "--recover", str(run), "--episodes", "8", "--variant", "uvf",
                                      "--seed", "2002", "--checkpoint-every", "2", "--evaluation-frequency", "2",
                                      "--evaluation-scenarios", str(ROOT / PROTOCOL["evaluation"]["scenarios"]),
                                      "--allow-long-training"])
    assert train.main() == 0
    resumed = read_checkpoint(run / "checkpoints" / "final.pt")["training_state"]
    assert resumed["guard"]["baseline_contact_rate"] == pytest.approx(0.9)
    assert resumed["initialization"]["critic"]["reward_identity"].startswith("base_plus_uvf_shaping")
    assert resumed["environment_identity"]["collision_model"] == "v2_physical_contact"


def test_guard_unit_logic():
    guard = TrainingGuard(GuardConfig(10.0, 2, 0.3, 2), baseline_contact_rate=0.8)
    assert guard.after_episode(0, 11.0) is None and guard.after_episode(1, 11.0) is not None
    guard = TrainingGuard(GuardConfig(10.0, 2, 0.3, 2), baseline_contact_rate=0.8)
    assert guard.after_evaluation(0, 0.4) is None and guard.after_evaluation(1, 0.85) is None
    assert guard.after_evaluation(2, 0.4) is None and guard.after_evaluation(3, 0.4) is not None


def test_checkpoint_selection_rule():
    evaluations = [{"after_episode": 0, "contact_rate": 0.8, "collision_rate": 0.2},
                   {"after_episode": 20, "contact_rate": 0.85, "collision_rate": 0.15},
                   {"after_episode": 40, "contact_rate": 0.85, "collision_rate": 0.10},
                   {"after_episode": 60, "contact_rate": 0.85, "collision_rate": 0.10}]
    assert select_checkpoint(evaluations)["after_episode"] == 40


def test_historical_training_path_unchanged_without_options(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "VSSSNavigationEnv", FakeEnv)
    monkeypatch.setattr(train, "train_episode", _episode(None))
    run = tmp_path / "hist"
    monkeypatch.setattr(sys, "argv", ["train.py", "--episodes", "2", "--variant", "base", "--seed", "0",
                                      "--run-id", "hist", "--output-dir", str(run), "--checkpoint-every", "1"])
    assert train.main() == 0
    state = read_checkpoint(run / "checkpoints" / "final.pt")["training_state"]
    assert "initialization" not in state and "guard" not in state
    assert state["environment_identity"]["collision_model"] == "v1_legacy"
