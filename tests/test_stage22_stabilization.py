"""Etapa 22: TD3, TD3 com regularização por demonstrações, sonda e perfis.

Sem FIRASim: os testes de ponta a ponta substituem o ambiente por um episódio
falso que adiciona transições e chama ``agent.update`` de verdade.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from ddpg import train
from tools import stage22_prepare_initialization as prepare
from vsss_ai.ddpg.agent import DDPGAgent
from vsss_ai.ddpg.checkpoint import build_from_checkpoint, read_checkpoint, save_checkpoint
from vsss_ai.ddpg.config import DDPGConfig
from vsss_ai.ddpg.critic_warmup import module_fingerprint
from vsss_ai.ddpg.initialization import ddpg_config_signature, reward_identity
from vsss_ai.ddpg.replay_buffer import ReplayBuffer
from vsss_ai.ddpg.seeding import seed_everything
from vsss_ai.ddpg.stage22_probe import PROBE_FIELDS, periodicity_gap, probe_agent
from vsss_ai.ddpg.td3 import (
    AlgorithmConfig,
    AlgorithmConfigError,
    Demonstrations,
    TD3Agent,
    apply_twin_critic_initialization,
    make_agent,
    periodic_action_loss,
)
from vsss_ai.ddpg.training import EpisodeResult
from vsss_ai.experiment_config import ExperimentConfigError, load_experiment_profile
from vsss_ai.imitation.scenarios import assert_not_reserved

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = ROOT / "configs" / "stage22_protocol_v1.json"
PROTOCOL = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
ACTOR = ROOT / PROTOCOL["actor"]["checkpoint"]
DEMOS_PRESENT = all((ROOT / p).exists() for p in PROTOCOL["demonstrations"]["sources"])
needs_assets = pytest.mark.skipif(not (ACTOR.exists() and DEMOS_PRESENT), reason="BC16/demonstrações ausentes")

TD3 = AlgorithmConfig(name="td3")
SMALL = DDPGConfig(batch_size=8, hidden_sizes=(16, 16), replay_capacity=64)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _replay(n: int = 32, seed: int = 0) -> ReplayBuffer:
    rng = np.random.default_rng(seed)
    replay = ReplayBuffer(16, 1, 64, seed=seed)
    for _ in range(n):
        replay.add(rng.normal(size=16), rng.uniform(-math.pi, math.pi, size=1), float(rng.normal()),
                   rng.normal(size=16), bool(rng.random() < 0.1), False)
    return replay


def _demos(n: int = 40, seed: int = 1) -> Demonstrations:
    rng = np.random.default_rng(seed)
    return Demonstrations(rng.normal(size=(n, 16)), rng.uniform(-math.pi, math.pi, size=n), ["fake"])


class ConstantCritic(nn.Module):
    def __init__(self, value: float) -> None:
        super().__init__()
        self.value = value
        self.anchor = nn.Parameter(torch.zeros(()))  # zero gradiente útil, mas existe

    def forward(self, state, action):
        return torch.full((state.shape[0], 1), self.value) + 0.0 * self.anchor + 0.0 * action


def _params(module: nn.Module) -> list[torch.Tensor]:
    return [p.detach().clone() for p in module.parameters()]


def _same(a: list[torch.Tensor], b: list[torch.Tensor]) -> bool:
    return all(torch.equal(x, y) for x, y in zip(a, b, strict=True))


# ---------------------------------------------------------------- protocolo
def test_preregistration_and_frozen_hashes():
    assert _sha(ROOT / PROTOCOL["preregistration"]["path"]) == PROTOCOL["preregistration"]["sha256"]
    for info in list(PROTOCOL["variants"].values()) + list(PROTOCOL["smoke"].values()):
        assert _sha(ROOT / info["profile"]) == info["profile_sha256"]
    assert _sha(ROOT / PROTOCOL["guard"]["path"]) == PROTOCOL["guard"]["sha256"]
    assert _sha(ROOT / PROTOCOL["warmup_dataset"]["path"]) == PROTOCOL["warmup_dataset"]["sha256"]
    scenarios = ROOT / PROTOCOL["evaluation"]["scenarios"]
    assert _sha(scenarios) == PROTOCOL["evaluation"]["scenarios_sha256"]
    assert_not_reserved(scenarios, json.loads(scenarios.read_text(encoding="utf-8")))  # nunca final60
    assert PROTOCOL["budget"]["max_training_episodes_total"] == 300


def test_historical_profiles_and_protocols_untouched():
    for name in ("stage20b_pilot_protocol_v1.json", "stage21_definitive_protocol_v1.json"):
        protocol = json.loads((ROOT / "configs" / name).read_text(encoding="utf-8"))
        entries = protocol.get("variants", {}).values() if "variants" in protocol else protocol["runs"]
        for entry in entries:
            assert _sha(ROOT / entry["profile"]) == entry["profile_sha256"]
            assert _sha(ROOT / entry["guard"]) == entry["guard_sha256"]
            profile = load_experiment_profile(ROOT / entry["profile"])
            assert profile.algorithm is None and "algorithm" not in profile.normalized()
            assert type(make_agent(profile.ddpg, profile.algorithm, seed=0)) is DDPGAgent


def test_variants_differ_only_in_preregistered_fields():
    reference = json.loads((ROOT / "configs" / "stage20b_pilot_base_v1.json").read_text(encoding="utf-8"))
    profiles = {k: load_experiment_profile(ROOT / v["profile"]) for k, v in PROTOCOL["variants"].items()}
    for letter, info in PROTOCOL["variants"].items():
        document = json.loads((ROOT / info["profile"]).read_text(encoding="utf-8"))
        for key in ("methodology_contract", "environment_contract", "environment", "reward"):
            assert document[key] == reference[key]
        changed = {k for k in reference["ddpg"] if reference["ddpg"][k] != document["ddpg"][k]}
        assert changed == {"exploration_noise_start", "critic_learning_rate"}
        assert document["ddpg"]["exploration_noise_start"] == 0.15
        assert document["ddpg"]["critic_learning_rate"] == 3e-4
        assert document["execution"] == {"variant": "base", "seed": 2202, "episodes": 100, "checkpoint_every": 20,
                                          "evaluation_frequency": 20, "execution_authorized": True}
        env = profiles[letter].environment_config()
        assert env.collision_model == "v2_physical_contact" and not env.use_uvf_reward
    assert profiles["A"].algorithm.name == "ddpg"
    assert profiles["B"].algorithm.name == "td3" and profiles["C"].algorithm.name == "td3_bc_online"
    b, c = profiles["B"].algorithm, profiles["C"].algorithm
    assert (b.policy_delay, b.target_policy_noise, b.target_noise_clip) == (c.policy_delay, c.target_policy_noise,
                                                                           c.target_noise_clip) == (2, 0.2, 0.5)
    assert c.bc_alpha == 2.5 and list(c.demonstration_sha256) == PROTOCOL["demonstrations"]["sha256"]


def test_algorithm_config_validation():
    with pytest.raises(AlgorithmConfigError):
        AlgorithmConfig(name="sac")
    with pytest.raises(AlgorithmConfigError):
        AlgorithmConfig(name="td3_bc_online")  # sem demonstrações
    with pytest.raises(AlgorithmConfigError):
        AlgorithmConfig.from_mapping({"name": "td3", "unknown": 1})


def test_profile_rejects_unknown_algorithm(tmp_path):
    document = json.loads((ROOT / PROTOCOL["variants"]["B"]["profile"]).read_text(encoding="utf-8"))
    document["algorithm"]["name"] = "ppo"
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ExperimentConfigError):
        load_experiment_profile(path)


# ---------------------------------------------------------------- mecânica TD3
def test_twin_critics_are_independent_and_both_update():
    torch.manual_seed(0)
    agent = TD3Agent(SMALL, TD3, seed=0)
    assert not _same(_params(agent.critic), _params(agent.critic_2))
    before_1, before_2 = _params(agent.critic), _params(agent.critic_2)
    agent.update(_replay())
    assert not _same(before_1, _params(agent.critic)) and not _same(before_2, _params(agent.critic_2))
    assert agent.critic_optimizer is not agent.critic_2_optimizer


def test_target_uses_minimum_of_two_critics():
    agent = TD3Agent(DDPGConfig(batch_size=4, gamma=0.9), AlgorithmConfig(name="td3", target_policy_noise=0.0), seed=0)
    agent.critic_target, agent.critic_2_target = ConstantCritic(5.0), ConstantCritic(3.0)
    replay = ReplayBuffer(16, 1, 10, seed=0)
    for reward, terminated in ((1.0, False), (10.0, True), (-1.0, False), (0.0, False)):
        replay.add(np.zeros(16), np.zeros(1), reward, np.zeros(16), terminated, False)
    batch = replay.sample(4)
    expected = batch.rewards[:, 0] + 0.9 * (1 - batch.terminated[:, 0]) * 3.0
    assert agent.bellman_target(batch).numpy()[:, 0] == pytest.approx(expected)


def test_delayed_policy_and_target_updates():
    torch.manual_seed(0)
    agent = TD3Agent(SMALL, AlgorithmConfig(name="td3", policy_delay=2), seed=0)
    replay = _replay()
    actor0, actor_t0, critic_t0 = _params(agent.actor), _params(agent.actor_target), _params(agent.critic_target)
    agent.update(replay)  # 1ª: só Critics
    assert _same(actor0, _params(agent.actor)) and _same(actor_t0, _params(agent.actor_target))
    assert _same(critic_t0, _params(agent.critic_target))
    agent.update(replay)  # 2ª: Actor + todas as redes-alvo
    assert not _same(actor0, _params(agent.actor)) and not _same(actor_t0, _params(agent.actor_target))
    assert not _same(critic_t0, _params(agent.critic_target)) and agent.actor_updates == 1


def test_target_policy_smoothing_is_clipped_and_bounded():
    agent = TD3Agent(SMALL, AlgorithmConfig(name="td3", target_policy_noise=10.0, target_noise_clip=0.5), seed=0)
    states = torch.zeros(2000, 16)
    base = agent.actor_target(states).detach()
    smoothed = agent.smoothed_target_actions(states).detach()
    assert (smoothed - base).abs().max() <= 0.5 + 1e-6
    assert (smoothed - base).abs().max() > 0.4  # o ruído existe e atinge o corte
    near_edge = TD3Agent(SMALL, AlgorithmConfig(name="td3", target_policy_noise=10.0, target_noise_clip=3.0), seed=0)
    assert near_edge.smoothed_target_actions(states).abs().max() <= math.pi + 1e-6


# ---------------------------------------------------------- regularização / ângulo
def test_periodic_action_loss_treats_plus_and_minus_pi_as_equal():
    assert float(periodic_action_loss(torch.tensor([math.pi]), torch.tensor([-math.pi]))) == pytest.approx(0.0, abs=1e-6)
    near = periodic_action_loss(torch.tensor([math.pi - 0.01]), torch.tensor([-math.pi + 0.01]))
    assert float(near) == pytest.approx(0.02 ** 2, rel=1e-3)  # ≈ Δ² (escala da MSE)
    assert float(periodic_action_loss(torch.tensor([0.0]), torch.tensor([math.pi]))) == pytest.approx(4.0)


def test_bc_regularization_pulls_actor_to_demonstrations():
    torch.manual_seed(0)
    algorithm = AlgorithmConfig(name="td3_bc_online", policy_delay=1, demo_batch_size=40,
                                demonstration_sources=("x",), demonstration_sha256=("y",))
    demos = _demos()
    agent = TD3Agent(SMALL, algorithm, seed=0, demonstrations=demos)
    agent.critic = ConstantCritic(4.0)  # termo de Q sem gradiente: só o BC move o Actor
    agent.critic_target = ConstantCritic(4.0)
    agent.critic_optimizer = torch.optim.Adam(agent.critic.parameters(), lr=1e-3)
    agent.actor_optimizer = torch.optim.Adam(agent.actor.parameters(), lr=1e-2)

    def bc_loss() -> float:
        with torch.no_grad():
            return float(periodic_action_loss(agent.actor(torch.as_tensor(demos.states)), torch.as_tensor(demos.actions)))

    start = bc_loss()
    replay = _replay()
    for _ in range(60):
        agent.update(replay)
    assert bc_loss() < 0.5 * start
    assert agent.last_bc_loss is not None and agent.last_q_scale == pytest.approx(4.0)


def test_td3_bc_requires_demonstrations():
    algorithm = AlgorithmConfig(name="td3_bc_online", policy_delay=1, demonstration_sources=("x",),
                                demonstration_sha256=("y",))
    agent = TD3Agent(SMALL, algorithm, seed=0)
    with pytest.raises(RuntimeError, match="demonstrações"):
        agent.update(_replay())


def test_critic_is_not_periodic_by_construction_and_gap_is_measured():
    torch.manual_seed(0)
    agent = DDPGAgent(SMALL, seed=0)
    gap, grad_plus, grad_minus = periodicity_gap(agent.critic, torch.randn(64, 16))
    assert gap.shape == (64,) and np.all(np.isfinite(gap)) and gap.max() > 0.0
    assert math.isfinite(grad_plus) and math.isfinite(grad_minus)


# -------------------------------------------------------------- checkpoints
def test_td3_bc_checkpoint_round_trip_and_resume_determinism(tmp_path):
    algorithm = AlgorithmConfig(name="td3_bc_online", demo_batch_size=8, demonstration_sources=("x",),
                                demonstration_sha256=("y",))

    def fresh():
        seed_everything(7)
        return TD3Agent(SMALL, algorithm, seed=7, demonstrations=_demos()), _replay(seed=3)

    reference, replay_ref = fresh()
    for _ in range(6):
        reference.update(replay_ref)

    agent, replay = fresh()
    for _ in range(3):
        agent.update(replay)
    state = {"seed": 7, "completed_episodes": 0, "next_episode": 0, "run_id": "t"}
    path = tmp_path / "ck.pt"
    save_checkpoint(path, agent, replay, state)
    payload = read_checkpoint(path, require_integrity=True)
    assert payload["algorithm_config"]["name"] == "td3_bc_online"
    resumed, resumed_replay, _, _ = build_from_checkpoint(path, require_integrity=True, require_episode_boundary=True)
    assert isinstance(resumed, TD3Agent) and resumed.demonstrations is not None
    for _ in range(3):
        resumed.update(resumed_replay)
    for module in ("actor", "critic", "critic_2", "actor_target", "critic_target", "critic_2_target"):
        assert _same(_params(getattr(reference, module)), _params(getattr(resumed, module))), module


def test_ddpg_checkpoint_payload_has_no_algorithm_key(tmp_path):
    agent = DDPGAgent(SMALL, seed=0)
    path = tmp_path / "ddpg.pt"
    save_checkpoint(path, agent, _replay(), {"seed": 0, "completed_episodes": 0, "next_episode": 0})
    payload = read_checkpoint(path)
    assert "algorithm_config" not in payload
    assert type(build_from_checkpoint(path)[0]) is DDPGAgent


# ------------------------------------------------------------------- sonda
def test_probe_is_read_only():
    torch.manual_seed(0)
    agent = TD3Agent(SMALL, TD3, seed=0)
    replay = _replay()
    reference = copy.deepcopy(agent.actor)
    networks = {n: _params(getattr(agent, n)) for n in ("actor", "critic", "critic_2", "critic_target")}
    replay_rng, noise_rng = copy.deepcopy(replay.rng.bit_generator.state), copy.deepcopy(agent.noise_rng.bit_generator.state)
    torch_rng = torch.random.get_rng_state()
    row = probe_agent(agent, replay, reference_actor=reference, demonstrations=_demos(), seed=2204, episode=3)
    assert set(row) == set(PROBE_FIELDS)
    assert row["deviation_from_bc16_mean_rad"] == pytest.approx(0.0, abs=1e-7)
    assert row["q2_mean"] is not None and row["critic_grad_norm"] > 0 and row["bc_loss_demonstrations"] > 0
    for name, before in networks.items():
        assert _same(before, _params(getattr(agent, name)))
    assert all(p.grad is None for p in agent.actor.parameters())
    assert replay.rng.bit_generator.state == replay_rng and agent.noise_rng.bit_generator.state == noise_rng
    assert torch.equal(torch_rng, torch.random.get_rng_state())
    again = probe_agent(agent, replay, reference_actor=reference, demonstrations=_demos(), seed=2204, episode=3)
    assert again == row


# --------------------------------------------- inicialização e ponta a ponta
@pytest.fixture(scope="module")
def initializations(tmp_path_factory):
    if not (ACTOR.exists() and DEMOS_PRESENT):
        pytest.skip("BC16/demonstrações ausentes")
    root = tmp_path_factory.mktemp("init22")
    outputs = {}
    for letter in ("A", "B", "C"):
        out = root / letter
        argv = sys.argv
        sys.argv = ["prepare", "--profile", str(ROOT / PROTOCOL["variants"][letter]["profile"]),
                    "--output-dir", str(out), "--updates", "20"]
        try:
            assert prepare.main() == 0
        finally:
            sys.argv = argv
        outputs[letter] = out
    return outputs


@needs_assets
def test_initializations_kinds_and_equivalence(initializations):
    reports = {k: json.loads((p / "report.json").read_text(encoding="utf-8")) for k, p in initializations.items()}
    assert {r["seed"] for r in reports.values()} == {2201}
    assert {r["actor_fingerprint"] for r in reports.values()} == {PROTOCOL["actor"]["weights_fingerprint"]}
    a = torch.load(initializations["A"] / "critic_init.pt", weights_only=False)
    b = torch.load(initializations["B"] / "critic_init.pt", weights_only=False)
    c = torch.load(initializations["C"] / "critic_init.pt", weights_only=False)
    assert a["kind"] == "stage20b_critic_initialization"
    assert b["kind"] == c["kind"] == "stage22_twin_critic_initialization"
    for key in ("critic_state_dict", "critic_2_state_dict"):  # B e C: aquecimento idêntico
        for name, value in b[key].items():
            assert torch.equal(value, c[key][name])


@needs_assets
def test_twin_initialization_rejects_wrong_reward(initializations):
    profile = load_experiment_profile(ROOT / PROTOCOL["variants"]["B"]["profile"])
    agent = TD3Agent(profile.ddpg, profile.algorithm, seed=0)
    with pytest.raises(AlgorithmConfigError, match="reward_identity"):
        apply_twin_critic_initialization(agent, initializations["B"] / "critic_init.pt",
                                         reward_identity_value="base_plus_uvf_shaping:x", actor_fingerprint=PROTOCOL["actor"]["weights_fingerprint"],
                                         ddpg_signature=ddpg_config_signature(agent.config))


class FakeEnv:
    def __init__(self, *, config):
        self.config = config

    def close(self):
        pass


def _real_update_episode(env, agent, replay, *, episode, training_seed, variant, **_):
    rng = np.random.default_rng(episode)
    metrics = []
    for _ in range(3):
        replay.add(rng.normal(size=16), agent.select_action(rng.normal(size=16).astype(np.float32), explore=True),
                   -0.01, rng.normal(size=16), False, False)
        agent.record_environment_step()
        metrics.append(agent.update(replay))
    return EpisodeResult(episode=episode, scenario_id="s", reset_seed=0, total_reward=0.0, steps=3, success=True,
                         termination_reason="target_contact", collision=False, wall_collision=False,
                         mean_actor_loss=float(np.mean([m.actor_loss for m in metrics])),
                         mean_critic_loss=float(np.mean([m.critic_loss for m in metrics])),
                         mean_q=float(np.mean([m.mean_q for m in metrics])), mean_target_q=0.0,
                         noise_start=0.15, noise_end=0.15, total_environment_steps=agent.environment_steps,
                         total_update_steps=agent.update_steps, wall_time_s=0.0)


def _evaluation(env, agent, scenarios, *, max_steps, diagnostics=None):
    episodes = [{"scenario_id": f"e{i}", "success": True, "collision": False, "wall_collision": False,
                 "termination_reason": "target_contact", "steps": 10} for i in range(4)]
    return episodes, [{"step": 1}]


def _run(tmp_path, monkeypatch, init, letter, episodes=4):
    document = json.loads((ROOT / PROTOCOL["variants"][letter]["profile"]).read_text(encoding="utf-8"))
    document["execution"].update({"episodes": episodes, "checkpoint_every": 2, "evaluation_frequency": 2})
    profile = tmp_path / f"profile_{letter}.json"
    profile.write_text(json.dumps(document), encoding="utf-8")
    monkeypatch.setattr(train, "VSSSNavigationEnv", FakeEnv)
    monkeypatch.setattr(train, "train_episode", _real_update_episode)
    monkeypatch.setattr(train, "evaluate_scenarios", _evaluation)
    run = tmp_path / f"run_{letter}"
    monkeypatch.setattr(sys, "argv", [
        "train.py", "--experiment-config", str(profile), "--run-id", f"t_{letter}", "--output-dir", str(run),
        "--init-actor", str(ACTOR), "--init-critic", str(init / "critic_init.pt"),
        "--init-replay", str(init / "replay_init.npz"), "--guard-config", str(ROOT / PROTOCOL["guard"]["path"]),
        "--evaluate-initial", "--evaluation-scenarios", str(ROOT / PROTOCOL["evaluation"]["scenarios"]),
        "--stage22-probe", str(PROTOCOL_PATH)])
    assert train.main() == 0
    return run


@needs_assets
@pytest.mark.parametrize("letter", ["A", "B", "C"])
def test_end_to_end_variant_runs_with_bc16_probe_and_guard(tmp_path, monkeypatch, initializations, letter):
    run = _run(tmp_path, monkeypatch, initializations[letter], letter)
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "completed" and summary["aggregate"]["episodes"] == 4
    assert summary["guard"]["config"]["max_episode_mean_q"] == pytest.approx(23.9699)
    initial = read_checkpoint(run / "checkpoints" / "episode_0000.pt", require_integrity=True)
    assert initial["training_state"]["initialization"]["actor"]["actor_fingerprint"] == PROTOCOL["actor"]["weights_fingerprint"]
    assert initial["replay"]["size"] == 2249
    final = read_checkpoint(run / "checkpoints" / "final.pt")
    assert ("algorithm_config" in final) == (letter != "A")
    assert final["training_state"]["environment_identity"]["collision_model"] == "v2_physical_contact"
    rows = (run / "stage22_probe.csv").read_text(encoding="utf-8").strip().splitlines()
    assert len(rows) == 1 + 4 and rows[0].split(",") == list(PROBE_FIELDS)


@needs_assets
def test_end_to_end_resume_keeps_probe_and_algorithm(tmp_path, monkeypatch, initializations):
    run = _run(tmp_path, monkeypatch, initializations["C"], "C", episodes=4)
    (run / "checkpoints" / "final.pt").unlink()
    (run / "checkpoints" / "final.pt.sha256.json").unlink()
    (run / "checkpoints" / "episode_0004.pt").unlink()
    (run / "checkpoints" / "episode_0004.pt.sha256.json").unlink()
    monkeypatch.setattr(sys, "argv", ["train.py", "--recover", str(run), "--episodes", "6", "--variant", "base",
                                      "--seed", "2202", "--checkpoint-every", "2", "--evaluation-frequency", "2",
                                      "--evaluation-scenarios", str(ROOT / PROTOCOL["evaluation"]["scenarios"]),
                                      "--allow-long-training"])
    assert train.main() == 0
    final = read_checkpoint(run / "checkpoints" / "final.pt")
    assert final["algorithm_config"]["name"] == "td3_bc_online"
    episodes = [int(line.split(",")[0]) for line in (run / "stage22_probe.csv").read_text().strip().splitlines()[1:]]
    assert episodes == list(range(6))  # episódios 2..3 refeitos não são contados duas vezes
    assert final["training_state"]["stage22_probe"]["protocol"] == str(PROTOCOL_PATH.resolve())


@needs_assets
def test_guard_stops_td3_on_q_growth(tmp_path, monkeypatch, initializations):
    def exploding(env, agent, replay, **kwargs):
        result = _real_update_episode(env, agent, replay, **kwargs)
        return EpisodeResult(**{**result.__dict__, "mean_q": 1e3})

    document = json.loads((ROOT / PROTOCOL["variants"]["B"]["profile"]).read_text(encoding="utf-8"))
    document["execution"].update({"episodes": 10, "checkpoint_every": 2, "evaluation_frequency": 0})
    profile = tmp_path / "b.json"
    profile.write_text(json.dumps(document), encoding="utf-8")
    monkeypatch.setattr(train, "VSSSNavigationEnv", FakeEnv)
    monkeypatch.setattr(train, "train_episode", exploding)
    run = tmp_path / "guard"
    monkeypatch.setattr(sys, "argv", [
        "train.py", "--experiment-config", str(profile), "--run-id", "g", "--output-dir", str(run),
        "--init-actor", str(ACTOR), "--init-critic", str(initializations["B"] / "critic_init.pt"),
        "--init-replay", str(initializations["B"] / "replay_init.npz"), "--guard-config", str(ROOT / PROTOCOL["guard"]["path"])])
    assert train.main() == 0
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "stopped_safely" and summary["aggregate"]["episodes"] == 5


@needs_assets
def test_bc16_loads_into_td3_agent_unchanged():
    from vsss_ai.ddpg.initialization import apply_actor_initialization

    profile = load_experiment_profile(ROOT / PROTOCOL["variants"]["C"]["profile"])
    agent = make_agent(profile.ddpg, profile.algorithm, seed=0, root=ROOT)
    info = apply_actor_initialization(agent, ACTOR)
    assert info["actor_fingerprint"] == PROTOCOL["actor"]["weights_fingerprint"]
    assert module_fingerprint(agent.actor_target) == PROTOCOL["actor"]["weights_fingerprint"]
    assert len(agent.demonstrations) == 4547
    assert reward_identity(profile.environment_config()) == "base_original"
