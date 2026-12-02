"""Etapa 21: protocolo definitivo, orquestração, retomada e proteções (dados sintéticos)."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from ddpg import train
from tools import stage20b_prepare_initialization as prepare
from tools import stage21_final_evaluation as final_eval
from tools import stage21_orchestrator as orch
from tools import stage21_pack_results as pack
from vsss_ai.ddpg.training import EpisodeResult
from vsss_ai.experiment_config import load_experiment_profile
from vsss_ai.imitation.scenarios import assert_not_reserved

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = json.loads((ROOT / "configs" / "stage21_definitive_protocol_v1.json").read_text(encoding="utf-8"))
ACTOR = ROOT / PROTOCOL["actor"]["checkpoint"]
needs_actor = pytest.mark.skipif(not ACTOR.exists(), reason="checkpoint BC16 ausente nesta cópia")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ----------------------------------------------------------- protocolo e perfis

def test_six_runs_twelve_thousand_episodes_and_hashes():
    runs = PROTOCOL["runs"]
    assert [(r["variant"], r["seed"]) for r in runs] == [
        ("base", 0), ("uvf", 0), ("base", 1), ("uvf", 1), ("base", 2), ("uvf", 2)]
    assert sum(r["episodes"] for r in runs) == 12000
    for run in runs:
        assert _sha(ROOT / run["profile"]) == run["profile_sha256"]
        assert _sha(ROOT / run["guard"]) == run["guard_sha256"]
        profile = load_experiment_profile(ROOT / run["profile"])
        config = profile.environment_config()
        assert config.collision_model == "v2_physical_contact"
        assert config.use_uvf_reward == (run["variant"] == "uvf")
        assert profile.execution.seed == run["seed"] and profile.execution.episodes == 2000
        assert profile.ddpg.state_dim == 16
    for key in ("run_dir", "init_dir", "run_id"):
        assert len({r[key] for r in runs}) == 6  # nada compartilhado entre execuções
    assert {r["warmup_seed"] for r in runs} == {2100, 2101, 2102}
    assert _sha(ROOT / PROTOCOL["evaluation"]["scenarios"]) == PROTOCOL["evaluation"]["scenarios_sha256"]
    document = json.loads((ROOT / PROTOCOL["evaluation"]["scenarios"]).read_text(encoding="utf-8"))
    assert_not_reserved(ROOT / PROTOCOL["evaluation"]["scenarios"], document)


def test_paired_profiles_differ_only_in_reward_variant():
    for seed in (0, 1, 2):
        base = json.loads((ROOT / f"configs/stage21_ddpg_base_seed{seed}_v1.json").read_text(encoding="utf-8"))
        uvf = json.loads((ROOT / f"configs/stage21_ddpg_uvf_seed{seed}_v1.json").read_text(encoding="utf-8"))
        for doc in (base, uvf):
            doc.pop("profile_id"), doc.pop("description"), doc["execution"].pop("variant")
        assert base == uvf
    pilot = json.loads((ROOT / "configs/stage20b_pilot_base_v1.json").read_text(encoding="utf-8"))
    definitive = json.loads((ROOT / "configs/stage21_ddpg_base_seed0_v1.json").read_text(encoding="utf-8"))
    assert pilot["ddpg"] == definitive["ddpg"] and pilot["reward"] == definitive["reward"]
    assert pilot["environment"] == definitive["environment"]


def test_pilot_protocol_is_preserved():
    pilot = json.loads((ROOT / "configs/stage20b_pilot_protocol_v1.json").read_text(encoding="utf-8"))
    assert _sha(ROOT / "configs/stage20b_pilot_protocol_v1.json") == \
        "be15099f07a60e1984d71b2dffe348eca4eb3c861e83e14c08b7fdf5f4841014"
    assert pilot["training"]["episodes_per_variant"] == 100
    assert PROTOCOL["pilot_gate"]["registered_before_pilot_results"] is True


# --------------------------------------------------------- aquecimento por seed

@pytest.fixture(scope="module")
def inits(tmp_path_factory):
    if not ACTOR.exists():
        pytest.skip("checkpoint BC16 ausente nesta cópia")
    root = tmp_path_factory.mktemp("s21init")
    out = {}
    for run in PROTOCOL["runs"][:3]:  # base s0, uvf s0, base s1
        target = root / run["run_id"]
        argv = sys.argv
        sys.argv = ["prepare", "--protocol", str(orch.PROTOCOL_PATH), "--profile", str(ROOT / run["profile"]),
                    "--output-dir", str(target), "--warmup-seed", str(run["warmup_seed"]), "--updates", "20"]
        try:
            assert prepare.main() == 0
        finally:
            sys.argv = argv
        out[run["run_id"]] = target
    return out


@needs_actor
def test_warmup_paired_within_seed_and_independent_across_seeds(inits):
    def critic(run_id):
        return torch.load(inits[run_id] / "critic_init.pt", weights_only=False)

    b0, u0, b1 = critic("stage21_base_seed0"), critic("stage21_uvf_seed0"), critic("stage21_base_seed1")
    assert b0["seed"] == u0["seed"] == 2100 and b1["seed"] == 2101
    assert b0["reward_identity"] != u0["reward_identity"]
    assert any(not torch.equal(b0["critic_state_dict"][k], b1["critic_state_dict"][k]) for k in b0["critic_state_dict"])
    assert b0["actor_fingerprint"] == u0["actor_fingerprint"] == b1["actor_fingerprint"] == PROTOCOL["actor"]["weights_fingerprint"]
    assert b0["protocol_id"] == "stage21-ddpg-definitive-12k-v1"


# --------------------------------------------------------- execuções sintéticas

class FakeEnv:
    def __init__(self, *, config):
        self.config = config

    def close(self):
        pass


def _fake_episode(mean_q):
    def fake(env, agent, replay, *, episode, training_seed, variant, **_):
        agent.record_environment_step()
        return EpisodeResult(episode=episode, scenario_id="s", reset_seed=0, total_reward=1.0, steps=1, success=True,
                             termination_reason="target_contact", collision=False, wall_collision=False,
                             mean_actor_loss=None, mean_critic_loss=0.1, mean_q=mean_q, mean_target_q=None,
                             noise_start=0.5, noise_end=0.5, total_environment_steps=agent.environment_steps,
                             total_update_steps=agent.update_steps, wall_time_s=0.0)
    return fake


def _fake_evaluation(contacts):
    calls = {"n": 0}

    def fake(env, agent, scenarios, *, max_steps, diagnostics=None):
        k = contacts[min(calls["n"], len(contacts) - 1)]
        calls["n"] += 1
        return ([{"scenario_id": f"e{i}", "success": i < k, "collision": False, "wall_collision": i >= k,
                  "termination_reason": "target_contact" if i < k else "wall_collision", "steps": 10}
                 for i in range(10)], [{"step": 1}])
    return fake


def _profile(tmp_path, run, episodes):
    document = json.loads((ROOT / run["profile"]).read_text(encoding="utf-8"))
    document["execution"].update({"episodes": episodes, "checkpoint_every": 2, "evaluation_frequency": 2})
    path = tmp_path / f"{run['run_id']}_profile.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _train(monkeypatch, tmp_path, run, init, run_dir, *, episodes=4, mean_q=3.0, contacts=(9,), stop_after=None):
    monkeypatch.setattr(train, "VSSSNavigationEnv", FakeEnv)
    fake = _fake_episode(mean_q)
    if stop_after is not None:
        from vsss_ai.ddpg.run_control import request_safe_stop

        def stopping(env, agent, replay, **kw):
            result = fake(env, agent, replay, **kw)
            if kw["episode"] + 1 == stop_after:
                request_safe_stop(run_dir, requested_by="test")
            return result
        monkeypatch.setattr(train, "train_episode", stopping)
    else:
        monkeypatch.setattr(train, "train_episode", fake)
    monkeypatch.setattr(train, "evaluate_scenarios", _fake_evaluation(list(contacts)))
    monkeypatch.setattr(sys, "argv", [
        "train.py", "--experiment-config", str(_profile(tmp_path, run, episodes)), "--run-id", run["run_id"],
        "--output-dir", str(run_dir), "--init-actor", str(ACTOR), "--init-critic", str(init / "critic_init.pt"),
        "--init-replay", str(init / "replay_init.npz"), "--guard-config", str(ROOT / run["guard"]),
        "--evaluate-initial", "--evaluation-scenarios", str(ROOT / PROTOCOL["evaluation"]["scenarios"]),
        "--allow-long-training"])
    assert train.main() == 0


@pytest.fixture()
def synthetic(tmp_path, monkeypatch, inits):
    runs = copy.deepcopy(PROTOCOL["runs"])
    for run in runs:
        run["episodes"] = 4
        run["run_dir"] = str(tmp_path / "runs" / run["run_id"])
        run["init_dir"] = str(inits.get(run["run_id"], tmp_path / "missing_init" / run["run_id"]))
    protocol = {**PROTOCOL, "runs": runs}
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text(json.dumps(protocol), encoding="utf-8")
    monkeypatch.setattr(orch, "PROTOCOL_PATH", protocol_path)
    monkeypatch.setattr(orch, "STATE_DIR", tmp_path / "state")
    monkeypatch.setattr(orch, "GATE_PATH", tmp_path / "state" / "pilot_gate.json")
    monkeypatch.setattr(orch, "OVERRIDE_PATH", tmp_path / "state" / "PILOT_OVERRIDE_DECISION.json")
    monkeypatch.setattr(orch, "PILOT_RUNS", tmp_path / "pilot")
    return {r["run_id"]: r for r in runs}


@needs_actor
def test_orchestrator_decisions_for_every_state(tmp_path, monkeypatch, inits, synthetic):
    runs = synthetic
    base0, uvf0, base1 = runs["stage21_base_seed0"], runs["stage21_uvf_seed0"], runs["stage21_base_seed1"]
    _train(monkeypatch, tmp_path, base0, inits["stage21_base_seed0"], Path(base0["run_dir"]))  # completa
    _train(monkeypatch, tmp_path, uvf0, inits["stage21_uvf_seed0"], Path(uvf0["run_dir"]), mean_q=1e3, episodes=8)  # guarda dispara no 5º
    _train(monkeypatch, tmp_path, base1, inits["stage21_base_seed1"], Path(base1["run_dir"]), stop_after=2)  # parada manual
    assert orch.decide(base0)[0] == "skip_completed"
    assert orch.decide(uvf0)[0] == "skip_stopped_by_guard"
    assert orch.decide(base1) == ("resume", orch.decide(base1)[1]) and orch.decide(base1)[1]["state"] == "stopped_by_request"
    assert orch.decide(runs["stage21_uvf_seed1"])[0] == "prepare_then_start"
    early = Path(runs["stage21_base_seed2"]["run_dir"]) / "checkpoints"
    early.mkdir(parents=True)
    (early / "episode_0000.pt").write_bytes(b"x")
    runs["stage21_base_seed2"]["init_dir"] = str(inits["stage21_base_seed0"])
    assert orch.decide(runs["stage21_base_seed2"])[0] == "restart_after_early_abort"
    # queda de energia: summary ficou como 'running'
    summary_path = Path(base1["run_dir"]) / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["status"] = "running"
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    action, state = orch.decide(base1)
    assert action == "resume" and state["state"] == "interrupted"


@needs_actor
def test_resume_command_continues_without_repeating_episodes(tmp_path, monkeypatch, inits, synthetic):
    run = synthetic["stage21_base_seed1"]
    run_dir = Path(run["run_dir"])
    _train(monkeypatch, tmp_path, run, inits["stage21_base_seed1"], run_dir, stop_after=2)
    commands = orch.run_commands(run, json.loads(orch.PROTOCOL_PATH.read_text(encoding="utf-8")), "cpu", sys.executable)
    resume = commands["resume"]
    assert "--recover" in resume and "--init-critic" not in resume
    resume[resume.index("--checkpoint-every") + 1] = "2"
    resume[resume.index("--evaluation-frequency") + 1] = "2"
    monkeypatch.setattr(train, "train_episode", _fake_episode(3.0))
    monkeypatch.setattr(train, "evaluate_scenarios", _fake_evaluation([9]))
    monkeypatch.setattr(sys, "argv", ["train.py", *resume[2:]])
    assert train.main() == 0
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert [e["episode"] for e in summary["episodes"]] == [0, 1, 2, 3]
    assert summary["status"] == "completed"
    assert orch.decide(run)[0] == "skip_completed"
    evaluations = [e["after_episode"] for e in summary["periodic_evaluations"]]
    assert evaluations == sorted(set(evaluations)) and evaluations[0] == 0


@needs_actor
def test_status_and_summary_on_synthetic_runs(tmp_path, monkeypatch, inits, synthetic, capsys):
    run = synthetic["stage21_base_seed0"]
    _train(monkeypatch, tmp_path, run, inits["stage21_base_seed0"], Path(run["run_dir"]), contacts=(9, 7, 8))
    assert orch.status(None) == 0
    output = capsys.readouterr().out
    assert "stage21_base_seed0" in output and "completed" in output and "not_started" in output
    assert orch.summary(None) == 0
    report = json.loads((orch.STATE_DIR / "stage21_summary.json").read_text(encoding="utf-8"))
    item = report["runs"]["stage21_base_seed0"]
    assert item["bc16_episode0"]["contact_rate"] == pytest.approx(0.9)
    assert item["selected_checkpoint"]["after_episode"] == 0
    assert item["retention_vs_bc16_final"] == pytest.approx(-0.1)


@needs_actor
def test_pilot_gate_and_explicit_override(tmp_path, monkeypatch, inits, synthetic):
    pilot_runs = {v: copy.deepcopy(synthetic[f"stage21_{v}_seed0"]) for v in ("base", "uvf")}
    for variant, run in pilot_runs.items():
        _train(monkeypatch, tmp_path, run, inits[f"stage21_{variant}_seed0"], orch.PILOT_RUNS / f"run_{variant}",
               episodes=100, contacts=(9, 9, 9) if variant == "base" else (9, 5, 4))
    assert orch.pilot_report(None) == 0
    gate = json.loads(orch.GATE_PATH.read_text(encoding="utf-8"))
    assert gate["variants"]["base"]["criteria"]["G1_completed"]
    assert gate["approved"] is False and any(c.startswith("uvf:") for c in gate["failed_criteria"])
    allowed, reason = orch.gate_allows_training()
    assert not allowed and "decisão explícita" in reason
    orch.OVERRIDE_PATH.write_text(json.dumps({"decided_by": "x", "date": "2026-11-12", "justification": "",
                                              "acknowledged_failed_criteria": gate["failed_criteria"]}), encoding="utf-8")
    assert not orch.gate_allows_training()[0]
    orch.OVERRIDE_PATH.write_text(json.dumps({"decided_by": "grupo", "date": "2026-11-12", "justification": "decisão registrada",
                                              "acknowledged_failed_criteria": gate["failed_criteria"]}), encoding="utf-8")
    assert orch.gate_allows_training()[0]
    with pytest.raises(SystemExit):
        monkeypatch.setattr(sys, "argv", ["orch", "run"])
        orch.main()  # sem --i-authorize-stage21-training


# ------------------------------------------------------------------ proteções

def test_final_evaluation_is_blocked_without_freeze_and_confirmation(tmp_path, monkeypatch):
    monkeypatch.setattr(final_eval, "FREEZE", tmp_path / "missing_freeze.json")
    monkeypatch.setattr(sys, "argv", ["final", "--final-scenarios", str(tmp_path / "x.json"),
                                      "--output-dir", str(tmp_path / "out"), "--i-confirm-methods-frozen"])
    with pytest.raises(SystemExit, match="congelamento"):
        final_eval.main()
    freeze = tmp_path / "freeze.json"
    freeze.write_text(json.dumps({"selections": []}), encoding="utf-8")
    monkeypatch.setattr(final_eval, "FREEZE", freeze)
    monkeypatch.setattr(sys, "argv", ["final", "--final-scenarios", str(tmp_path / "x.json"),
                                      "--output-dir", str(tmp_path / "out")])
    with pytest.raises(SystemExit, match="confirmação"):
        final_eval.main()
    fake = tmp_path / "fake_final.json"
    fake.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["final", "--final-scenarios", str(fake), "--output-dir", str(tmp_path / "out"),
                                      "--i-confirm-methods-frozen"])
    with pytest.raises(SystemExit, match="SHA-256"):
        final_eval.main()


def test_results_pack_light_mode_excludes_checkpoints(tmp_path, monkeypatch):
    source = tmp_path / "logs" / "stage21" / "runs" / "x"
    (source / "checkpoints").mkdir(parents=True)
    (source / "summary.json").write_text("{}", encoding="utf-8")
    (source / "checkpoints" / "episode_0000.pt").write_bytes(b"pt")
    (source / "checkpoints" / "episode_0000.pt.sha256.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(pack, "ROOT", tmp_path)
    monkeypatch.setattr(pack, "SOURCES", [tmp_path / "logs" / "stage21"])
    output = tmp_path / "results.zip"
    monkeypatch.setattr(sys, "argv", ["pack", "--output", str(output)])
    assert pack.main() == 0
    import zipfile

    names = zipfile.ZipFile(output).namelist()
    assert "logs/stage21/runs/x/summary.json" in names and not any(n.endswith(".pt") for n in names)
    assert "RESULTS_MANIFEST.sha256.json" in names


def test_stage21_workflow_files_have_no_notebook_absolute_paths():
    files = [ROOT / "configs/stage21_definitive_protocol_v1.json", *(ROOT / "configs").glob("stage21_ddpg_*.json"),
             *(ROOT / "configs").glob("stage20b_*.json"), ROOT / "scripts/stage21_training.sh",
             ROOT / "scripts/stage20b_pilot.sh", ROOT / "tools/stage21_orchestrator.py",
             ROOT / "tools/stage21_final_evaluation.py", ROOT / "tools/stage21_pack_results.py",
             ROOT / "tools/stage20b_prepare_initialization.py", ROOT / "tools/remote_environment_check.py",
             ROOT / "src/vsss_ai/ddpg/initialization.py", ROOT / "ddpg/train.py", ROOT / "ddpg/evaluate.py"]
    pattern = re.compile(r"(C:\\\\Users|C:/Users|/mnt/c/|PROJETOS FACUL|/home/[a-z])", re.IGNORECASE)
    offenders = [str(f.relative_to(ROOT)) for f in files if pattern.search(f.read_text(encoding="utf-8"))]
    assert offenders == []
