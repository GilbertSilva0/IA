"""Etapa 23: bateria de validação (TD3+BC base x UVF, seeds 0-1, 4 x 100 episódios).

Só infraestrutura: nada aqui treina no FIRASim. A integração usa o treinador
sintético (ddpg/train.py real + ambiente falso) em diretório temporário.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tools import stage23_orchestrator as orch
from tools import stage23_report as report

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "configs" / "stage23_validation400_protocol_v1.json"
PROTOCOL = json.loads(PATH.read_text(encoding="utf-8"))
DEFINITIVE = json.loads((ROOT / "configs" / "stage23_protocol_v1.json").read_text(encoding="utf-8"))
ASSETS = (ROOT / PROTOCOL["actor"]["checkpoint"]).exists()


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sem_logs_locais(problemas: list[str]) -> list[str]:
    """Num clone do GitHub não há ``logs/`` (não versionado): a ausência dos insumos do
    BC16 não é divergência. Com ``logs/`` presente, qualquer problema continua contando."""
    if (ROOT / "logs").exists():
        return problemas
    return [p for p in problemas if not p.startswith("ausente: logs/")]


def test_validation_protocol_frozen_budget_and_order():
    assert not _sem_logs_locais(orch.verify_hashes(PROTOCOL))
    assert orch.validate_comparison(PROTOCOL) == []
    runs = sorted(PROTOCOL["runs"], key=lambda r: r["order"])
    assert [(r["variant"], r["seed"]) for r in runs] == [("base", 0), ("uvf", 0), ("base", 1), ("uvf", 1)]
    assert sum(r["episodes"] for r in runs) == 400 == PROTOCOL["budget"]["planned_training_episodes"]
    assert PROTOCOL["checkpoint_every"] == PROTOCOL["evaluation"]["every_episodes"] == 20
    assert PROTOCOL["evaluation"]["scenarios_sha256"] == DEFINITIVE["evaluation"]["scenarios_sha256"]
    assert _sha(ROOT / PROTOCOL["preregistration"]["path"]) == PROTOCOL["preregistration"]["sha256"]


def test_definitive_campaign_untouched_and_profiles_derived():
    assert _sha(ROOT / "configs" / "stage23_protocol_v1.json") == PROTOCOL["definitive_protocol"]["sha256"]
    assert not _sem_logs_locais(orch.verify_hashes(DEFINITIVE)) and orch.validate_comparison(DEFINITIVE) == []
    for run in PROTOCOL["runs"]:
        source = next(r for r in DEFINITIVE["runs"] if (r["variant"], r["seed"]) == (run["variant"], run["seed"]))
        assert run["definitive_source_profile"] == source["profile"] and _sha(ROOT / source["profile"]) == source["profile_sha256"]
        mine = json.loads((ROOT / run["profile"]).read_text(encoding="utf-8"))
        theirs = json.loads((ROOT / source["profile"]).read_text(encoding="utf-8"))
        for key in set(mine) | set(theirs):
            if key not in ("profile_id", "description", "execution"):
                assert mine[key] == theirs[key], key
        assert mine["execution"] == {**theirs["execution"], "episodes": 100, "checkpoint_every": 20,
                                     "evaluation_frequency": 20}
        assert (run["warmup_seed"], run["demo_seed"], run["guard_sha256"]) == (
            source["warmup_seed"], source["demo_seed"], source["guard_sha256"])


def test_validation_state_is_separate_and_protected(tmp_path):
    assert orch.VALIDATION_STATE.name == "stage23_validation_400" and orch.VALIDATION_STATE != orch.DEFAULT_STATE
    with pytest.raises(SystemExit):
        orch.Campaign(PATH, orch.VALIDATION_STATE / "x", synthetic=True)


def test_global_simulator_lock_is_exclusive(tmp_path):
    first, second = orch.CampaignLock(tmp_path / "sim.lock"), orch.CampaignLock(tmp_path / "sim.lock")
    assert first.acquire()
    assert not second.acquire()          # campanha e bateria nunca disputam o FIRASim
    first.release()
    assert second.acquire()
    second.release()


def _run(label: str, variant: str, *, guard: bool = False, evals=(0.95, 0.95, 0.9), q=3.0) -> dict:
    evaluations = [{"after_episode": 20 * i, "contact_rate": c, "collision_rate": 0.05, "obstacle_collisions": 0,
                    "wall_collisions": 1, "timeouts": 0, "mean_steps_to_contact": 35.0} for i, c in enumerate(evals)]
    return {"variant": variant, "label": label, "guard_events": [{"reason": "Q"}] if guard else [],
            "numerical_anomalies": 0, "evaluations": evaluations, "final_evaluation": evaluations[-1],
            "q": {"last20_mean_q": q},
            "classification": {"completed": label != "interrompida", "improvement_indication": False,
                               "reference": {"C0": 0.95, "K0": 0.05, "S0": 35.0}}}


def test_validation_verdict_rules():
    stable = {"a": _run("preservada", "base"), "b": _run("preservada", "uvf"),
              "c": _run("preservada", "base"), "d": _run("preservada", "uvf")}
    verdict = report.validation_verdict(stable, PROTOCOL)
    assert verdict["all_runs_stable"] and verdict["recommendation"].startswith("ESTÁVEL")
    assert all(v["consistent_across_seeds"] for v in verdict["consistency"].values())
    dip = dict(stable, c=_run("preservada", "base", evals=(0.95, 0.80, 0.95)))          # avaliação intermediária ruim
    assert not report.validation_verdict(dip, PROTOCOL)["per_run"]["c"]["stable"]
    high_q = dict(stable, d=_run("preservada", "uvf", q=13.5))                          # acima do limite teórico uvf
    verdict = report.validation_verdict(high_q, PROTOCOL)
    assert verdict["recommendation"].startswith("NÃO ESTÁVEL")
    guarded = dict(stable, b=_run("interrompida", "uvf", guard=True))
    verdict = report.validation_verdict(guarded, PROTOCOL)
    assert not verdict["consistency"]["uvf"]["consistent_across_seeds"]


@pytest.mark.skipif(not ASSETS, reason="BC16 ausente")
def test_synthetic_validation_battery_end_to_end(tmp_path):
    state = tmp_path / "val400"
    env = dict(os.environ, STAGE23_SYNTH_MARKERS=str(state / "markers"), STAGE23_SYNTH_UPDATES="1",
               STAGE23_SYNTH_GUARD="val400_td3bc_uvf_seed1", PYTHONPATH=str(ROOT / "src"))
    cmd = [sys.executable, str(ROOT / "tools" / "stage23_orchestrator.py"), "supervise", "--i-authorize-stage23-campaign",
           "--synthetic", "--protocol", str(PATH), "--state-dir", str(state), "--synthetic-episodes", "6",
           "--synthetic-every", "2", "--synthetic-runs", "4"]
    result = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=1500)
    assert result.returncode == 0, result.stdout[-3000:]
    summary = json.loads((state / "results" / "summary.json").read_text(encoding="utf-8"))
    assert summary["SYNTHETIC"] and summary["protocol_id"].startswith("stage23-validation-400")
    assert summary["episodes"]["planned"] == 24 and summary["episodes"]["executed"] == 23
    assert summary["runs"]["val400_td3bc_uvf_seed1"]["state"] == "stopped_by_guard"
    verdict = summary["validation_verdict"]
    assert verdict["recommendation"].startswith("NÃO ESTÁVEL")
    assert not verdict["per_run"]["val400_td3bc_uvf_seed1"]["stable"]
    assert summary["runs"]["val400_td3bc_base_seed0"]["actor_updates"] == summary["runs"]["val400_td3bc_base_seed0"]["critic_updates"] // 2
    text = (state / "results" / "report.md").read_text(encoding="utf-8")
    assert "Bateria de validação" in text and "Veredito pré-registrado" in text and "SINTÉTICO" in text
    for name in ("q1_q2_probe.png", "q_twin_gap.png", "evaluation_contact.png"):
        assert (state / "results" / name).exists()
    assert not (orch.VALIDATION_STATE / "results").exists() or not json.loads(
        (orch.VALIDATION_STATE / "results" / "summary.json").read_text()).get("SYNTHETIC")
