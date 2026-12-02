#!/usr/bin/env python3
"""Etapa 22, seção 8: magnitude da descontinuidade do Critic entre a = +π e a = −π.

Somente leitura e sem simulador. Estados de sonda: as 2.249 transições
``warmup_train`` (as mesmas do aquecimento). Para cada Critic, mede
|Q(s,+π) − Q(s,−π)| (a mesma direção física), |∂Q/∂a| em ±π e, como escala,
a amplitude max_a Q − min_a Q numa grade de 64 headings. Também mede com que
frequência o especialista UVF e o BC16 pedem headings perto de ±π.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vsss_ai.ddpg.checkpoint import read_checkpoint  # noqa: E402
from vsss_ai.ddpg.networks import Critic  # noqa: E402
from vsss_ai.ddpg.stage22_probe import periodicity_gap  # noqa: E402
from vsss_ai.ddpg.td3 import AlgorithmConfig, load_demonstrations_for_algorithm  # noqa: E402
from vsss_ai.imitation.behavior_cloning import load_supervised_actor  # noqa: E402

PROTOCOL = json.loads((ROOT / "configs" / "stage22_protocol_v1.json").read_text(encoding="utf-8"))
NEAR = 0.1


def critic_from(state_dict) -> Critic:
    critic = Critic(16, 1, (256, 256))
    critic.load_state_dict(state_dict)
    critic.eval()
    return critic


def measure(critic: Critic, states: torch.Tensor) -> dict[str, float]:
    gap, grad_plus, grad_minus = periodicity_gap(critic, states)
    grid = torch.linspace(-math.pi, math.pi, 64)
    with torch.no_grad():
        q = torch.stack([critic(states, torch.full((states.shape[0], 1), float(a))) for a in grid], dim=1)[:, :, 0]
    amplitude = (q.max(dim=1).values - q.min(dim=1).values).numpy()
    ratio = gap / np.maximum(amplitude, 1e-6)
    return {"gap_mean": float(gap.mean()), "gap_median": float(np.median(gap)), "gap_p90": float(np.percentile(gap, 90)),
            "gap_max": float(gap.max()), "action_amplitude_mean": float(amplitude.mean()),
            "gap_over_amplitude_mean": float(ratio.mean()), "dq_da_abs_plus_pi": grad_plus,
            "dq_da_abs_minus_pi": grad_minus}


def main() -> int:
    with np.load(ROOT / PROTOCOL["warmup_dataset"]["path"], allow_pickle=False) as data:
        states = torch.as_tensor(data["states"][data["split"] == "warmup_train"])
    report: dict[str, object] = {"probe_states": int(states.shape[0]), "near_pi_rad": NEAR, "critics": {}}
    critics = report["critics"]
    for run in sorted((ROOT / "logs" / "stage21" / "runs").glob("*_seed*")):
        checkpoints = sorted((run / "checkpoints").glob("safe_stop_episode_*.pt"))
        for label, path in (("episode_0000", run / "checkpoints" / "episode_0000.pt"),
                            ("final_safe_stop", checkpoints[-1] if checkpoints else None)):
            if path is not None and path.exists():
                payload = read_checkpoint(path)
                critics[f"stage21/{run.name}/{label}"] = {
                    "checkpoint": str(path.relative_to(ROOT)),
                    "completed_episodes": int(payload["training_state"]["completed_episodes"]),
                    **measure(critic_from(payload["agent"]["critic"]), states)}
    for letter in ("A", "B", "C"):
        path = ROOT / "logs" / "stage22" / "init" / letter / "critic_init.pt"
        if path.exists():
            payload = torch.load(path, map_location="cpu", weights_only=False)
            critics[f"stage22/init_{letter}/critic_1"] = measure(critic_from(payload["critic_state_dict"]), states)
            if "critic_2_state_dict" in payload:
                critics[f"stage22/init_{letter}/critic_2"] = measure(critic_from(payload["critic_2_state_dict"]), states)
    actor, _contract, _ = load_supervised_actor(ROOT / PROTOCOL["actor"]["checkpoint"], expected_contract="observation_16_uvf")
    algorithm = AlgorithmConfig(name="td3_bc_online", demonstration_sources=tuple(PROTOCOL["demonstrations"]["sources"]),
                                demonstration_sha256=tuple(PROTOCOL["demonstrations"]["sha256"]))
    demos = load_demonstrations_for_algorithm(algorithm, ROOT)
    with torch.no_grad():
        bc16_probe = actor(states).numpy()[:, 0]
        bc16_demo = actor(torch.as_tensor(demos.states)).numpy()[:, 0]
    near = lambda a: float(np.mean(np.abs(a) > math.pi - NEAR))  # noqa: E731
    report["headings_near_pi"] = {
        "uvf_expert_labels": near(demos.actions[:, 0]), "bc16_on_demonstration_states": near(bc16_demo),
        "bc16_on_probe_states": near(bc16_probe), "replay_actions_warmup": near(
            np.load(ROOT / PROTOCOL["warmup_dataset"]["path"])["actions"][:, 0]),
        "uvf_expert_abs_heading_gt_150deg": float(np.mean(np.abs(demos.actions[:, 0]) > math.radians(150))),
    }
    output = ROOT / "logs" / "stage22" / "angular_discontinuity.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    compact = {k: {m: round(v[m], 4) for m in ("gap_mean", "gap_p90", "action_amplitude_mean", "gap_over_amplitude_mean")}
               for k, v in critics.items()}
    print(json.dumps({"critics": compact, "headings_near_pi": report["headings_near_pi"]}, indent=2))
    print(f"relatório: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
