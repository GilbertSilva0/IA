#!/usr/bin/env python3
"""Diagnóstico CPU/CUDA e smoke matemático sem iniciar treinamento."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import platform
import shutil
import sys
import time

import numpy as np
import torch

from vsss_ai.ddpg.agent import DDPGAgent
from vsss_ai.ddpg.config import DDPGConfig
from vsss_ai.ddpg.replay_buffer import ReplayBuffer
from vsss_ai.ddpg.seeding import seed_everything


ROOT = Path(__file__).resolve().parents[1]


def memory_info() -> dict[str, int | None]:
    values: dict[str, int] = {}
    path = Path("/proc/meminfo")
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if ":" in line:
                name, rest = line.split(":", 1)
                parts = rest.split()
                if parts and parts[0].isdigit():
                    values[name] = int(parts[0]) * 1024
    return {
        "total_bytes": values.get("MemTotal"),
        "available_bytes": values.get("MemAvailable"),
    }


def select_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA solicitada, mas indisponível no PyTorch")
    return requested


def optimizer_devices(agent: DDPGAgent) -> list[str]:
    devices: set[str] = set()
    for optimizer in (agent.actor_optimizer, agent.critic_optimizer):
        for state in optimizer.state.values():
            for value in state.values():
                if isinstance(value, torch.Tensor):
                    devices.add(str(value.device))
    return sorted(devices)


def mathematical_smoke(device: str) -> dict[str, object]:
    seed_everything(90210)
    config = replace(DDPGConfig(), batch_size=16, replay_capacity=64)
    agent = DDPGAgent(config, seed=90210, device=device)
    replay = ReplayBuffer(16, 1, 64, seed=90211)
    rng = np.random.default_rng(90212)
    for _ in range(32):
        state = rng.normal(size=16).astype(np.float32)
        next_state = rng.normal(size=16).astype(np.float32)
        action = rng.uniform(-math.pi, math.pi, size=1).astype(np.float32)
        replay.add(state, action, float(rng.normal()), next_state, False, False)
    before = [value.detach().clone() for value in agent.actor.parameters()]
    metrics = agent.update(replay)
    parameters_changed = any(
        not torch.equal(old, new.detach())
        for old, new in zip(before, agent.actor.parameters(), strict=True)
    )
    values = [
        metrics.actor_loss, metrics.critic_loss, metrics.mean_q, metrics.mean_target_q
    ]
    return {
        "parameters_changed": parameters_changed,
        "metrics_finite": all(math.isfinite(value) for value in values),
        "actor_loss": metrics.actor_loss,
        "critic_loss": metrics.critic_loss,
        "mean_q": metrics.mean_q,
        "model_devices": sorted({str(p.device) for p in agent.actor.parameters()}),
        "optimizer_state_devices": optimizer_devices(agent),
    }


def firasim_read_only() -> dict[str, object]:
    from vsss_ai.firasim_client import FIRASimClient

    with FIRASimClient(default_timeout=3.0) as client:
        frame = client.receive_frame(timeout=3.0)
    return {
        "step": frame.step,
        "blue_robots": len(frame.blue),
        "yellow_robots": len(frame.yellow),
        "field_width": frame.field.width,
        "field_length": frame.field.length,
        "commands_sent": 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--firasim-read-only", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        device = select_device(args.device)
        disk = shutil.disk_usage(ROOT)
        document: dict[str, object] = {
            "schema_version": 1,
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_runtime": torch.version.cuda,
            "requested_device": args.device,
            "effective_device": device,
            "gpu_name": (
                torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
            ),
            "gpu_count": torch.cuda.device_count(),
            "vram_allocated_bytes": (
                torch.cuda.memory_allocated(0) if torch.cuda.is_available() else 0
            ),
            "vram_reserved_bytes": (
                torch.cuda.memory_reserved(0) if torch.cuda.is_available() else 0
            ),
            "vram_free_total_bytes": (
                list(torch.cuda.mem_get_info(0)) if torch.cuda.is_available() else None
            ),
            "system_memory": memory_info(),
            "disk_free_gib": disk.free / 1024**3,
            "torch_threads": torch.get_num_threads(),
            "mathematical_smoke": mathematical_smoke(device),
            "firasim": firasim_read_only() if args.firasim_read_only else None,
            "process_id": os.getpid(),
            "timestamp_epoch": time.time(),
        }
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(document, indent=2), encoding="utf-8")
        print(json.dumps(document, indent=2))
        smoke = document["mathematical_smoke"]
        return 0 if smoke["parameters_changed"] and smoke["metrics_finite"] else 1
    except Exception as exc:
        print(json.dumps({"success": False, "error": str(exc)}, indent=2))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
