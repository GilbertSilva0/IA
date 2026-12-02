#!/usr/bin/env python3
"""Valida no FIRASim real o sinal de rotação do controlador."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from vsss_ai.config import EnvironmentConfig
from vsss_ai.controller import wrap_angle
from vsss_ai.env import VSSSNavigationEnv


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20261103)
    parser.add_argument("--duration", type=float, default=0.30)
    args = parser.parse_args()
    config = replace(EnvironmentConfig(), control_interval_s=args.duration, max_steps=2)
    env = VSSSNavigationEnv(config=config)
    evidence = {"timestamp_utc": datetime.now(timezone.utc).isoformat()}
    try:
        _observation, reset_info = env.reset(seed=args.seed)
        before = env.current_frame.robot(config.agent_id, config.agent_yellow)
        desired = wrap_angle(before.orientation + math.pi / 2.0)
        _obs, _reward, _terminated, _truncated, info = env.step(
            np.array([desired], dtype=np.float32)
        )
        after = env.current_frame.robot(config.agent_id, config.agent_yellow)
        delta = wrap_angle(after.orientation - before.orientation)
        evidence.update(
            {
                "success": delta > 0.02 and info["wheel_right"] > info["wheel_left"],
                "seed": args.seed,
                "frame_before": reset_info["frame_step"],
                "frame_after": info["frame_step"],
                "orientation_before_rad": before.orientation,
                "orientation_after_rad": after.orientation,
                "orientation_delta_rad": delta,
                "desired_heading_rad": desired,
                "wheel_left": info["wheel_left"],
                "wheel_right": info["wheel_right"],
            }
        )
    except Exception as exc:
        evidence.update({"success": False, "error": f"{type(exc).__name__}: {exc}"})
    finally:
        env.close()
    path = ROOT / "logs" / f"controller_real_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(json.dumps(evidence, indent=2))
    print(f"evidence: {path}")
    return 0 if evidence.get("success") else 1


if __name__ == "__main__":
    raise SystemExit(main())

