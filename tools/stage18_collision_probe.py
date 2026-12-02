#!/usr/bin/env python3
"""Etapa 18: sonda física curta de colisões no FIRASim gráfico.

Executa políticas roteirizadas (heading absoluto constante ou heading relativo
ao atual), sem aprendizado, e registra por passo a telemetria do simulador, o
comando enviado, o deslocamento efetivo, a decisão de terminação do ambiente
e duas medidas geométricas independentes:

* ``v1_*``: as funções históricas do ambiente (chassi quadrado, sem rodas,
  sem cantos, sem tolerância);
* ``phys_*``: folgas assinadas da pegada física derivada do FIRASim
  (``vsss_ai.collision_geometry``), com e sem rodas.

O bloqueio físico é inferido de forma independente dos detectores: avanço
comandado e deslocamento < 1 mm em passos consecutivos.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
from dataclasses import asdict, fields, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from vsss_ai import collision_geometry as cg
from vsss_ai.config import EnvironmentConfig
from vsss_ai.env import VSSSNavigationEnv, oriented_square_circle_contact

ROOT = Path(__file__).resolve().parents[1]
BLOCK_DISPLACEMENT_M = 1e-3
BLOCK_MIN_FORWARD = 1.0


def wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_env(collision_model: str, max_steps: int) -> VSSSNavigationEnv:
    config = replace(EnvironmentConfig(), max_steps=max_steps, use_uvf_reward=False)
    names = {item.name for item in fields(EnvironmentConfig)}
    if "collision_model" in names:
        config = replace(config, collision_model=collision_model)
    elif collision_model != "v1_legacy":
        raise SystemExit("este ambiente só oferece o modelo v1_legacy")
    return VSSSNavigationEnv(config=config)


def measure(env: VSSSNavigationEnv) -> dict:
    frame = env.current_frame
    robot = env._active_robot(frame)
    obstacles = env._obstacle_robots(frame)
    with_wheels = cg.RobotBodyGeometry(include_wheels=True)
    chassis_only = cg.RobotBodyGeometry(include_wheels=False)
    agent_w = cg.robot_footprint(robot.x, robot.y, robot.orientation, with_wheels)
    agent_c = cg.robot_footprint(robot.x, robot.y, robot.orientation, chassis_only)
    gaps_w = cg.field_boundary_gaps(agent_w)
    gaps_c = cg.field_boundary_gaps(agent_c)
    obstacle_rows = {}
    min_sep_w = math.inf
    min_sep_c = math.inf
    for index, obstacle in enumerate(obstacles):
        ow = cg.robot_footprint(obstacle.x, obstacle.y, obstacle.orientation, with_wheels)
        oc = cg.robot_footprint(obstacle.x, obstacle.y, obstacle.orientation, chassis_only)
        sep_w = cg.body_separation(agent_w, ow)
        sep_c = cg.body_separation(agent_c, oc)
        min_sep_w = min(min_sep_w, sep_w)
        min_sep_c = min(min_sep_c, sep_c)
        obstacle_rows.update(
            {
                f"obstacle{index}_x": obstacle.x,
                f"obstacle{index}_y": obstacle.y,
                f"obstacle{index}_orientation": obstacle.orientation,
                f"obstacle{index}_sep_wheels_m": sep_w,
                f"obstacle{index}_sep_chassis_m": sep_c,
                f"obstacle{index}_v1_sat_collide": env._oriented_squares_collide(robot, obstacle),
            }
        )
    ball = frame.ball
    ball_distance_center = math.hypot(ball.x - robot.x, ball.y - robot.y)
    return {
        "frame_step": frame.step,
        "robot_x": robot.x,
        "robot_y": robot.y,
        "robot_orientation": robot.orientation,
        "robot_vx": robot.vx,
        "robot_vy": robot.vy,
        "robot_angular_velocity": robot.angular_velocity,
        "ball_x": ball.x,
        "ball_y": ball.y,
        "ball_center_distance_m": ball_distance_center,
        "v1_touches_wall": env._touches_wall(robot, frame),
        "v1_outside_rectangle": abs(robot.x) > frame.field.length / 2 or abs(robot.y) > frame.field.width / 2,
        "v1_ball_contact": env._target_contact(frame),
        "phys_min_wall_gap_chassis_m": min(v for k, v in gaps_c.items() if k.startswith("wall")),
        "phys_min_wall_gap_wheels_m": min(v for k, v in gaps_w.items() if k.startswith("wall")),
        "phys_min_corner_gap_chassis_m": min(v for k, v in gaps_c.items() if k.startswith("corner")),
        "phys_min_corner_gap_wheels_m": min(v for k, v in gaps_w.items() if k.startswith("corner")),
        "phys_nearest_boundary": min(gaps_w, key=gaps_w.get),
        "phys_min_obstacle_sep_wheels_m": min_sep_w,
        "phys_min_obstacle_sep_chassis_m": min_sep_c,
        **obstacle_rows,
    }


def run_case(env: VSSSNavigationEnv, case: dict) -> tuple[list[dict], dict]:
    observation, reset_info = env.reset(
        seed=int(case["seed"]),
        options={"scenario": case, "scenario_id": case["case_id"], "scenario_category": case["group"]},
    )
    rows: list[dict] = []
    before = measure(env)
    initial_obstacles = [(before[f"obstacle{i}_x"], before[f"obstacle{i}_y"]) for i in range(3)]
    blocked_streak = 0
    max_blocked_streak = 0
    terminated = truncated = False
    info: dict = {}
    for step in range(1, int(case["max_steps"]) + 1):
        heading_now = before["robot_orientation"]
        if case["mode"] == "absolute_heading":
            desired = float(case["heading_rad"])
        elif case["mode"] == "relative_offset":
            desired = wrap(heading_now + float(case["relative_offset_rad"]))
        else:
            raise ValueError(case["mode"])
        desired = float(np.clip(desired, -math.pi, math.pi))
        _obs, _reward, terminated, truncated, info = env.step(np.array([desired], dtype=np.float32))
        after = measure(env)
        displacement = math.hypot(after["robot_x"] - before["robot_x"], after["robot_y"] - before["robot_y"])
        forward = float(info["controller_forward_component"])
        blocked = forward >= BLOCK_MIN_FORWARD and displacement < BLOCK_DISPLACEMENT_M
        blocked_streak = blocked_streak + 1 if blocked else 0
        max_blocked_streak = max(max_blocked_streak, blocked_streak)
        obstacle_shift = max(
            math.hypot(after[f"obstacle{i}_x"] - x0, after[f"obstacle{i}_y"] - y0)
            for i, (x0, y0) in enumerate(initial_obstacles)
        )
        rows.append(
            {
                "case_id": case["case_id"],
                "group": case["group"],
                "step": step,
                "commanded_heading": desired,
                "heading_before": heading_now,
                "heading_error": info["heading_error"],
                "controller_forward_component": forward,
                "controller_turn_component": info["controller_turn_component"],
                "controller_speed_scale": info["controller_speed_scale"],
                "wheel_left": info["wheel_left"],
                "wheel_right": info["wheel_right"],
                "displacement_m": displacement,
                "heading_change_rad": wrap(after["robot_orientation"] - heading_now),
                "blocked_forward": blocked,
                "blocked_streak": blocked_streak,
                "max_obstacle_shift_m": obstacle_shift,
                **after,
                "terminated": terminated,
                "truncated": truncated,
                "termination_reason": info["termination_reason"],
                "info_collision": info["collision"],
                "info_wall_collision": info["wall_collision"],
                "info_target_contact": info["target_contact"],
            }
        )
        before = after
        if terminated or truncated:
            break
    last = rows[-1]
    first_blocked = next((r for r in rows if r["blocked_streak"] >= 3), None)
    summary = {
        "case_id": case["case_id"],
        "group": case["group"],
        "expected_physical_event": case["expected_physical_event"],
        "note": case["note"],
        "steps": len(rows),
        "terminated": last["terminated"],
        "truncated": last["truncated"],
        "termination_reason": last["termination_reason"],
        "max_blocked_streak": max_blocked_streak,
        "blocked_first_step": first_blocked["step"] if first_blocked else None,
        "blocked_wall_gap_wheels_m": first_blocked["phys_min_wall_gap_wheels_m"] if first_blocked else None,
        "blocked_wall_gap_chassis_m": first_blocked["phys_min_wall_gap_chassis_m"] if first_blocked else None,
        "blocked_corner_gap_wheels_m": first_blocked["phys_min_corner_gap_wheels_m"] if first_blocked else None,
        "blocked_obstacle_sep_wheels_m": first_blocked["phys_min_obstacle_sep_wheels_m"] if first_blocked else None,
        "blocked_obstacle_sep_chassis_m": first_blocked["phys_min_obstacle_sep_chassis_m"] if first_blocked else None,
        "min_wall_gap_wheels_m": min(r["phys_min_wall_gap_wheels_m"] for r in rows),
        "min_wall_gap_chassis_m": min(r["phys_min_wall_gap_chassis_m"] for r in rows),
        "min_corner_gap_wheels_m": min(r["phys_min_corner_gap_wheels_m"] for r in rows),
        "min_corner_gap_chassis_m": min(r["phys_min_corner_gap_chassis_m"] for r in rows),
        "min_obstacle_sep_wheels_m": min(r["phys_min_obstacle_sep_wheels_m"] for r in rows),
        "min_obstacle_sep_chassis_m": min(r["phys_min_obstacle_sep_chassis_m"] for r in rows),
        "max_obstacle_shift_m": max(r["max_obstacle_shift_m"] for r in rows),
        "min_ball_center_distance_m": min(r["ball_center_distance_m"] for r in rows),
        "any_v1_sat_collide": any(r[f"obstacle{i}_v1_sat_collide"] for r in rows for i in range(3)),
        "any_v1_touches_wall": any(r["v1_touches_wall"] for r in rows),
        "total_displacement_m": sum(r["displacement_m"] for r in rows),
        "total_abs_heading_change_rad": sum(abs(r["heading_change_rad"]) for r in rows),
        "final_robot": {k: last[k] for k in ("robot_x", "robot_y", "robot_orientation")},
        "reset_validated": bool(reset_info.get("reset_validation", {}).get("validated")),
    }
    return rows, summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=ROOT / "configs" / "stage18_collision_cases_v1.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--collision-model", default="v1_legacy")
    parser.add_argument("--only", nargs="*", help="prefixos de case_id a executar")
    args = parser.parse_args()

    if args.output_dir.exists():
        raise SystemExit(f"saída já existe (não sobrescrevo): {args.output_dir}")
    document = json.loads(args.cases.read_text(encoding="utf-8"))
    if document.get("reserved_final_scenarios_used") is not False:
        raise SystemExit("arquivo de casos não declara exclusão dos cenários finais")
    cases = document["scenarios"]
    if args.only:
        cases = [c for c in cases if any(c["case_id"].startswith(p) for p in args.only)]
    max_steps = max(int(c["max_steps"]) for c in cases)
    env = build_env(args.collision_model, max_steps)
    args.output_dir.mkdir(parents=True)
    all_rows: list[dict] = []
    summaries: list[dict] = []
    started = datetime.now(timezone.utc).isoformat()
    try:
        for case in cases:
            env.config = replace(env.config, max_steps=int(case["max_steps"]))
            rows, summary = run_case(env, case)
            all_rows.extend(rows)
            summaries.append(summary)
            print(
                f"{summary['case_id']:24s} steps={summary['steps']:3d} reason={str(summary['termination_reason']):15s} "
                f"blocked_streak={summary['max_blocked_streak']:3d} wallgap_w={summary['min_wall_gap_wheels_m']*1000:+7.2f}mm "
                f"cornergap_w={summary['min_corner_gap_wheels_m']*1000:+7.2f}mm obs_sep_w={summary['min_obstacle_sep_wheels_m']*1000:+7.2f}mm "
                f"obs_sep_c={summary['min_obstacle_sep_chassis_m']*1000:+7.2f}mm ball_d={summary['min_ball_center_distance_m']:.4f}",
                flush=True,
            )
    finally:
        env.close()
    fieldnames: list[str] = []
    for row in all_rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with (args.output_dir / "steps.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)
    report = {
        "schema_version": 1,
        "tool": "tools/stage18_collision_probe.py",
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "collision_model": args.collision_model,
        "environment_config": asdict(env.config),
        "cases_file": str(args.cases),
        "cases_sha256": sha256(args.cases),
        "env_source_sha256": sha256(ROOT / "src" / "vsss_ai" / "env.py"),
        "geometry_source_sha256": sha256(ROOT / "src" / "vsss_ai" / "collision_geometry.py"),
        "blocked_definition": {
            "forward_component_min": BLOCK_MIN_FORWARD,
            "displacement_max_m": BLOCK_DISPLACEMENT_M,
            "consecutive_steps_for_summary": 3,
        },
        "cases": summaries,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
