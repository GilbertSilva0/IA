"""Cenários de desenvolvimento estratificados da Etapa 19B.

Os cenários respeitam as regras de reset do ambiente (margem de 0,15 m para
robôs, 0,25 m entre robôs/bola-obstáculo, 0,35 m agente-bola). Cada cenário
tem seed própria (namespace 1.9xx.xxx, disjunto das seeds históricas e do
conjunto final reservado 63000-63059).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

CATEGORIES = ("clear_line", "blocked_line", "offset_target", "reverse_heading", "ball_near_wall")
HALF_L, HALF_W = 0.75, 0.65
ROBOT_MARGIN = 0.15
MIN_ROBOT_DISTANCE = 0.25
MIN_TARGET_DISTANCE = 0.35
RESERVED_TOKENS = ("final60", "final_60", "independent_final")


class ReservedScenarioError(ValueError):
    pass


def assert_not_reserved(path: str | Path, document: Mapping[str, Any]) -> None:
    """Recusa o conjunto final reservado (mesma regra da Etapa 17)."""

    lowered = str(path).lower()
    if any(token in lowered for token in RESERVED_TOKENS):
        raise ReservedScenarioError("conjunto final reservado é proibido na Etapa 19B")
    if document.get("reserved_final_scenarios_used") is not False:
        raise ReservedScenarioError("arquivo deve declarar reserved_final_scenarios_used=false")
    for scenario in document.get("scenarios", []):
        identifier = str(scenario.get("scenario_id", "")).lower()
        if identifier.startswith("independent-") or any(token in identifier for token in RESERVED_TOKENS):
            raise ReservedScenarioError(f"cenário reservado detectado: {identifier}")


def _wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def segment_distance(point, start, end) -> tuple[float, float]:
    """Distância do ponto ao segmento e parâmetro t da projeção."""

    sx, sy = end[0] - start[0], end[1] - start[1]
    length2 = sx * sx + sy * sy
    t = ((point[0] - start[0]) * sx + (point[1] - start[1]) * sy) / length2
    tc = min(1.0, max(0.0, t))
    px, py = start[0] + tc * sx, start[1] + tc * sy
    return math.hypot(point[0] - px, point[1] - py), t


def _robot_point(rng: np.random.Generator) -> tuple[float, float]:
    return (
        float(rng.uniform(-HALF_L + ROBOT_MARGIN, HALF_L - ROBOT_MARGIN)),
        float(rng.uniform(-HALF_W + ROBOT_MARGIN, HALF_W - ROBOT_MARGIN)),
    )


def _ball_near_wall(rng: np.random.Generator) -> tuple[float, float]:
    """Bola a 0,08-0,13 m de uma parede reta, fora de cantos e da boca do gol."""

    while True:
        gap = float(rng.uniform(0.08, 0.13))
        wall = int(rng.integers(4))
        if wall in (0, 1):  # leste/oeste: evitar boca do gol |y|<0,25 e cantos
            y = float(rng.uniform(0.25, HALF_W - 0.18)) * (1 if rng.random() < 0.5 else -1)
            x = (HALF_L - gap) * (1 if wall == 0 else -1)
        else:  # norte/sul
            x = float(rng.uniform(-HALF_L + 0.18, HALF_L - 0.18))
            y = (HALF_W - gap) * (1 if wall == 2 else -1)
        return x, y


def _classify(agent, heading, ball, obstacles) -> dict[str, Any]:
    bearing = math.atan2(ball[1] - agent[1], ball[0] - agent[0])
    heading_error = abs(_wrap(bearing - heading))
    segment = [segment_distance(o, agent, ball) for o in obstacles]
    min_clearance = min(distance for distance, _ in segment)
    blocked = any(distance <= 0.06 and 0.25 <= t <= 0.75 for distance, t in segment)
    wall_gap = min(HALF_L - abs(ball[0]), HALF_W - abs(ball[1]))
    return {
        "initial_heading_error_rad": heading_error,
        "min_obstacle_clearance_to_line_m": min_clearance,
        "line_blocked": blocked,
        "ball_wall_gap_m": wall_gap,
        "initial_distance_m": math.dist(agent, ball),
    }


def _accept(category: str, features: Mapping[str, Any]) -> bool:
    error = math.degrees(features["initial_heading_error_rad"])
    clear = features["min_obstacle_clearance_to_line_m"] >= 0.18
    if category == "clear_line":
        return clear and error <= 45.0
    if category == "blocked_line":
        return features["line_blocked"] and error <= 45.0
    if category == "offset_target":
        return clear and 60.0 <= error <= 120.0
    if category == "reverse_heading":
        return clear and error >= 150.0
    if category == "ball_near_wall":
        return features["ball_wall_gap_m"] <= 0.13
    raise ValueError(category)


def generate_scenario(category: str, seed: int, prefix: str, index: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    for _attempt in range(200_000):
        agent = _robot_point(rng)
        ball = _ball_near_wall(rng) if category == "ball_near_wall" else _robot_point(rng)
        if math.dist(agent, ball) < MIN_TARGET_DISTANCE:
            continue
        obstacles: list[tuple[float, float]] = []
        if category == "blocked_line":
            t = float(rng.uniform(0.3, 0.7))
            offset = float(rng.uniform(-0.05, 0.05))
            dx, dy = ball[0] - agent[0], ball[1] - agent[1]
            norm = math.hypot(dx, dy)
            blocker = (agent[0] + t * dx - offset * dy / norm, agent[1] + t * dy + offset * dx / norm)
            if abs(blocker[0]) > HALF_L - ROBOT_MARGIN or abs(blocker[1]) > HALF_W - ROBOT_MARGIN:
                continue
            obstacles.append(blocker)
        while len(obstacles) < 3:
            candidate = _robot_point(rng)
            obstacles.append(candidate)
        points = [agent, *obstacles]
        if any(
            math.dist(points[i], points[j]) < MIN_ROBOT_DISTANCE
            for i in range(len(points))
            for j in range(i + 1, len(points))
        ):
            continue
        if any(math.dist(o, ball) < MIN_ROBOT_DISTANCE for o in obstacles):
            continue
        heading = float(rng.uniform(-math.pi, math.pi))
        features = _classify(agent, heading, ball, obstacles)
        if not _accept(category, features):
            continue
        return {
            "scenario_id": f"{prefix}-{category}-{index:03d}",
            "category": category,
            "seed": int(seed),
            "agent": {"x": agent[0], "y": agent[1], "orientation_rad": heading},
            "target": {"x": ball[0], "y": ball[1]},
            "obstacles": [
                {"x": o[0], "y": o[1], "orientation_rad": float(rng.uniform(-math.pi, math.pi))}
                for o in obstacles
            ],
            "features": features,
        }
    raise RuntimeError(f"não foi possível gerar cenário {category} com seed {seed}")


def generate_set(prefix: str, seed_base: int, per_category: int) -> list[dict[str, Any]]:
    scenarios = []
    for c_index, category in enumerate(CATEGORIES):
        for index in range(per_category):
            seed = seed_base + c_index * 1000 + index
            scenarios.append(generate_scenario(category, seed, prefix, index))
    return scenarios


def stratified_split(
    scenarios: Iterable[Mapping[str, Any]], validation_per_category: int, seed: int
) -> dict[str, str]:
    """Divisão por cenário (nunca por linha), estratificada por categoria."""

    rng = np.random.default_rng(seed)
    by_category: dict[str, list[str]] = {}
    for scenario in scenarios:
        by_category.setdefault(scenario["category"], []).append(scenario["scenario_id"])
    split: dict[str, str] = {}
    for category in sorted(by_category):
        ids = sorted(by_category[category])
        chosen = set(rng.choice(ids, size=validation_per_category, replace=False).tolist())
        for identifier in ids:
            split[identifier] = "validation" if identifier in chosen else "train"
    return split
