"""Geometria física de colisão derivada do código-fonte do FIRASim (Etapa 18).

Este módulo é puro: não conversa com o simulador e não altera o ambiente
histórico. Ele descreve a pegada real dos corpos no plano e mede folgas
assinadas (positivas = separados; negativas = interpenetração).

Fontes (third_party/FIRASim):

* chassi: ``PBox`` de lado ``2*Radius`` com ``Radius=0,0375 m``
  (``src/robot.cpp:113``, ``config/Parsian.ini``);
* rodas: ``PCylinder`` de raio ``WheelRadius=0,02 m`` e espessura
  ``WheelThickness=0,005 m``, eixo lateral, centro a
  ``Radius + WheelThickness/2 = 0,040 m`` do centro, em 90° e 270°
  (``src/robot.cpp:26-36``). Em planta, cada roda é o retângulo local
  ``x ∈ [-0,02, 0,02]`` e ``|y| ∈ [0,0375, 0,0425]``: ela se projeta 5 mm
  além da face lateral do chassi;
* paredes: face interna em ``|x| = L/2`` e ``|y| = W/2`` (caixas de espessura
  ``0,025 m`` centradas em ``L/2 + 0,0125``; ``src/sslworld.cpp:164-210``);
* cantos: caixas ``(Goal_Depth + thick) × thick = 0,125 × 0,025`` giradas
  45°, centradas em ``±(L/2 + thick/2 - 0,125/2,8)``,
  ``±(W/2 + thick/2 - 0,125/2,8)`` (``src/sslworld.cpp:240-258``). A face
  interna é a reta ``|x| + |y| = C`` com ``C`` calculado abaixo
  (``1,318049`` m para a Divisão B).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

Point = tuple[float, float]
Polygon = tuple[Point, ...]

SQRT2 = math.sqrt(2.0)


@dataclass(frozen=True)
class RobotBodyGeometry:
    chassis_half_extent_m: float = 0.0375
    wheel_radius_m: float = 0.02
    wheel_thickness_m: float = 0.005
    include_wheels: bool = True

    @property
    def wheel_inner_offset_m(self) -> float:
        return self.chassis_half_extent_m

    @property
    def wheel_outer_offset_m(self) -> float:
        return self.chassis_half_extent_m + self.wheel_thickness_m


@dataclass(frozen=True)
class FieldWallGeometry:
    length_m: float = 1.5
    width_m: float = 1.3
    wall_thickness_m: float = 0.025
    goal_depth_m: float = 0.10
    goal_width_m: float = 0.40
    include_corners: bool = True

    @property
    def corner_line_constant_m(self) -> float:
        """Constante ``C`` da face interna ``|x| + |y| = C`` dos cantos."""

        thick = self.wall_thickness_m
        size = self.goal_depth_m + thick
        pos_x = self.length_m / 2.0 + thick / 2.0
        pos_y = self.width_m / 2.0 + thick / 2.0
        center_x = pos_x - size / 2.8
        center_y = pos_y - size / 2.8
        # Centro da caixa a (cx+cy)/sqrt2 da origem ao longo da normal
        # diagonal; a face interna fica meia espessura mais perto do campo.
        return (center_x + center_y) - (thick / 2.0) * SQRT2


def _rotate(point: Point, cosine: float, sine: float) -> Point:
    return (cosine * point[0] - sine * point[1], sine * point[0] + cosine * point[1])


def robot_footprint(
    x: float, y: float, orientation: float, body: RobotBodyGeometry | None = None
) -> tuple[Polygon, ...]:
    """Polígonos convexos (chassi e, opcionalmente, rodas) no referencial global."""

    body = body or RobotBodyGeometry()
    h = body.chassis_half_extent_m
    local: list[Polygon] = [((h, h), (-h, h), (-h, -h), (h, -h))]
    if body.include_wheels:
        r = body.wheel_radius_m
        inner, outer = body.wheel_inner_offset_m, body.wheel_outer_offset_m
        local.append(((r, inner), (r, outer), (-r, outer), (-r, inner)))
        local.append(((r, -outer), (r, -inner), (-r, -inner), (-r, -outer)))
    cosine, sine = math.cos(orientation), math.sin(orientation)
    return tuple(
        tuple(
            (x + rotated[0], y + rotated[1])
            for rotated in (_rotate(vertex, cosine, sine) for vertex in polygon)
        )
        for polygon in local
    )


def _support(polygons: Iterable[Polygon], normal: Point) -> float:
    return max(normal[0] * vx + normal[1] * vy for polygon in polygons for vx, vy in polygon)


def field_boundary_gaps(
    polygons: Sequence[Polygon], field: FieldWallGeometry | None = None
) -> dict[str, float]:
    """Folga assinada entre a pegada e cada fronteira física do campo.

    Para uma fronteira ``n·p <= c`` (``n`` unitário apontando para fora), a
    folga é ``c - max_v n·v``. Valor ``<= 0`` significa que a pegada alcança a
    face interna.
    """

    field = field or FieldWallGeometry()
    half_l, half_w = field.length_m / 2.0, field.width_m / 2.0
    gaps = {
        "wall_east": half_l - _support(polygons, (1.0, 0.0)),
        "wall_west": half_l - _support(polygons, (-1.0, 0.0)),
        "wall_north": half_w - _support(polygons, (0.0, 1.0)),
        "wall_south": half_w - _support(polygons, (0.0, -1.0)),
    }
    if field.include_corners:
        c = field.corner_line_constant_m / SQRT2
        for name, sx, sy in (
            ("corner_ne", 1.0, 1.0),
            ("corner_nw", -1.0, 1.0),
            ("corner_se", 1.0, -1.0),
            ("corner_sw", -1.0, -1.0),
        ):
            gaps[name] = c - _support(polygons, (sx / SQRT2, sy / SQRT2))
    return gaps


def _axes(polygon: Polygon) -> list[Point]:
    axes = []
    count = len(polygon)
    for index in range(count):
        ax, ay = polygon[index]
        bx, by = polygon[(index + 1) % count]
        ex, ey = bx - ax, by - ay
        length = math.hypot(ex, ey)
        axes.append((-ey / length, ex / length))
    return axes


def convex_separation(first: Polygon, second: Polygon) -> float:
    """Maior folga SAT entre dois polígonos convexos.

    Positiva: separados, com distância real maior ou igual a esse valor.
    Não positiva: há interseção; o módulo é a menor penetração entre eixos.
    """

    best = -math.inf
    for axis in _axes(first) + _axes(second):
        p1 = [axis[0] * x + axis[1] * y for x, y in first]
        p2 = [axis[0] * x + axis[1] * y for x, y in second]
        gap = max(min(p2) - max(p1), min(p1) - max(p2))
        best = max(best, gap)
    return best


def body_separation(first: Sequence[Polygon], second: Sequence[Polygon]) -> float:
    """Folga mínima entre duas pegadas compostas por polígonos convexos."""

    return min(convex_separation(a, b) for a in first for b in second)


def all_finite(values: Iterable[float]) -> bool:
    return all(math.isfinite(value) for value in values)
