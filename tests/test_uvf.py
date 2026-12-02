import math

import pytest

from vsss_ai.config import UVFConfig
from vsss_ai.uvf import UnivectorField


def test_field_direction_is_unitary_without_obstacles():
    result = UnivectorField().direction((-0.4, 0.2), (0.4, 0.0))
    assert math.hypot(*result.direction) == pytest.approx(1.0)
    assert result.gaussian_weight == 0.0


def test_near_obstacle_changes_field_toward_repulsion():
    field = UnivectorField(UVFConfig(obstacle_min_distance_m=0.18, obstacle_sigma_m=0.12))
    free = field.direction((-0.4, 0.0), (0.4, 0.0)).direction
    blocked = field.direction((-0.4, 0.0), (0.4, 0.0), [(-0.25, 0.03)])
    assert blocked.gaussian_weight == 1.0
    assert blocked.direction != pytest.approx(free)
    away = (-0.4 + 0.25, -0.03)
    dot_away = blocked.direction[0] * away[0] + blocked.direction[1] * away[1]
    assert dot_away > 0.0


def test_obstacle_influence_decays_numerically_with_distance():
    field = UnivectorField()
    near = field.direction((0.0, 0.0), (0.6, 0.0), [(0.2, 0.1)])
    far = field.direction((0.0, 0.0), (0.6, 0.0), [(0.7, 0.5)])
    assert near.gaussian_weight > far.gaussian_weight
    assert math.hypot(*near.direction) == pytest.approx(1.0)
    assert math.hypot(*far.direction) == pytest.approx(1.0)


def test_article_hyperbolic_spiral_example_is_approximately_156_32_degrees():
    """Artigo original, p. 2, seção III-C; parâmetros expressos em metros."""

    config = UVFConfig(spiral_radius_m=0.0537, spiral_smoothing_m=0.0415)
    field = UnivectorField(config)
    angle = field.hyperbolic_spiral_angle((0.08, 0.06), clockwise=True)
    assert math.degrees(angle) == pytest.approx(156.32, abs=0.03)


def test_multiple_obstacles_use_nearest_center_as_specified_by_baseline():
    field = UnivectorField()
    result = field.direction(
        (0.0, 0.0),
        (0.6, 0.0),
        [(0.5, 0.4), (0.20, -0.03), (-0.5, 0.0)],
    )
    assert result.closest_obstacle_index == 1
    assert result.closest_obstacle_distance == pytest.approx(math.hypot(0.20, 0.03))


def test_virtual_obstacle_shifts_against_stationary_robot_relative_velocity():
    field = UnivectorField()
    virtual, shift = field.virtual_obstacle(
        robot=(0.0, 0.0),
        robot_velocity=(0.4, 0.0),
        obstacle=(0.5, 0.0),
        obstacle_velocity=(0.0, 0.0),
    )
    assert shift == pytest.approx((-0.048, 0.0))
    assert virtual == pytest.approx((0.452, 0.0))


def test_virtual_obstacle_shift_is_capped_by_real_distance():
    field = UnivectorField(UVFConfig(obstacle_shift_gain_s=1.0))
    virtual, shift = field.virtual_obstacle(
        robot=(0.0, 0.0),
        robot_velocity=(10.0, 0.0),
        obstacle=(0.2, 0.0),
        obstacle_velocity=(0.0, 0.0),
    )
    assert math.hypot(*shift) == pytest.approx(0.2)
    assert virtual == pytest.approx((0.0, 0.0))


def test_tangential_extension_keeps_repulsion_and_forward_component():
    field = UnivectorField()
    direction = field.avoidance_direction(
        robot=(0.0, 0.0),
        virtual_obstacle=(0.2, 0.05),
        move_direction=(1.0, 0.0),
    )
    away = (-0.2, -0.05)
    assert direction[0] > 0.0  # contorna em vez de apenas recuar
    assert direction[0] * away[0] + direction[1] * away[1] > 0.0
    assert math.hypot(*direction) == pytest.approx(1.0)

