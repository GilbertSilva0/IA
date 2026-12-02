import math

from vsss_ai.config import ControllerConfig
from vsss_ai.controller import OrientationController


def test_equal_heading_commands_equal_positive_wheels():
    command = OrientationController().command(0.4, 0.4)
    assert command.left == command.right
    assert command.left > 0.0


def test_positive_heading_error_makes_right_wheel_faster():
    command = OrientationController().command(0.0, math.pi / 2.0)
    assert command.heading_error > 0.0
    assert command.right > command.left


def test_controller_respects_wheel_limits():
    config = ControllerConfig(max_wheel_speed=7.0, max_turn_component=50.0)
    command = OrientationController(config).command(0.0, math.pi)
    assert -7.0 <= command.left <= 7.0
    assert -7.0 <= command.right <= 7.0


def test_obstacle_speed_scale_reduces_forward_but_not_turn_component():
    controller = OrientationController()
    full = controller.command(0.0, 0.2, speed_scale=1.0)
    slow = controller.command(0.0, 0.2, speed_scale=0.2)
    assert slow.forward_component == pytest.approx(full.forward_component * 0.2)
    assert slow.turn_component == pytest.approx(full.turn_component)


import pytest

