from vsss_ai.firasim_client import UINT32_MASK, is_newer_step, wrap_angle


def test_step_validation_rejects_repeated_and_old_frames():
    assert is_newer_step(11, 10)
    assert not is_newer_step(10, 10)
    assert not is_newer_step(9, 10)


def test_step_validation_handles_uint32_wraparound():
    assert is_newer_step(2, UINT32_MASK - 1)


def test_angle_normalization():
    assert abs(wrap_angle(3.0 * 3.141592653589793) - 3.141592653589793) < 1e-12

