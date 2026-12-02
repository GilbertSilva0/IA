import math

import numpy as np
import pytest

from vsss_ai.policy import UVFPolicy


def test_uvf_policy_returns_same_angular_action_contract_as_ddpg():
    observation = np.zeros(16, dtype=np.float32)
    observation[8:10] = (-0.8, 0.6)
    action = UVFPolicy().predict(observation)
    assert action.shape == (1,)
    assert action.dtype == np.float32
    assert float(action[0]) == pytest.approx(math.atan2(0.6, -0.8))
    assert -math.pi <= float(action[0]) <= math.pi


def test_uvf_policy_rejects_degenerate_direction():
    with pytest.raises(ValueError, match="degenerada"):
        UVFPolicy().predict(np.zeros(16, dtype=np.float32))
