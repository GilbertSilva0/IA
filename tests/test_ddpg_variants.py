from vsss_ai.ddpg.variants import (
    BASE_VARIANT,
    UVF_VARIANT,
    checkpoint_variant,
    reward_variant,
)


def test_reward_variants_have_explicit_distinct_identity():
    assert reward_variant("base") is BASE_VARIANT
    assert reward_variant("uvf") is UVF_VARIANT
    assert not BASE_VARIANT.use_uvf_reward
    assert UVF_VARIANT.use_uvf_reward
    assert BASE_VARIANT.experiment_id != UVF_VARIANT.experiment_id


def test_checkpoint_variant_is_backward_compatible_and_preserves_uvf_identity():
    assert checkpoint_variant({}) is BASE_VARIANT
    assert checkpoint_variant({"variant": UVF_VARIANT.experiment_id}) is UVF_VARIANT
