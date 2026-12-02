"""Identidade explicita das variantes comparativas de DDPG."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RewardVariant:
    cli_name: str
    experiment_id: str
    use_uvf_reward: bool
    log_directory: str


BASE_VARIANT = RewardVariant(
    cli_name="base",
    experiment_id="ddpg_without_uvf_reward",
    use_uvf_reward=False,
    log_directory="ddpg_base",
)
UVF_VARIANT = RewardVariant(
    cli_name="uvf",
    experiment_id="ddpg_with_uvf_reward",
    use_uvf_reward=True,
    log_directory="ddpg_uvf",
)
EXPERIMENTAL_VARIANT = RewardVariant(
    cli_name="experimental",
    experiment_id="ddpg_stage16_experimental_navigation_potential_v1",
    use_uvf_reward=False,
    log_directory="stage16_visual_experiment",
)


def reward_variant(name: str) -> RewardVariant:
    for variant in (BASE_VARIANT, UVF_VARIANT, EXPERIMENTAL_VARIANT):
        if name in (variant.cli_name, variant.experiment_id):
            return variant
    raise ValueError(f"variante DDPG desconhecida: {name}")


def checkpoint_variant(training_state: dict) -> RewardVariant:
    """Checkpoints da Etapa 5 sem campo variant sao inequivocamente base."""

    return reward_variant(str(training_state.get("variant", BASE_VARIANT.experiment_id)))
