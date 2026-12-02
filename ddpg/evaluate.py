#!/usr/bin/env python3
"""Avalia um checkpoint DDPG, sem ruido, no FIRASim real."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from vsss_ai.config import (
    COLLISION_MODEL_V2_PHYSICAL,
    COLLISION_MODELS,
    EnvironmentConfig,
    reward_config_from_checkpoint,
)
from vsss_ai.environment_identity import (
    VALIDATED_V2_TOLERANCE_M,
    EnvironmentCompatibilityError,
    check_evaluation_compatibility,
    checkpoint_environment_identity,
    code_version,
    environment_overrides_from_identity,
)
from vsss_ai.ddpg.checkpoint import load_agent_for_evaluation, runtime_versions
from vsss_ai.ddpg.evaluation import aggregate_episodes, evaluate_scenarios, file_sha256
from vsss_ai.ddpg.variants import checkpoint_variant, reward_variant
from vsss_ai.diagnostics.collector import (
    DiagnosticCollector,
    DiagnosticIdentity,
    file_sha256 as diagnostic_file_sha256,
)
from vsss_ai.diagnostics.config import load_diagnostics_config
from vsss_ai.env import VSSSNavigationEnv
from vsss_ai.experimental_reward import (
    ExperimentalRewardConfig,
    ExperimentalRewardWrapper,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCENARIOS = ROOT / "configs" / "evaluation_scenarios_v1.json"


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--variant",
        choices=("auto", "base", "uvf", "experimental"),
        default="auto",
    )
    parser.add_argument("--scenarios", type=Path, default=DEFAULT_SCENARIOS)
    parser.add_argument("--output-prefix", type=Path)
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--diagnostics-config",
        type=Path,
        help="coleta determinística opt-in em diretório exclusivo",
    )
    parser.add_argument(
        "--collision-model",
        choices=("checkpoint", *COLLISION_MODELS),
        default="checkpoint",
        help="padrão: a regra de colisão registrada no checkpoint (legado = v1_legacy)",
    )
    parser.add_argument(
        "--allow-cross-environment",
        action="store_true",
        help="autoriza avaliar em regra de colisão diferente da do treino; marcado na saída",
    )
    args = parser.parse_args()
    if args.max_steps != 600:
        raise SystemExit("avaliação congelada exige --max-steps 600")

    document = json.loads(args.scenarios.read_text(encoding="utf-8"))
    scenarios = document["scenarios"]
    agent, training_state, checkpoint_payload = load_agent_for_evaluation(
        args.checkpoint, device=args.device
    )
    stored_variant = checkpoint_variant(training_state)
    variant = stored_variant if args.variant == "auto" else reward_variant(args.variant)
    if variant != stored_variant:
        raise SystemExit("--variant diverge da variante registrada no checkpoint")
    checkpoint_reward = reward_config_from_checkpoint(
        training_state, use_uvf_reward=variant.use_uvf_reward
    )
    # Etapa 19A: o ambiente de avaliação reproduz a regra de colisão do
    # checkpoint (legado sem metadados = v1_legacy); outra regra só com
    # autorização explícita e marcação de avaliação cruzada.
    try:
        checkpoint_identity = checkpoint_environment_identity(training_state)
    except EnvironmentCompatibilityError as error:
        raise SystemExit(str(error)) from error
    if args.collision_model == "checkpoint":
        collision_overrides = environment_overrides_from_identity(checkpoint_identity)
    elif args.collision_model == COLLISION_MODEL_V2_PHYSICAL:
        collision_overrides = {
            "collision_model": COLLISION_MODEL_V2_PHYSICAL,
            "collision_contact_tolerance_m": VALIDATED_V2_TOLERANCE_M,
        }
    else:
        collision_overrides = {"collision_model": args.collision_model}
    config = EnvironmentConfig(
        use_uvf_reward=variant.use_uvf_reward,
        max_steps=args.max_steps,
        reward=checkpoint_reward,
        **collision_overrides,
    )
    try:
        compatibility = check_evaluation_compatibility(
            checkpoint_identity,
            config,
            allow_cross_environment=args.allow_cross_environment,
        )
    except EnvironmentCompatibilityError as error:
        raise SystemExit(str(error)) from error
    if compatibility["cross_environment_evaluation"]:
        print(
            "AVISO: avaliação cruzada autorizada — checkpoint treinado em "
            f"{checkpoint_identity['collision_model']}, avaliado em {config.collision_model}",
            flush=True,
        )
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = args.output_prefix or (
        ROOT / "logs" / variant.log_directory / f"evaluation_{stamp}"
    )
    prefix.parent.mkdir(parents=True, exist_ok=True)
    summary_path = Path(f"{prefix}.json")
    trajectory_path = Path(f"{prefix}.csv")
    if summary_path.exists() or trajectory_path.exists():
        raise SystemExit(f"saída já existe: {prefix}")

    diagnostics: DiagnosticCollector | None = None
    if args.diagnostics_config is not None:
        diagnostics_config = load_diagnostics_config(args.diagnostics_config)
        if diagnostics_config.enabled:
            if (
                diagnostics_config.collection_policy
                != "same_checkpoint_deterministic_actor"
            ):
                raise SystemExit(
                    "avaliação exige collection_policy="
                    "'same_checkpoint_deterministic_actor'"
                )
            experiment_profile = training_state.get("experiment_profile")
            checkpoint_protocol = training_state.get("protocol_id")
            if checkpoint_protocol is None and isinstance(experiment_profile, dict):
                checkpoint_protocol = experiment_profile.get("profile_id")
            checkpoint_protocol = str(checkpoint_protocol or "unknown")
            if diagnostics_config.protocol_id != checkpoint_protocol:
                raise SystemExit(
                    "protocol_id diagnóstico diverge do checkpoint"
                )
            transaction = checkpoint_payload.get("transaction", {})
            diagnostics = DiagnosticCollector(
                diagnostics_config,
                DiagnosticIdentity(
                    run_id=str(training_state.get("run_id", prefix.name)),
                    protocol_id=checkpoint_protocol,
                    variant=variant.experiment_id,
                    training_seed=int(training_state["seed"]),
                    collection_policy=diagnostics_config.collection_policy,
                    checkpoint_id=str(
                        transaction.get("checkpoint_id") or args.checkpoint.resolve()
                    ),
                    checkpoint_sha256=diagnostic_file_sha256(
                        args.checkpoint.resolve()
                    ),
                    checkpoint_completed_episodes=int(
                        training_state.get(
                            "completed_episodes", training_state.get("next_episode", 0)
                        )
                    ),
                    source_hashes={
                        "diagnostics_config": diagnostic_file_sha256(
                            args.diagnostics_config.resolve()
                        ),
                        "scenario_file": diagnostic_file_sha256(
                            args.scenarios.resolve()
                        ),
                    },
                ),
                environment={
                    **compatibility["evaluation_environment"],
                    "cross_environment_evaluation": compatibility[
                        "cross_environment_evaluation"
                    ],
                    "checkpoint_collision_model": checkpoint_identity["collision_model"],
                },
            )

    base_env = VSSSNavigationEnv(config=config)
    experimental_values = training_state.get("experimental_reward_config")
    if variant.cli_name == "experimental":
        if not isinstance(experimental_values, dict):
            raise SystemExit("checkpoint experimental não contém configuração do reward")
        env = ExperimentalRewardWrapper(
            base_env, ExperimentalRewardConfig.from_mapping(experimental_values)
        )
    else:
        if experimental_values is not None:
            raise SystemExit("checkpoint não experimental contém reward experimental")
        env = base_env
    started = datetime.now(timezone.utc)
    try:
        episodes, rows = evaluate_scenarios(
            env,
            agent,
            scenarios,
            max_steps=args.max_steps,
            diagnostics=diagnostics,
        )
        client_stats = env.client.stats
    finally:
        if diagnostics is not None:
            diagnostics.close()
        env.close()
    report = {
        "schema_version": 1,
        "variant": variant.experiment_id,
        "evaluation_noise": 0.0,
        "started_utc": started.isoformat(),
        "checkpoint": str(args.checkpoint),
        "checkpoint_training_state": training_state,
        "checkpoint_versions": checkpoint_payload["versions"],
        "runtime_versions": runtime_versions(),
        "scenario_file": str(args.scenarios),
        "scenario_sha256": file_sha256(args.scenarios),
        "max_steps": args.max_steps,
        "use_uvf_reward": variant.use_uvf_reward,
        "reward_config": asdict(config.reward),
        "experimental_reward_config": experimental_values,
        "collision_model": config.collision_model,
        "cross_environment_evaluation": compatibility["cross_environment_evaluation"],
        "environment_compatibility": compatibility,
        "evaluation_code_version": code_version(ROOT),
        "episodes": episodes,
        "aggregate": aggregate_episodes(episodes),
        "client_stats": {
            "valid_frames": client_stats.valid_frames,
            "invalid_datagrams": client_stats.invalid_datagrams,
            "stale_or_repeated_frames": client_stats.stale_or_repeated_frames,
        },
        "trajectory_csv": str(trajectory_path),
    }
    summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    rows = [
        {
            **row,
            "collision_model": config.collision_model,
            "cross_environment_evaluation": compatibility["cross_environment_evaluation"],
        }
        for row in rows
    ]
    write_csv(trajectory_path, rows)
    print(json.dumps(report["aggregate"], indent=2), flush=True)
    print(f"summary: {summary_path}", flush=True)
    print(f"trajectory: {trajectory_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
