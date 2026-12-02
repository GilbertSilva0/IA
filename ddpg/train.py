#!/usr/bin/env python3
"""Treina DDPG base ou DDPG+UVF no mesmo pipeline do FIRASim real."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from vsss_ai.config import (
    EnvironmentConfig,
    RewardConfig,
    reward_config_from_checkpoint,
)
from vsss_ai.ddpg.agent import DDPGAgent
from vsss_ai.ddpg.checkpoint import (
    build_from_checkpoint,
    discover_latest_valid_checkpoint,
    runtime_versions,
    save_checkpoint,
)
from vsss_ai.ddpg.config import DDPGConfig
from vsss_ai.ddpg.evaluation import aggregate_episodes, evaluate_scenarios
from vsss_ai.ddpg.initialization import (
    GuardConfig,
    InitializationError,
    TrainingGuard,
    apply_actor_initialization,
    apply_critic_initialization,
    apply_replay_initialization,
    ddpg_config_signature,
    reward_identity,
)
from vsss_ai.ddpg.stage22_probe import PROBE_FIELDS, probe_agent
from vsss_ai.ddpg.td3 import (
    AlgorithmConfig,
    AlgorithmConfigError,
    TD3Agent,
    apply_twin_critic_initialization,
    load_demonstrations_for_algorithm,
    make_agent,
)
from vsss_ai.ddpg.replay_buffer import ReplayBuffer
from vsss_ai.ddpg.run_control import (
    STOP_REQUEST_NAME,
    acknowledge_safe_stop,
    write_runtime_status,
)
from vsss_ai.ddpg.seeding import seed_everything
from vsss_ai.ddpg.training import EpisodeResult, train_episode
from vsss_ai.ddpg.variants import (
    RewardVariant,
    checkpoint_variant,
    reward_variant,
)
from vsss_ai.env import VSSSNavigationEnv
from vsss_ai.environment_identity import (
    checkpoint_environment_identity,
    code_version,
    environment_identity,
    environment_overrides_from_identity,
)
from vsss_ai.experimental_reward import (
    ExperimentalRewardConfig,
    ExperimentalRewardWrapper,
)
from vsss_ai.experiment_config import load_experiment_profile
from vsss_ai.diagnostics.collector import (
    DiagnosticCollector,
    DiagnosticIdentity,
    file_sha256 as diagnostic_file_sha256,
)
from vsss_ai.diagnostics.config import load_diagnostics_config


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCENARIOS = ROOT / "configs" / "evaluation_scenarios_v1.json"
PILOT_EPISODE_LIMIT = 20


def _write_csv(path: Path, results: list[EpisodeResult]) -> None:
    if not results:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(asdict(results[0])))
        writer.writeheader()
        writer.writerows(asdict(item) for item in results)


def _write_summary(
    path: Path,
    *,
    run_id: str,
    seed: int,
    results: list[EpisodeResult],
    agent: DDPGAgent,
    replay: ReplayBuffer,
    started_utc: str,
    status: str,
    evaluations: list[dict[str, Any]],
    variant: RewardVariant,
    environment_config: EnvironmentConfig,
    recovery_events: list[dict[str, Any]] | None = None,
    error: str | None = None,
    scientific_metadata: dict[str, Any] | None = None,
) -> None:
    successes = sum(item.success for item in results)
    collisions = sum(item.collision for item in results)
    walls = sum(item.wall_collision for item in results)
    timeouts = sum(item.termination_reason == "time_limit" for item in results)
    document: dict[str, Any] = {
        "schema_version": 1,
        "variant": variant.experiment_id,
        "run_id": run_id,
        "status": status,
        "started_utc": started_utc,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "training_scenario_namespace": "random_training",
        "frozen_evaluation_scenarios_used_for_training": False,
        "use_uvf_reward": variant.use_uvf_reward,
        "reward_config": asdict(environment_config.reward),
        "ddpg_config": asdict(agent.config),
        "runtime_versions": runtime_versions(),
        "episodes": [asdict(item) for item in results],
        "aggregate": {
            "episodes": len(results),
            "successes": successes,
            "success_rate": successes / len(results) if results else 0.0,
            "obstacle_collisions": collisions,
            "wall_collisions": walls,
            "timeouts": timeouts,
            "base_reward_total": sum(item.base_reward_total for item in results),
            "uvf_reward_total": sum(item.uvf_reward_total for item in results),
            "numerical_anomalies": sum(item.numerical_anomalies for item in results),
            "environment_steps": agent.environment_steps,
            "update_steps": agent.update_steps,
            "replay_size": len(replay),
        },
        "periodic_evaluations": evaluations,
        "recovery_events": recovery_events or [],
        "error": error,
    }
    if scientific_metadata is not None:
        document.update(scientific_metadata)
    path.write_text(json.dumps(document, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=PILOT_EPISODE_LIMIT)
    parser.add_argument(
        "--variant", choices=("base", "uvf", "experimental"), default="base"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run-id")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--checkpoint-every", type=int, default=5)
    parser.add_argument("--evaluation-frequency", type=int, default=0)
    parser.add_argument("--evaluation-scenarios", type=Path, default=DEFAULT_SCENARIOS)
    resume_group = parser.add_mutually_exclusive_group()
    resume_group.add_argument("--resume", type=Path)
    resume_group.add_argument(
        "--recover",
        type=Path,
        help="diretório da execução; seleciona o último checkpoint íntegro de fronteira",
    )
    parser.add_argument(
        "--allow-legacy-resume",
        action="store_true",
        help="compatibilidade explícita; checkpoints legados não provam escrita atômica",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--experiment-config",
        type=Path,
        help=(
            "perfil JSON estrito; quando presente, parâmetros científicos e de "
            "execução vêm do arquivo"
        ),
    )
    parser.add_argument(
        "--stop-file",
        type=Path,
        help="marcador de parada segura; padrão RUN_DIRECTORY/STOP_REQUESTED",
    )
    parser.add_argument("--allow-long-training", action="store_true")
    parser.add_argument(
        "--diagnostics-config",
        type=Path,
        help="perfil opt-in separado; não altera parâmetros científicos",
    )
    # Etapa 20A.3: inicialização verificada e guarda (opt-in; ausentes = histórico).
    parser.add_argument("--init-actor", type=Path, help="Actor supervisionado (Etapa 19B) com manifesto SHA-256")
    parser.add_argument("--init-critic", type=Path, help="Critic aquecido por tools/stage20b_prepare_initialization.py")
    parser.add_argument("--init-replay", type=Path, help="replay .npz da mesma ferramenta, com a recompensa da variante")
    parser.add_argument("--guard-config", type=Path, help="limites de interrupção segura (JSON)")
    parser.add_argument("--evaluate-initial", action="store_true",
                        help="avaliação determinística antes de qualquer atualização do Actor")
    # Etapa 22: sonda somente leitura (opt-in; não altera o treino).
    parser.add_argument("--stage22-probe", type=Path,
                        help="protocolo da Etapa 22; grava stage22_probe.csv por episódio")
    args = parser.parse_args()
    recovery_events: list[dict[str, Any]] = []
    if args.recover:
        checkpoint_dir = (
            args.recover if args.recover.name == "checkpoints" else args.recover / "checkpoints"
        )
        recovered_path, rejected = discover_latest_valid_checkpoint(
            checkpoint_dir, device=args.device
        )
        args.resume = recovered_path
        recovery_events.append(
            {
                "selected_checkpoint": str(recovered_path),
                "rejected_candidates": rejected,
                "recovery_utc": datetime.now(timezone.utc).isoformat(),
            }
        )
    experiment_profile = None
    if args.experiment_config is not None:
        if args.resume is not None:
            raise SystemExit(
                "--experiment-config não pode ser combinado com retomada; "
                "a retomada usa a configuração persistida no checkpoint"
            )
        experiment_profile = load_experiment_profile(args.experiment_config)
        if not experiment_profile.execution.execution_authorized:
            raise SystemExit(
                "perfil validado, mas execution.execution_authorized=false"
            )
        args.variant = experiment_profile.execution.variant
        args.seed = experiment_profile.execution.seed
        args.episodes = experiment_profile.execution.episodes
        args.checkpoint_every = experiment_profile.execution.checkpoint_every
        args.evaluation_frequency = experiment_profile.execution.evaluation_frequency

    variant = reward_variant(args.variant)
    if args.episodes <= 0:
        raise SystemExit("--episodes deve ser positivo")
    if args.episodes > PILOT_EPISODE_LIMIT and not args.allow_long_training:
        raise SystemExit(
            "Etapas 5/6 limitam o piloto a 20 episodios; use --allow-long-training "
            "somente na etapa definitiva autorizada"
        )
    if args.checkpoint_every <= 0 or args.evaluation_frequency < 0:
        raise SystemExit("frequencias invalidas")
    evaluation_scenarios = None
    if args.evaluation_frequency:
        evaluation_scenarios = json.loads(
            args.evaluation_scenarios.read_text(encoding="utf-8")
        )["scenarios"]

    if args.evaluate_initial and evaluation_scenarios is None:
        raise SystemExit("--evaluate-initial exige --evaluation-frequency > 0")
    torch.set_num_threads(int(os.environ.get("VSSS_TORCH_THREADS", "1")))
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = args.run_id or f"ddpg_{variant.cli_name}_pilot_seed{args.seed}_{stamp}"
    if args.resume:
        output_dir = args.output_dir or args.resume.resolve().parent.parent
    else:
        output_dir = args.output_dir or ROOT / "logs" / variant.log_directory / run_id
    output_dir.mkdir(parents=True, exist_ok=args.resume is not None)
    csv_path = output_dir / "episodes.csv"
    summary_path = output_dir / "summary.json"
    stop_file = args.stop_file.resolve() if args.stop_file else output_dir / STOP_REQUEST_NAME
    if not args.resume and (csv_path.exists() or summary_path.exists()):
        raise SystemExit(f"run ja existe: {output_dir}")
    if experiment_profile is not None:
        (output_dir / "experiment_profile.snapshot.json").write_text(
            json.dumps(experiment_profile.normalized(), indent=2),
            encoding="utf-8",
        )

    started_utc = datetime.now(timezone.utc).isoformat()
    if args.resume:
        agent, replay, training_state, checkpoint_payload = build_from_checkpoint(
            args.resume,
            device=args.device,
            restore_rng=True,
            require_integrity=not args.allow_legacy_resume,
            require_episode_boundary=not args.allow_legacy_resume,
        )
        if int(training_state["seed"]) != args.seed:
            raise SystemExit("seed do checkpoint difere de --seed")
        checkpoint_run_id = str(training_state["run_id"])
        stored_variant = checkpoint_variant(training_state)
        if stored_variant != variant:
            raise SystemExit("variante do checkpoint difere de --variant")
        run_reward_config = reward_config_from_checkpoint(
            training_state, use_uvf_reward=variant.use_uvf_reward
        )
        if args.run_id is not None and args.run_id != checkpoint_run_id:
            raise SystemExit("--run-id difere do identificador do checkpoint")
        run_id = checkpoint_run_id
        start_episode = int(training_state["next_episode"])
        snapshot_results = training_state.get("episode_results")
        if snapshot_results is not None:
            results = [EpisodeResult(**item) for item in snapshot_results]
            evaluations = list(training_state.get("periodic_evaluations", []))
            started_utc = str(training_state.get("started_utc", started_utc))
            if summary_path.exists():
                existing = json.loads(summary_path.read_text(encoding="utf-8"))
                if len(existing.get("episodes", [])) != len(results):
                    archive = output_dir / "recovery_archive" / datetime.now().strftime(
                        "%Y%m%d_%H%M%S"
                    )
                    archive.mkdir(parents=True, exist_ok=False)
                    for source in (summary_path, csv_path):
                        if source.exists():
                            shutil.copy2(source, archive / source.name)
                    recovery_events.append(
                        {
                            "rolled_back_logged_episodes": len(existing.get("episodes", [])),
                            "restored_checkpoint_episodes": len(results),
                            "archived_logs": str(archive),
                        }
                    )
            _write_csv(csv_path, results)
        elif csv_path.exists():
            existing = json.loads(summary_path.read_text(encoding="utf-8"))
            results = [EpisodeResult(**item) for item in existing["episodes"]]
            evaluations = list(existing.get("periodic_evaluations", []))
            started_utc = str(existing["started_utc"])
        else:
            results = []
            evaluations = []
        if len(results) != start_episode:
            raise SystemExit(
                "logs e checkpoint divergem: a retomada fiel exige que o "
                "numero de episodios registrados coincida com next_episode"
            )
    else:
        seed_everything(args.seed)
        config = experiment_profile.ddpg if experiment_profile else DDPGConfig()
        # Sem bloco ``algorithm`` (ou name == "ddpg"): DDPGAgent histórico.
        try:
            agent = make_agent(
                config, experiment_profile.algorithm if experiment_profile else None,
                seed=args.seed, device=args.device, root=ROOT,
            )
        except AlgorithmConfigError as error:
            raise SystemExit(f"algoritmo recusado: {error}") from error
        replay = ReplayBuffer(
            config.state_dim,
            config.action_dim,
            config.replay_capacity,
            seed=args.seed + 1,
        )
        start_episode = 0
        results: list[EpisodeResult] = []
        evaluations: list[dict[str, Any]] = []
        run_reward_config = (
            experiment_profile.reward if experiment_profile else RewardConfig()
        )

    if args.episodes <= start_episode:
        raise SystemExit("--episodes deve superar o proximo episodio do checkpoint")
    # Etapa 19A: a regra de colisão vem do perfil (execução nova) ou do
    # checkpoint (retomada). Checkpoints legados sem metadados são v1_legacy
    # por definição; uma retomada nunca troca o ambiente silenciosamente.
    inherited_environment_identity = (
        checkpoint_environment_identity(training_state) if args.resume else None
    )
    if experiment_profile is not None:
        env_config = experiment_profile.environment_config()
        experimental_reward_config = experiment_profile.experimental_reward
    else:
        stored_environment = (
            training_state.get("environment_runtime", {}) if args.resume else {}
        )
        collision_overrides = (
            environment_overrides_from_identity(inherited_environment_identity)
            if inherited_environment_identity is not None
            else {}
        )
        env_config = EnvironmentConfig(
            use_uvf_reward=variant.use_uvf_reward,
            max_steps=agent.config.max_episode_steps,
            control_interval_s=float(
                stored_environment.get(
                    "control_interval_s", EnvironmentConfig().control_interval_s
                )
            ),
            reward=run_reward_config,
            **collision_overrides,
        )
        stored_experimental = (
            training_state.get("experimental_reward_config") if args.resume else None
        )
        experimental_reward_config = (
            ExperimentalRewardConfig.from_mapping(stored_experimental)
            if stored_experimental is not None
            else None
        )
    run_environment_identity = environment_identity(env_config)
    run_code_version = code_version(ROOT)
    run_protocol_id = (
        experiment_profile.profile_id
        if experiment_profile is not None
        else (
            training_state.get("protocol_id")
            or (training_state.get("experiment_profile") or {}).get("profile_id")
            if args.resume
            else None
        )
    )
    run_profile_sha256 = (
        experiment_profile.normalized()["source_sha256"]
        if experiment_profile is not None
        else (training_state.get("experiment_profile_sha256") if args.resume else None)
    )
    scientific_metadata = {
        "protocol_id": run_protocol_id,
        "experiment_profile_sha256": run_profile_sha256,
        "environment_identity": run_environment_identity,
        "inherited_checkpoint_environment_identity": inherited_environment_identity,
        "code_version": run_code_version,
    }
    if variant.cli_name == "experimental" and experimental_reward_config is None:
        raise SystemExit(
            "variante experimental exige perfil ou checkpoint com reward experimental"
        )
    if variant.cli_name != "experimental" and experimental_reward_config is not None:
        raise SystemExit("reward experimental diverge da variante selecionada")
    write_runtime_status(
        output_dir,
        status="running",
        pid=os.getpid(),
        run_id=run_id,
        variant=variant.experiment_id,
        seed=args.seed,
        target_episodes=args.episodes,
        stop_file=str(stop_file),
    )

    diagnostics: DiagnosticCollector | None = None
    if args.diagnostics_config is not None:
        diagnostics_config = load_diagnostics_config(args.diagnostics_config)
        if diagnostics_config.enabled:
            if diagnostics_config.collection_policy != "training_behavior_policy":
                raise SystemExit(
                    "treino exige diagnostics.collection_policy="
                    "'training_behavior_policy'"
                )
            expected_protocol = (
                experiment_profile.profile_id
                if experiment_profile is not None
                else diagnostics_config.protocol_id
            )
            if diagnostics_config.protocol_id != expected_protocol:
                raise SystemExit(
                    "protocol_id diagnóstico diverge do perfil experimental"
                )
            source_hashes = {
                "diagnostics_config": diagnostic_file_sha256(
                    args.diagnostics_config.resolve()
                )
            }
            if args.experiment_config is not None:
                source_hashes["experiment_config"] = diagnostic_file_sha256(
                    args.experiment_config.resolve()
                )
            checkpoint_hash = (
                diagnostic_file_sha256(args.resume.resolve()) if args.resume else None
            )
            diagnostics = DiagnosticCollector(
                diagnostics_config,
                DiagnosticIdentity(
                    run_id=run_id,
                    protocol_id=diagnostics_config.protocol_id,
                    variant=variant.experiment_id,
                    training_seed=args.seed,
                    collection_policy=diagnostics_config.collection_policy,
                    checkpoint_id=(
                        str(args.resume.resolve()) if args.resume else "live-training-policy"
                    ),
                    checkpoint_sha256=checkpoint_hash,
                    checkpoint_completed_episodes=(start_episode if args.resume else 0),
                    source_hashes=source_hashes,
                ),
                environment=run_environment_identity,
            )

    initialization = training_state.get("initialization") if args.resume else None
    if any(item is not None for item in (args.init_actor, args.init_critic, args.init_replay)):
        if args.resume:
            raise SystemExit("--init-* não pode ser combinado com retomada; o checkpoint já contém o estado")
        if args.init_critic is not None and args.init_actor is None:
            raise SystemExit("--init-critic exige --init-actor")
        try:
            initialization = {}
            if args.init_actor is not None:
                initialization["actor"] = apply_actor_initialization(agent, args.init_actor.resolve())
            if args.init_critic is not None and isinstance(agent, TD3Agent):
                initialization["critic"] = apply_twin_critic_initialization(
                    agent, args.init_critic.resolve(),
                    reward_identity_value=reward_identity(env_config),
                    actor_fingerprint=initialization["actor"]["actor_fingerprint"],
                    ddpg_signature=ddpg_config_signature(agent.config),
                )
            elif args.init_critic is not None:
                initialization["critic"] = apply_critic_initialization(
                    agent, args.init_critic.resolve(), env_config=env_config,
                    actor_fingerprint=initialization["actor"]["actor_fingerprint"],
                )
            if args.init_replay is not None:
                initialization["replay"] = apply_replay_initialization(
                    replay, args.init_replay.resolve(), env_config=env_config
                )
        except (InitializationError, AlgorithmConfigError) as error:
            raise SystemExit(f"inicialização recusada: {error}") from error
    guard: TrainingGuard | None = None
    if args.guard_config is not None:
        if args.resume:
            raise SystemExit("na retomada a guarda é restaurada do checkpoint; não informe --guard-config")
        guard = TrainingGuard(GuardConfig.from_path(args.guard_config), baseline_contact_rate=None)
    elif args.resume and training_state.get("guard"):
        stored_guard = training_state["guard"]
        guard = TrainingGuard(GuardConfig(**stored_guard["config"]),
                              baseline_contact_rate=stored_guard["baseline_contact_rate"], state=stored_guard)
    scientific_metadata["initialization"] = initialization
    scientific_metadata["guard"] = guard.state() if guard is not None else None
    if isinstance(agent, TD3Agent):
        scientific_metadata["algorithm"] = asdict(agent.algorithm)

    # Etapa 22: sonda por episódio (somente leitura). Na retomada vem do checkpoint.
    probe_protocol_path = args.stage22_probe.resolve() if args.stage22_probe else None
    if args.resume and training_state.get("stage22_probe"):
        if args.stage22_probe is not None:
            raise SystemExit("na retomada a sonda vem do checkpoint; não informe --stage22-probe")
        probe_protocol_path = Path(training_state["stage22_probe"]["protocol"])
    probe_setup: dict[str, Any] | None = None
    probe_rows: list[dict[str, Any]] = []
    probe_csv = output_dir / "stage22_probe.csv"
    if probe_protocol_path is not None:
        from vsss_ai.imitation.behavior_cloning import load_supervised_actor

        probe_protocol = json.loads(probe_protocol_path.read_text(encoding="utf-8"))
        reference_actor, _contract, _ = load_supervised_actor(
            ROOT / probe_protocol["actor"]["checkpoint"], expected_contract="observation_16_uvf")
        reference_actor.eval()
        reference_actor.requires_grad_(False)
        probe_algorithm = AlgorithmConfig(
            name="td3_bc_online",
            demonstration_sources=tuple(probe_protocol["demonstrations"]["sources"]),
            demonstration_sha256=tuple(probe_protocol["demonstrations"]["sha256"]),
        )
        probe_setup = {
            "protocol": str(probe_protocol_path),
            "seed": int(probe_protocol["seeds"]["probe"]),
            "reference_actor": reference_actor,
            "demonstrations": load_demonstrations_for_algorithm(probe_algorithm, ROOT),
        }
        if args.resume and probe_csv.exists():
            with probe_csv.open(newline="", encoding="utf-8") as stream:
                probe_rows = [row for row in csv.DictReader(stream) if int(row["episode"]) < start_episode]

    def current_training_state(
        *, interrupted: bool = False, safe_stop_requested: bool = False
    ) -> dict[str, Any]:
        state: dict[str, Any] = {
            "run_id": run_id,
            "seed": args.seed,
            "completed_episodes": len(results),
            "next_episode": len(results),
            "total_environment_steps": agent.environment_steps,
            "total_update_steps": agent.update_steps,
            "variant": variant.experiment_id,
            "use_uvf_reward": variant.use_uvf_reward,
            "reward_config": asdict(env_config.reward),
            "experimental_reward_config": (
                asdict(experimental_reward_config)
                if experimental_reward_config is not None
                else None
            ),
            "environment_runtime": {
                "max_steps": env_config.max_steps,
                "control_interval_s": env_config.control_interval_s,
                "observation_normalization": "none",
                "collision_model": env_config.collision_model,
                "collision_contact_tolerance_m": run_environment_identity[
                    "collision_contact_tolerance_m"
                ],
            },
            "environment_identity": run_environment_identity,
            "inherited_checkpoint_environment_identity": inherited_environment_identity,
            "protocol_id": run_protocol_id,
            "experiment_profile_sha256": run_profile_sha256,
            "code_version": run_code_version,
            "started_utc": started_utc,
            "episode_results": [asdict(item) for item in results],
            "periodic_evaluations": evaluations,
        }
        if initialization is not None:
            state["initialization"] = initialization
        if guard is not None:
            state["guard"] = guard.state()
        if probe_setup is not None:
            state["stage22_probe"] = {"protocol": probe_setup["protocol"]}
        if experiment_profile is not None:
            state["experiment_profile"] = experiment_profile.normalized()
        if interrupted:
            state["interrupted"] = True
        if safe_stop_requested:
            state["safe_stop_requested"] = True
        return state

    if not args.resume:
        initial_state = current_training_state()
        save_checkpoint(
            output_dir / "checkpoints" / "episode_0000.pt",
            agent,
            replay,
            initial_state,
            include_replay=True,
            episode_boundary=True,
        )
    base_env = VSSSNavigationEnv(config=env_config)
    env = (
        ExperimentalRewardWrapper(base_env, experimental_reward_config)
        if experimental_reward_config is not None
        else base_env
    )

    def stop_safely() -> None:
        completed = len(results)
        state = current_training_state(safe_stop_requested=True)
        checkpoint = (
            output_dir / "checkpoints" / f"safe_stop_episode_{completed:04d}.pt"
        )
        save_checkpoint(
            checkpoint,
            agent,
            replay,
            state,
            include_replay=True,
            episode_boundary=True,
        )
        _write_csv(csv_path, results)
        _write_summary(
            summary_path,
            run_id=run_id,
            seed=args.seed,
            results=results,
            agent=agent,
            replay=replay,
            started_utc=started_utc,
            status="stopped_safely",
            evaluations=evaluations,
            variant=variant,
            environment_config=env_config,
            recovery_events=recovery_events,
            scientific_metadata=scientific_metadata,
        )
        acknowledged = acknowledge_safe_stop(
            stop_file, completed_episodes=completed
        )
        write_runtime_status(
            output_dir,
            status="stopped_safely",
            pid=os.getpid(),
            completed_episodes=completed,
            checkpoint=str(checkpoint),
            stop_acknowledgement=str(acknowledged),
        )
        print(f"parada segura concluída: {checkpoint}", flush=True)

    def run_periodic_evaluation(after_episode: int) -> dict[str, Any]:
        evaluation_episodes, evaluation_rows = evaluate_scenarios(
            env,
            agent,
            evaluation_scenarios,
            max_steps=agent.config.max_episode_steps,
        )
        evaluation_dir = output_dir / "evaluations"
        evaluation_dir.mkdir(parents=True, exist_ok=True)
        evaluation_prefix = evaluation_dir / f"episode_{after_episode:04d}"
        evaluation_record = {
            "after_episode": after_episode,
            "variant": variant.experiment_id,
            "use_uvf_reward": variant.use_uvf_reward,
            "exploration_noise": 0.0,
            "collision_model": env_config.collision_model,
            "environment_identity": run_environment_identity,
            "aggregate": aggregate_episodes(evaluation_episodes),
            "summary": str(Path(f"{evaluation_prefix}.json")),
            "trajectory": str(Path(f"{evaluation_prefix}.csv")),
        }
        Path(f"{evaluation_prefix}.json").write_text(
            json.dumps(
                {
                    **evaluation_record,
                    "episodes": evaluation_episodes,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        with Path(f"{evaluation_prefix}.csv").open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(evaluation_rows[0])
            )
            writer.writeheader()
            writer.writerows(evaluation_rows)
        evaluations.append(evaluation_record)
        return evaluation_record

    try:
        if not args.resume and args.evaluate_initial:
            if evaluation_scenarios is None:
                raise SystemExit("--evaluate-initial exige --evaluation-frequency > 0")
            # Registro explícito ANTES de qualquer atualização do Actor.
            initial_record = run_periodic_evaluation(0)
            if guard is not None:
                guard.baseline_contact_rate = initial_record["aggregate"]["success_rate"]
                scientific_metadata["guard"] = guard.state()
            print(f"avaliação inicial (antes de atualizar o Actor): {initial_record['aggregate']}", flush=True)
        for episode in range(start_episode, args.episodes):
            if stop_file.exists():
                stop_safely()
                return 0
            episode_arguments: dict[str, Any] = {
                "episode": episode,
                "training_seed": args.seed,
                "variant": variant,
            }
            # Preserva integralmente a assinatura/caminho histórico quando a
            # instrumentação opt-in está desabilitada.
            if diagnostics is not None:
                episode_arguments["diagnostics"] = diagnostics
            result = train_episode(
                env,
                agent,
                replay,
                **episode_arguments,
            )
            results.append(result)
            if probe_setup is not None and len(replay) > 0:
                probe_rows.append(probe_agent(
                    agent, replay, reference_actor=probe_setup["reference_actor"],
                    demonstrations=probe_setup["demonstrations"], seed=probe_setup["seed"], episode=episode,
                ))
                with probe_csv.open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(PROBE_FIELDS))
                    writer.writeheader()
                    writer.writerows(probe_rows)
            guard_reason = guard.after_episode(episode, result.mean_q) if guard is not None else None
            if (
                evaluation_scenarios is not None
                and (episode + 1) % args.evaluation_frequency == 0
            ):
                evaluation_record = run_periodic_evaluation(episode + 1)
                if guard is not None:
                    guard_reason = guard_reason or guard.after_evaluation(
                        episode, evaluation_record["aggregate"]["success_rate"]
                    )
            if guard is not None:
                scientific_metadata["guard"] = guard.state()
                if guard_reason is not None:
                    recovery_events.append({"guard_stop": guard_reason, "episode": episode + 1})
                    print(f"GUARDA: {guard_reason}", flush=True)
            safe_stop_requested = stop_file.exists() or guard_reason is not None
            _write_csv(csv_path, results)
            _write_summary(
                summary_path,
                run_id=run_id,
                seed=args.seed,
                results=results,
                agent=agent,
                replay=replay,
                started_utc=started_utc,
                status="stopping_safely" if safe_stop_requested else "running",
                evaluations=evaluations,
                variant=variant,
                environment_config=env_config,
                recovery_events=recovery_events,
                scientific_metadata=scientific_metadata,
            )
            training_state = current_training_state()
            if (episode + 1) % args.checkpoint_every == 0:
                save_checkpoint(
                    output_dir / "checkpoints" / f"episode_{episode + 1:04d}.pt",
                    agent,
                    replay,
                    training_state,
                    include_replay=True,
                    episode_boundary=True,
                )
            if safe_stop_requested:
                stop_safely()
                return 0
            print(
                f"variant={variant.cli_name} episode={episode + 1}/{args.episodes} "
                f"steps={result.steps} reward={result.total_reward:.4f} "
                f"reason={result.termination_reason} noise={result.noise_end:.4f} "
                f"successes={sum(item.success for item in results)} "
                f"obstacles={sum(item.collision for item in results)} "
                f"walls={sum(item.wall_collision for item in results)} "
                f"timeouts={sum(item.termination_reason == 'time_limit' for item in results)} "
                f"recent_return={sum(item.total_reward for item in results[-20:]) / len(results[-20:]):.4f} "
                f"recent_min_distance={sum(item.minimum_distance_m for item in results[-20:] if item.minimum_distance_m is not None) / max(1, sum(item.minimum_distance_m is not None for item in results[-20:])):.4f} "
                f"mean_q={'n/a' if result.mean_q is None else f'{result.mean_q:.4f}'} "
                f"critic_loss={'n/a' if result.mean_critic_loss is None else f'{result.mean_critic_loss:.4f}'}",
                flush=True,
            )
        final_checkpoint = output_dir / "checkpoints" / "final.pt"
        save_checkpoint(
            final_checkpoint,
            agent,
            replay,
            training_state,
            include_replay=True,
        )
        _write_summary(
            summary_path,
            run_id=run_id,
            seed=args.seed,
            results=results,
            agent=agent,
            replay=replay,
            started_utc=started_utc,
            status="completed",
            evaluations=evaluations,
            variant=variant,
            environment_config=env_config,
            recovery_events=recovery_events,
            scientific_metadata=scientific_metadata,
        )
        write_runtime_status(
            output_dir,
            status="completed",
            pid=os.getpid(),
            completed_episodes=len(results),
            checkpoint=str(final_checkpoint),
        )
        print(f"checkpoint: {final_checkpoint}", flush=True)
    except BaseException as error:
        emergency_state = current_training_state(interrupted=True)
        diagnostic_name = datetime.now().strftime("interrupted_diagnostic_%Y%m%d_%H%M%S.pt")
        save_checkpoint(
            output_dir / "checkpoints" / diagnostic_name,
            agent,
            replay,
            emergency_state,
            include_replay=True,
            episode_boundary=False,
        )
        _write_summary(
            summary_path,
            run_id=run_id,
            seed=args.seed,
            results=results,
            agent=agent,
            replay=replay,
            started_utc=started_utc,
            status="failed",
            evaluations=evaluations,
            variant=variant,
            environment_config=env_config,
            recovery_events=recovery_events,
            scientific_metadata=scientific_metadata,
            error=f"{type(error).__name__}: {error}",
        )
        write_runtime_status(
            output_dir,
            status="failed",
            pid=os.getpid(),
            completed_episodes=len(results),
            diagnostic_checkpoint=str(output_dir / "checkpoints" / diagnostic_name),
            error=f"{type(error).__name__}: {error}",
        )
        raise
    finally:
        if diagnostics is not None:
            diagnostics.close()
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
