#!/usr/bin/env python3
"""Etapa 19B: treina um Actor por Behavior Cloning (supervisionado).

A configuração vem do protocolo pré-registrado; apenas o contrato de
observação e as fontes de demonstração são escolhidos na linha de comando.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from vsss_ai.environment_identity import code_version
from vsss_ai.imitation.behavior_cloning import (
    BCConfig,
    file_sha256,
    load_demonstrations,
    save_supervised_actor,
    train_behavior_cloning,
)
from vsss_ai.observation_contracts import get_contract

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "configs" / "stage19b_protocol_v1.json"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contract", required=True)
    parser.add_argument("--demonstrations", type=Path, action="append", required=True,
                        help="transitions.csv (repetível: especialista + rodadas DAgger)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise SystemExit(f"saída já existe (não sobrescrevo): {args.output_dir}")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    values = dict(protocol["behavior_cloning"]["config"])
    values["hidden_sizes"] = tuple(values["hidden_sizes"])
    config = BCConfig(**values)
    contract = get_contract(args.contract)
    dataset = load_demonstrations(args.demonstrations, successful_expert_only=True)
    result = train_behavior_cloning(dataset, contract, config)
    args.output_dir.mkdir(parents=True)
    train = dataset.subset("train")
    validation = dataset.subset("validation")
    metadata = {
        "run_id": args.run_id,
        "protocol": str(PROTOCOL.relative_to(ROOT)),
        "protocol_sha256": file_sha256(PROTOCOL),
        "demonstration_sources": [
            {"path": str(path), "sha256": file_sha256(path)} for path in args.demonstrations
        ],
        "train_examples": len(train),
        "validation_examples": len(validation),
        "train_scenarios": sorted(set(train.scenario_ids.tolist())),
        "validation_scenarios": sorted(set(validation.scenario_ids.tolist())),
        "label": "label_heading = heading do UVF (atan2 dos índices 8-9 da observação 16D) no estado pré-ação",
        "successful_expert_only": True,
        "code_version": code_version(ROOT),
    }
    manifest = save_supervised_actor(
        args.output_dir / "actor_best.pt", result, contract=contract, config=config, metadata=metadata
    )
    report = {
        **metadata,
        "observation_contract": contract.metadata(),
        "bc_config": {**values, "hidden_sizes": list(config.hidden_sizes)},
        "best_epoch": result.best_epoch,
        "stopped_epoch": result.stopped_epoch,
        "update_steps_total": result.update_steps,
        "update_steps_at_best": result.best_update_steps,
        "wall_time_s": result.wall_time_s,
        "train_metrics": result.train_metrics,
        "validation_metrics": result.validation_metrics,
        "validation_by_category": result.validation_by_category,
        "history": result.history,
        "checkpoint_manifest": manifest,
    }
    (args.output_dir / "training_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        epochs = [h["epoch"] for h in result.history]
        figure, axis = plt.subplots(figsize=(7, 4))
        axis.plot(epochs, [h["train_loss"] for h in result.history], label="treino")
        axis.plot(epochs, [h["validation_loss"] for h in result.history], label="validação")
        axis.axvline(result.best_epoch, color="gray", linestyle="--", label=f"melhor época {result.best_epoch}")
        axis.set_xlabel("época")
        axis.set_ylabel("1 - cos(erro angular)")
        axis.set_yscale("log")
        axis.set_title(f"Behavior Cloning — {contract.name}")
        axis.legend()
        figure.tight_layout()
        figure.savefig(args.output_dir / "loss_curves.png", dpi=120)
    except ImportError:
        pass
    print(json.dumps({k: report[k] for k in ("best_epoch", "stopped_epoch", "update_steps_total",
                                             "train_examples", "validation_examples", "wall_time_s")}, indent=2))
    print(json.dumps(result.validation_metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
