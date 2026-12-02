#!/usr/bin/env python3
"""Compacta as transições das Etapas 20A e 20A.2 em um dataset portátil.

Reutiliza somente dados já coletados (Actor BC16 congelado, v2_physical_contact).
Para cada transição guarda as DUAS recompensas:
  * base: recompensa base original;
  * uvf : base + shaping ``uvf_v2_beta_0_01``.
Nos dados da 20A (coletados com o perfil base) o shaping é recalculado pela
função ``uvf_reward`` a partir da próxima observação 16D (float32), exatamente
como na Etapa 20A.2. Nenhuma interação física.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from vsss_ai.config import RewardConfig
from vsss_ai.rewards import uvf_reward

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "stage20a": (ROOT / "logs/stage20a_critic_warmup/collection_seed2001/transitions.csv",
                 "abb940c113a05b997350d2f2a01b56641eafd1a08b2acecedfcffeb67c86f742"),
    "stage20a2": (ROOT / "logs/stage20a2_critic_calibration/collection/transitions.csv",
                  "20749e1c9404c7c4cb409caa267542601ed6f5327be815a9469fc23dcbeff079"),
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def flag(value: str) -> bool:
    return str(value).lower() == "true"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "data/stage20b/warmup_transitions_v1.npz")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"já existe (não sobrescrevo): {args.output}")
    reward = RewardConfig()
    columns: dict[str, list] = {k: [] for k in (
        "states", "actions", "next_states", "reward_base", "reward_uvf", "terminated", "truncated",
        "source", "split", "scenario_id", "episode_key", "step", "actor_action")}
    for source, (path, expected) in SOURCES.items():
        if sha(path) != expected:
            raise SystemExit(f"{path} difere do hash registrado")
        rows = list(csv.DictReader(path.open(encoding="utf-8")))
        rows.sort(key=lambda r: (int(r["episode_index"]), int(r["step"])))
        for row in rows:
            state = [float(row[f"obs16_{i}"]) for i in range(16)]
            nxt = [float(row[f"next_obs16_{i}"]) for i in range(16)]
            if row["collision_model"] != "v2_physical_contact":
                raise SystemExit("transição fora do modelo v2")
            if source == "stage20a":
                base = float(row["reward"])
                shaped = base + uvf_reward((nxt[8], nxt[9]), (nxt[4], nxt[5]), reward)
                split = {"critic_train": "warmup_train", "calibration_holdout": "stage20a_holdout"}[row["split"]]
                actor_action = float(row["executed_action"])
            else:
                base = float(row["base_reward_20a2"])
                shaped = float(row["shaped_reward_20a2"])
                split = {"critic_train": "warmup_train", "dev_validation": "stage20a2_dev_validation",
                         "final_calibration": "stage20a2_final_calibration"}[row["split"]]
                actor_action = float(row["actor_action_20a2"])
            columns["states"].append(state)
            columns["actions"].append([float(row["executed_action"])])
            columns["next_states"].append(nxt)
            columns["reward_base"].append(base)
            columns["reward_uvf"].append(shaped)
            columns["terminated"].append(flag(row["terminated"]))
            columns["truncated"].append(flag(row["truncated"]))
            columns["source"].append(source)
            columns["split"].append(split)
            columns["scenario_id"].append(row["scenario_id"])
            columns["episode_key"].append(f"{source}:{row['episode_index']}")
            columns["step"].append(int(row["step"]))
            columns["actor_action"].append(actor_action)
    split = np.array(columns["split"])
    metadata = {
        "kind": "stage20b_warmup_dataset", "schema_version": 1,
        "sources": {k: {"path": str(p.relative_to(ROOT)), "sha256": h} for k, (p, h) in SOURCES.items()},
        "actor": {"checkpoint": "logs/stage19b_bc/training/bc16_round0/actor_best.pt",
                  "sha256": "9275eff2899a9020e1d28f5ad505a752853d3eaf5ddc7abe5aa4ce94bac4e9ee"},
        "collision_model": "v2_physical_contact", "observation_contract": "observation_16_uvf",
        "rewards": {"base": "base_original", "uvf": "base_plus_uvf_shaping:uvf_v2_beta_0_01:beta=0.01"},
        "uvf_reconstruction_note": "20A: shaping recalculado da próxima observação float32 (como na 20A.2)",
        "split_counts": {s: int((split == s).sum()) for s in sorted(set(split.tolist()))},
        "warmup_train_rule": "somente split == warmup_train entra no aquecimento (15 ep. 20A + 20 ep. ruidosos 20A.2)",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        states=np.asarray(columns["states"], np.float32), actions=np.asarray(columns["actions"], np.float32),
        next_states=np.asarray(columns["next_states"], np.float32),
        reward_base=np.asarray(columns["reward_base"], np.float64), reward_uvf=np.asarray(columns["reward_uvf"], np.float64),
        terminated=np.asarray(columns["terminated"], bool), truncated=np.asarray(columns["truncated"], bool),
        source=np.asarray(columns["source"]), split=split, scenario_id=np.asarray(columns["scenario_id"]),
        episode_key=np.asarray(columns["episode_key"]), step=np.asarray(columns["step"], np.int32),
        actor_action=np.asarray(columns["actor_action"], np.float32),
        metadata_json=np.asarray(json.dumps(metadata, ensure_ascii=False)),
    )
    manifest = {"path": args.output.name, "sha256": sha(args.output), "size_bytes": args.output.stat().st_size, **metadata}
    Path(str(args.output) + ".sha256.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
