#!/usr/bin/env python3
"""Etapa 21: avaliação FINAL (conjunto reservado de 60 cenários) — preparada, não automática.

Só executa depois do congelamento de métodos, checkpoints e critérios:
  * exige ``logs/stage21/stage21_freeze.json`` (``stage21_orchestrator.py freeze``);
  * exige o caminho explícito do conjunto final, que NÃO acompanha o pacote de
    treinamento, e confere o SHA-256 registrado na Etapa 7D;
  * exige ``--i-confirm-methods-frozen``.
Avalia cada checkpoint congelado, a referência BC16 (episódio 0 de cada
execução) e o UVF clássico, com ``v2_physical_contact`` e sem ruído.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FREEZE = ROOT / "logs" / "stage21" / "stage21_freeze.json"
EXPECTED_FINAL_SHA256 = "918b1a3fc81c80cf2c994a056441a75614078e4658a6ca710e9568b32bb3778c"  # stage7d revision


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_commands(freeze: dict, final_scenarios: Path, output_dir: Path) -> list[list[str]]:
    commands, seen = [], set()
    for item in freeze["selections"]:
        for label, checkpoint in ((f"{item['run_id']}_selected_ep{item['selected_after_episode']:04d}", item["checkpoint"]),
                                  (f"{item['run_id']}_bc16_ep0000", item["bc16_reference_checkpoint"])):
            if checkpoint in seen:
                continue
            seen.add(checkpoint)
            commands.append([sys.executable, str(ROOT / "ddpg" / "evaluate.py"), str(ROOT / checkpoint),
                             "--scenarios", str(final_scenarios), "--output-prefix", str(output_dir / label)])
    commands.append([sys.executable, str(ROOT / "tools" / "evaluate_uvf_baseline.py"), "--scenarios", str(final_scenarios),
                     "--max-steps", "600", "--collision-model", "v2_physical_contact",
                     "--output-prefix", str(output_dir / "uvf_classic")])
    return commands


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--final-scenarios", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--i-confirm-methods-frozen", action="store_true")
    parser.add_argument("--print-only", action="store_true", help="mostra os comandos sem executar")
    args = parser.parse_args()
    if not FREEZE.exists():
        raise SystemExit("sem congelamento: rode 'stage21_orchestrator.py freeze' após concluir e revisar o treino")
    if not args.i_confirm_methods_frozen:
        raise SystemExit("confirmação ausente: --i-confirm-methods-frozen")
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    for item in freeze["selections"]:
        if sha256(ROOT / item["checkpoint"]) != item["sha256"]:
            raise SystemExit(f"checkpoint congelado alterado: {item['checkpoint']}")
    if not args.final_scenarios.exists() or sha256(args.final_scenarios) != EXPECTED_FINAL_SHA256:
        raise SystemExit("conjunto final ausente ou com SHA-256 diferente do registrado na Etapa 7D")
    if args.output_dir.exists():
        raise SystemExit(f"saída já existe (não sobrescrevo): {args.output_dir}")
    commands = build_commands(freeze, args.final_scenarios, args.output_dir)
    if args.print_only:
        print("\n".join(" ".join(c) for c in commands))
        return 0
    args.output_dir.mkdir(parents=True)
    for command in commands:
        if subprocess.run(command, cwd=ROOT).returncode != 0:
            raise SystemExit(f"falha: {' '.join(command)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
