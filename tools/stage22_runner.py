#!/usr/bin/env python3
"""Etapa 22: operação dos pilotos A/B/C dentro do protocolo pré-registrado.

Comandos:
  verify                 confere hashes do pré-registro, perfis, guarda, cenários e dados
  prepare A|B|C          aquece o(s) Critic(s) da variante (sem simulador)
  smoke A|C              validação curta no FIRASim (2 episódios; fora do orçamento dos pilotos)
  train A|B|C            piloto de 100 episódios (exige --i-authorize-stage22-pilot)
  resume A|B|C           retoma do último checkpoint íntegro após falha de infraestrutura
  status                 episódios por variante e orçamento consumido

Recusa: alterar hashes, repetir uma execução existente (não se repete para substituir
resultado), exceder 100 episódios por variante ou 300 no total.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = ROOT / "configs" / "stage22_protocol_v1.json"
BASE = ROOT / "logs" / "stage22"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_protocol() -> dict:
    return json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))


def verify(protocol: dict) -> list[str]:
    checks = [(protocol["preregistration"]["path"], protocol["preregistration"]["sha256"]),
              (protocol["guard"]["path"], protocol["guard"]["sha256"]),
              (protocol["evaluation"]["scenarios"], protocol["evaluation"]["scenarios_sha256"]),
              (protocol["warmup_dataset"]["path"], protocol["warmup_dataset"]["sha256"]),
              (protocol["actor"]["checkpoint"], protocol["actor"]["sha256"])]
    checks += list(zip(protocol["demonstrations"]["sources"], protocol["demonstrations"]["sha256"]))
    checks += [(v["profile"], v["profile_sha256"]) for v in protocol["variants"].values()]
    checks += [(v["profile"], v["profile_sha256"]) for v in protocol["smoke"].values()]
    return [path for path, expected in checks if not (ROOT / path).exists() or sha(ROOT / path) != expected]


def run_dir(protocol: dict, letter: str) -> Path:
    return BASE / "runs" / f"{letter}_{protocol['variants'][letter]['name']}"


def init_dir(letter: str) -> Path:
    return BASE / "init" / letter


def completed_episodes(directory: Path) -> int:
    summary = directory / "summary.json"
    if not summary.exists():
        return 0
    return int(json.loads(summary.read_text(encoding="utf-8"))["aggregate"]["episodes"])


def budget_used(protocol: dict) -> dict[str, int]:
    return {letter: completed_episodes(run_dir(protocol, letter)) for letter in protocol["variants"]}


def train_command(protocol: dict, letter: str, profile: str, output: Path, device: str, *, evaluate: bool) -> list[str]:
    init = init_dir(letter)
    command = [sys.executable, str(ROOT / "ddpg" / "train.py"), "--experiment-config", str(ROOT / profile),
               "--run-id", f"stage22_{output.name}_seed{protocol['seeds']['training']}", "--output-dir", str(output),
               "--init-actor", str(ROOT / protocol["actor"]["checkpoint"]),
               "--init-critic", str(init / "critic_init.pt"), "--init-replay", str(init / "replay_init.npz"),
               "--guard-config", str(ROOT / protocol["guard"]["path"]), "--device", device,
               "--stage22-probe", str(PROTOCOL_PATH)]
    if evaluate:
        command += ["--evaluate-initial", "--evaluation-scenarios", str(ROOT / protocol["evaluation"]["scenarios"]),
                    "--allow-long-training"]
    return command


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("verify", "prepare", "smoke", "train", "resume", "status"))
    parser.add_argument("variant", nargs="?", choices=("A", "B", "C"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--i-authorize-stage22-pilot", action="store_true")
    args = parser.parse_args()
    protocol = load_protocol()
    problems = verify(protocol)
    if args.command == "verify" or problems:
        print(json.dumps({"ok": not problems, "hash_mismatch_or_missing": problems}, indent=2, ensure_ascii=False))
        return 0 if not problems else 1
    if args.command == "status":
        used = budget_used(protocol)
        print(json.dumps({"training_episodes": used, "total": sum(used.values()),
                          "max_total": protocol["budget"]["max_training_episodes_total"]}, indent=2))
        return 0
    if args.variant is None:
        raise SystemExit("informe a variante")
    letter = args.variant
    if args.command == "prepare":
        output = init_dir(letter)
        return subprocess.run([sys.executable, str(ROOT / "tools" / "stage22_prepare_initialization.py"),
                               "--profile", str(ROOT / protocol["variants"][letter]["profile"]),
                               "--output-dir", str(output), "--protocol", str(PROTOCOL_PATH)], cwd=ROOT).returncode
    if not (init_dir(letter) / "critic_init.pt").exists():
        raise SystemExit(f"rode 'prepare {letter}' antes")
    if args.command == "smoke":
        if letter not in protocol["smoke"]:
            raise SystemExit("validação curta pré-registrada só para A e C")
        output = BASE / "smoke" / letter
        if output.exists():
            raise SystemExit(f"validação já executada: {output}")
        return subprocess.run(train_command(protocol, letter, protocol["smoke"][letter]["profile"], output,
                                            args.device, evaluate=False), cwd=ROOT).returncode
    if not args.i_authorize_stage22_pilot:
        raise SystemExit("confirmação ausente: --i-authorize-stage22-pilot")
    output = run_dir(protocol, letter)
    episodes = protocol["budget"]["max_training_episodes_per_variant"]
    if args.command == "train":
        if output.exists():
            raise SystemExit(f"execução já existe (não se repete para substituir resultado): {output}; use 'resume'")
        used = budget_used(protocol)
        if sum(used.values()) + episodes > protocol["budget"]["max_training_episodes_total"]:
            raise SystemExit(f"orçamento global excedido: {used}")
        command = train_command(protocol, letter, protocol["variants"][letter]["profile"], output, args.device,
                                evaluate=True)
    else:
        if not output.exists():
            raise SystemExit(f"nada a retomar em {output}")
        summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        if summary.get("status") == "completed" or (summary.get("guard") or {}).get("events"):
            raise SystemExit(f"execução concluída ou parada pela guarda (resultado, não se retoma): {summary.get('status')}")
        command = [sys.executable, str(ROOT / "ddpg" / "train.py"), "--recover", str(output),
                   "--episodes", str(episodes), "--variant", "base", "--seed", str(protocol["seeds"]["training"]),
                   "--checkpoint-every", "20", "--evaluation-frequency", "20",
                   "--evaluation-scenarios", str(ROOT / protocol["evaluation"]["scenarios"]),
                   "--allow-long-training", "--device", args.device]
    BASE.mkdir(parents=True, exist_ok=True)
    with (BASE / "runner_journal.jsonl").open("a", encoding="utf-8") as journal:
        journal.write(json.dumps({"command": args.command, "variant": letter, "argv": command}) + "\n")
    return subprocess.run(command, cwd=ROOT).returncode


if __name__ == "__main__":
    raise SystemExit(main())
