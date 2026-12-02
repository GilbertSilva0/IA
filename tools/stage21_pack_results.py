#!/usr/bin/env python3
"""Etapa 21: empacota os resultados para devolver ao notebook, com manifesto SHA-256.

Por padrão (leve): JSON, CSV e PNG do piloto e das execuções, manifestos dos
checkpoints e relatórios de aquecimento — sem arquivos .pt.
--with-checkpoints acrescenta, por execução, episode_0000.pt (BC16), o
checkpoint selecionado pela regra e final.pt, mais os do piloto. Use
--all-checkpoints para incluir todos.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from stage21_orchestrator import PROTOCOL_PATH, evaluation_records, load_json, select_checkpoint  # noqa: E402

SOURCES = [ROOT / "logs" / "stage20b_pilot", ROOT / "logs" / "stage21", ROOT / "logs" / "remote_environment_check.json"]
LIGHT_SUFFIXES = {".json", ".csv", ".png", ".jsonl", ".txt", ".log"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def selected_checkpoints() -> set[Path]:
    wanted: set[Path] = set()
    protocol = load_json(PROTOCOL_PATH)
    run_dirs = [ROOT / run["run_dir"] for run in protocol["runs"]]
    run_dirs += [ROOT / "logs" / "stage20b_pilot" / f"run_{v}" for v in ("base", "uvf")]
    for run_dir in run_dirs:
        checkpoints = run_dir / "checkpoints"
        if not checkpoints.exists():
            continue
        for name in ("episode_0000.pt", "final.pt"):
            if (checkpoints / name).exists():
                wanted.add(checkpoints / name)
        if (run_dir / "evaluations").exists():
            chosen = select_checkpoint(evaluation_records(run_dir))
            if chosen and (checkpoints / f"episode_{chosen['after_episode']:04d}.pt").exists():
                wanted.add(checkpoints / f"episode_{chosen['after_episode']:04d}.pt")
    return wanted


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results_stage21.zip")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--with-checkpoints", action="store_true")
    group.add_argument("--all-checkpoints", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"já existe (não sobrescrevo): {args.output}")
    chosen = selected_checkpoints() if args.with_checkpoints else set()
    files = []
    for source in SOURCES:
        candidates = [source] if source.is_file() else sorted(p for p in source.rglob("*") if p.is_file()) if source.exists() else []
        for path in candidates:
            is_light = path.suffix in LIGHT_SUFFIXES or path.name.endswith(".sha256.json")
            is_checkpoint = path.suffix in (".pt", ".npz")
            if is_light or (is_checkpoint and (args.all_checkpoints or path in chosen)):
                files.append(path)
    manifest = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "mode": "all" if args.all_checkpoints else
                ("selected_checkpoints" if args.with_checkpoints else "light"),
                "files": [{"path": p.relative_to(ROOT).as_posix(), "size_bytes": p.stat().st_size, "sha256": sha256(p)} for p in files]}
    with zipfile.ZipFile(args.output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(ROOT).as_posix())
        archive.writestr("RESULTS_MANIFEST.sha256.json", json.dumps(manifest, indent=2))
    digest = sha256(args.output)
    Path(str(args.output) + ".sha256").write_text(f"{digest}  {args.output.name}\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "files": len(files), "size_bytes": args.output.stat().st_size,
                      "sha256": digest}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
