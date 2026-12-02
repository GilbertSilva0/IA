#!/usr/bin/env python3
"""Monta o pacote portátil do piloto 20B.

Conteúdo: arquivos rastreados pelo Git (repositório limpo obrigatório) + carga
explícita não versionada: o checkpoint BC16 e seu manifesto. Não inclui .venv,
builds, FIRASim compilado, logs históricos nem checkpoints DDPG antigos.
Gera PACKAGE_METADATA.json, PACKAGE_MANIFEST.sha256.json e um ZIP.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "academic_ai_stage20b_transfer"
DESTINATION = ROOT / "dist" / NAME
ARCHIVE = ROOT / "dist" / f"{NAME}.zip"
PAYLOAD = [
    "logs/stage19b_bc/training/bc16_round0/actor_best.pt",
    "logs/stage19b_bc/training/bc16_round0/actor_best.pt.sha256.json",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git(*arguments: str) -> str:
    return subprocess.check_output(["git", "-c", "core.autocrlf=true", *arguments], cwd=ROOT, text=True).strip()


def main() -> int:
    if git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("há alterações rastreadas não commitadas; commite antes de empacotar")
    protocol = json.loads((ROOT / "configs" / "stage20b_pilot_protocol_v1.json").read_text(encoding="utf-8"))
    actor = ROOT / protocol["actor"]["checkpoint"]
    if sha256(actor) != protocol["actor"]["sha256"]:
        raise SystemExit("checkpoint BC16 difere do protocolo")
    if DESTINATION.exists():
        shutil.rmtree(DESTINATION)
    DESTINATION.mkdir(parents=True)
    tracked = [Path(p) for p in git("ls-files").splitlines() if p]
    for relative in tracked:
        if relative.parts and relative.parts[0] == "dist":
            continue
        target = DESTINATION / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        # Bytes da árvore de trabalho (limpa = HEAD): os hashes históricos dos
        # protocolos foram calculados sobre esses bytes (inclusive CRLF).
        shutil.copy2(ROOT / relative, target)
    for relative in PAYLOAD:
        target = DESTINATION / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, target)
    metadata = {
        "schema_version": 1, "package_id": "academic-ai-stage20b-transfer-v1",
        "source_commit": git("rev-parse", "HEAD"), "source_branch": git("branch", "--show-current"),
        "created_epoch": time.time(), "payload_untracked": PAYLOAD,
        "starts_training_on_install": False, "contains_historical_training_logs": False,
        "firasim": {"repository": "https://github.com/VSSSLeague/FIRASim.git",
                    "commit": "8955749cb4c4f5e4f6fb3db89903742624ad3314"},
        "vartypes": {"repository": "https://github.com/jpfeltracco/vartypes.git",
                     "commit": "5853b6df05f801e8f2b9684b57731d056b383b86"},
        "pilot_protocol": "configs/stage20b_pilot_protocol_v1.json",
    }
    (DESTINATION / "PACKAGE_METADATA.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    files = [{"path": p.relative_to(DESTINATION).as_posix(), "size_bytes": p.stat().st_size, "sha256": sha256(p)}
             for p in sorted(DESTINATION.rglob("*")) if p.is_file() and p.name != "PACKAGE_MANIFEST.sha256.json"]
    (DESTINATION / "PACKAGE_MANIFEST.sha256.json").write_text(
        json.dumps({"schema_version": 1, "package_id": metadata["package_id"], "files": files}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    ARCHIVE.unlink(missing_ok=True)
    shutil.make_archive(str(ARCHIVE.with_suffix("")), "zip", DESTINATION.parent, DESTINATION.name)
    archive_sha = sha256(ARCHIVE)
    Path(str(ARCHIVE) + ".sha256").write_text(f"{archive_sha}  {ARCHIVE.name}\n", encoding="utf-8")
    print(json.dumps({"archive": str(ARCHIVE), "archive_sha256": archive_sha, "files": len(files),
                      "size_bytes": ARCHIVE.stat().st_size, "source_commit": metadata["source_commit"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
