#!/usr/bin/env python3
"""Monta dist/academic_ai_stage23_training.zip (Etapa 23) e o .sha256.

Conteúdo: arquivos rastreados pelo Git (repositório limpo; bytes da árvore de
trabalho, protegidos por .gitattributes '-text', cujos hashes os protocolos
registram) + payload não rastreado necessário ao treino: checkpoint BC16 e as
demonstrações do UVF que o treinaram. Exclusões intencionais:
  * configs/independent_final_scenarios_v1.json — conjunto final reservado (final60);
  * tools/generate_independent_evaluation_scenarios.py — recriaria o final60.
Não inclui .venv, build/, third_party/ (o instalador baixa e compila o FIRASim
num commit fixo), logs antigos, checkpoints DDPG, caches nem dist/.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "academic_ai_stage23_training"
DESTINATION = ROOT / "dist" / NAME
ARCHIVE = ROOT / "dist" / f"{NAME}.zip"
PAYLOAD = [
    "logs/stage19b_bc/training/bc16_round0/actor_best.pt",
    "logs/stage19b_bc/training/bc16_round0/actor_best.pt.sha256.json",
    "logs/stage19b_bc/demonstrations/pilot_expert/transitions.csv",
    "logs/stage19b_bc/demonstrations/full_expert/transitions.csv",
]
EXCLUDED = {
    "configs/independent_final_scenarios_v1.json": "conjunto final reservado (final60)",
    "tools/generate_independent_evaluation_scenarios.py": "geraria o conjunto final reservado",
}
FORBIDDEN_PARTS = {".venv", "__pycache__", ".pytest_cache", "build", "third_party", "dist"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git(*arguments: str) -> str:
    return subprocess.check_output(["git", *arguments], cwd=ROOT, text=True).strip()


def main() -> int:
    if git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("há alterações rastreadas não commitadas; commite antes de empacotar")
    protocol = json.loads((ROOT / "configs" / "stage23_protocol_v1.json").read_text(encoding="utf-8"))
    expected = {protocol["actor"]["checkpoint"]: protocol["actor"]["sha256"],
                **dict(zip(protocol["demonstrations"]["sources"], protocol["demonstrations"]["sha256"]))}
    for relative, digest in expected.items():
        if sha256(ROOT / relative) != digest:
            raise SystemExit(f"{relative} difere do protocolo")
    if DESTINATION.exists():
        shutil.rmtree(DESTINATION)
    DESTINATION.mkdir(parents=True)
    tracked = [Path(p) for p in git("ls-files").splitlines() if p]
    for relative in tracked:
        key = relative.as_posix()
        if (relative.parts and relative.parts[0] in ("dist", "logs")) or key in EXCLUDED or FORBIDDEN_PARTS & set(relative.parts):
            continue
        target = DESTINATION / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, target)
    for relative in PAYLOAD:
        target = DESTINATION / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, target)
    leaked = [p for p in DESTINATION.rglob("*") if "final60" in p.name.lower() or p.name == "independent_final_scenarios_v1.json"]
    if leaked:
        raise SystemExit(f"conjunto final reservado no pacote: {leaked}")
    metadata = {
        "schema_version": 1, "package_id": "academic-ai-stage23-training-v1",
        "source_commit": git("rev-parse", "HEAD"), "source_branch": git("branch", "--show-current"),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "payload_untracked": PAYLOAD,
        "excluded_tracked": EXCLUDED, "starts_training_on_install": False, "contains_reserved_final_scenarios": False,
        "contains_historical_training_logs": False, "protocol": "configs/stage23_protocol_v1.json",
        "protocol_sha256": sha256(ROOT / "configs" / "stage23_protocol_v1.json"),
        "firasim": {"repository": "https://github.com/VSSSLeague/FIRASim.git",
                    "commit": "8955749cb4c4f5e4f6fb3db89903742624ad3314"},
        "vartypes": {"repository": "https://github.com/jpfeltracco/vartypes.git",
                     "commit": "5853b6df05f801e8f2b9684b57731d056b383b86"},
        "entry_point": "COMECE_AQUI_TREINAMENTO.md",
    }
    (DESTINATION / "PACKAGE_METADATA.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    files = [{"path": p.relative_to(DESTINATION).as_posix(), "size_bytes": p.stat().st_size, "sha256": sha256(p)}
             for p in sorted(DESTINATION.rglob("*")) if p.is_file() and p.name != "PACKAGE_MANIFEST.sha256.json"]
    (DESTINATION / "PACKAGE_MANIFEST.sha256.json").write_text(
        json.dumps({"schema_version": 1, "package_id": metadata["package_id"], "files": files}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    ARCHIVE.unlink(missing_ok=True)
    shutil.make_archive(str(ARCHIVE.with_suffix("")), "zip", DESTINATION.parent, DESTINATION.name)
    archive_sha = sha256(ARCHIVE)
    Path(str(ARCHIVE) + ".sha256").write_text(f"{archive_sha}  {ARCHIVE.name}\n", encoding="utf-8")
    print(json.dumps({"archive": str(ARCHIVE.relative_to(ROOT)), "archive_sha256": archive_sha, "files": len(files),
                      "size_bytes": ARCHIVE.stat().st_size, "source_commit": metadata["source_commit"],
                      "excluded": sorted(EXCLUDED)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
