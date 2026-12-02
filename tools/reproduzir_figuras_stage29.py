#!/usr/bin/env python3
"""Reproduz as figuras e tabelas finais (Etapa 29) SEM sobrescrever analysis/stage29.

Importa ``analysis/stage29/stage29_analyze.py`` sem alterá-lo, redireciona apenas as
pastas de saída (``OUT`` e ``FIG``) para um diretório temporário, executa ``main()``
e compara o SHA-256 de cada arquivo gerado com ``analysis/stage29/results/output_hashes.csv``.

Requer os dados brutos em ``logs/`` (não versionados: ~1,3 GB, preservados no backup)
e o ambiente de análise (numpy, pandas, scipy, matplotlib; ver requirements-analise.txt).

    python tools/reproduzir_figuras_stage29.py [--saida DIR]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import sys
import tempfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
SCRIPT = RAIZ / "analysis" / "stage29" / "stage29_analyze.py"
REFERENCIA = RAIZ / "analysis" / "stage29" / "results" / "output_hashes.csv"
ENTRADA_MINIMA = RAIZ / "logs" / "stage24c_ddpg_pilot" / "runs" / "pilot_ddpg_uvf_seed0" / "summary.json"


def sha256(caminho: Path) -> str:
    return hashlib.sha256(caminho.read_bytes()).hexdigest()


def reproduzir(saida: Path) -> dict:
    if not ENTRADA_MINIMA.exists():
        raise SystemExit("dados brutos ausentes em logs/ (restaure-os do backup para reproduzir as figuras)")
    especificacao = importlib.util.spec_from_file_location("stage29_analyze", SCRIPT)
    modulo = importlib.util.module_from_spec(especificacao)
    especificacao.loader.exec_module(modulo)          # define constantes; main() não roda no import
    modulo.OUT = saida / "results"
    modulo.FIG = saida / "figures"
    modulo.main()
    # output_hashes.csv também lista o script e os relatórios; só results/ e figures/ são saídas.
    referencia = {Path(linha["path"]).name: linha["sha256"] for linha in
                  csv.DictReader(REFERENCIA.open(encoding="utf-8"))
                  if linha["path"].startswith(("analysis/stage29/results/", "analysis/stage29/figures/"))}
    iguais, diferentes, sem_referencia = [], [], []
    for arquivo in sorted(p for p in saida.rglob("*") if p.is_file()):
        esperado = referencia.get(arquivo.name)
        if esperado is None:
            sem_referencia.append(arquivo.name)
        elif sha256(arquivo) == esperado:
            iguais.append(arquivo.name)
        else:
            diferentes.append(arquivo.name)
    faltando = sorted(set(referencia) - set(iguais) - set(diferentes))
    return {"iguais": iguais, "diferentes": diferentes, "sem_referencia": sem_referencia, "faltando": faltando}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--saida", type=Path, help="pasta de saída (padrão: temporária)")
    args = parser.parse_args()
    saida = args.saida or Path(tempfile.mkdtemp(prefix="stage29_reproducao_"))
    resultado = reproduzir(saida)
    print(f"\nSaída gerada em: {saida}")
    print(f"Idênticos à referência (SHA-256): {len(resultado['iguais'])}")
    print(f"Diferentes: {len(resultado['diferentes'])} {resultado['diferentes']}")
    print(f"Sem referência registrada: {resultado['sem_referencia']}")
    print(f"Registrados mas não gerados: {resultado['faltando']}")
    return 0 if not resultado["diferentes"] and not resultado["faltando"] else 1


if __name__ == "__main__":
    sys.exit(main())
