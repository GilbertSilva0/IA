# Resultados experimentais (dados reais, cópias conferidas)

Esta pasta guarda os dados necessários para verificar as conclusões. Cada arquivo é
**cópia byte a byte** de um arquivo gerado durante os experimentos. Nada foi editado,
recalculado ou estimado.

| Pasta | Experimento | Onde rodou | Episódios de treino |
|---|---|---|---:|
| [`ddpg/`](ddpg/) | **DDPG base × DDPG + UVF** (seed 0) e UVF clássico: a comparação principal | notebook principal | 107 (base) + 200 (UVF) |
| [`td3bc_vi/`](td3bc_vi/) | **TD3+BC**, campanha de 6 execuções × 2.000: investigação complementar | **computador do Vi** | 12.000 |
| [`td3bc_validacao400/`](td3bc_validacao400/) | TD3+BC, bateria de validação (4 × 100) que antecedeu a campanha | notebook principal | 400 (1 execução copiada) |

> **Os 12.000 episódios são de TD3+BC.** Nenhuma execução DDPG chegou a 2.000 episódios.

## Integridade

- `PROVENIENCIA.csv`: para cada arquivo, a origem exata (`logs/…`,
  `analysis/stage29/figures/…` ou `TD3BC_RESULTADOS_CIENTIFICOS_12000.zip!…`) e o SHA-256.
- `MANIFESTO_SHA256.txt`: os mesmos hashes, no formato `sha256sum`. Para conferir:
  `cd resultados && sha256sum -c MANIFESTO_SHA256.txt`. O `main.py` e os testes também
  conferem.
- **Checkpoints:** cada `.pt` também é conferido contra o manifesto `.sha256.json`
  gravado pelo próprio treino.
- **TD3+BC:** cada arquivo de `td3bc_vi/` também é conferido contra o
  `MANIFESTO_SHA256.csv` original do pacote do Vi.
- Os dados completos (todos os checkpoints, trajetórias passo a passo, coletas
  intermediárias, evidências da queda de energia) estão em `logs/` (local, fora do Git) e
  no backup verificado.

## Cópias locais fora do Git

Alguns arquivos de `td3bc_vi/` registram caminhos do computador onde a campanha rodou
(nome do usuário em `/home/...`). Eles ficam na cópia local e no backup, mas **não são
publicados** (`.gitignore`). A lista está em [`td3bc_vi/README.md`](td3bc_vi/README.md).
Os dados que sustentam as conclusões (`dados/*.csv`, gráficos, perfis e pré-registro) são
publicados.
