# Créditos e licenças

## Este projeto

- Projeto acadêmico de navegação VSSS com Univector Field, DDPG e TD3+BC, desenvolvido
  por uma dupla de estudantes. A campanha TD3+BC de 12.000 episódios rodou no computador
  do integrante Vi.
- **Licença: ainda não definida.** Sem um arquivo `LICENSE`, o código fica com todos os
  direitos reservados aos autores. Antes de publicar, a dupla deve escolher uma licença.
  Como `protocol/generated/` deriva de arquivos GPL-3.0 (ver abaixo), a opção mais simples
  e compatível é **GPL-3.0**.

## Software de terceiros não versionado

Baixado por `scripts/obter_dependencias_terceiros.sh` para `third_party/` (ignorado pelo
Git), nos commits validados. Usado **sem modificações**.

| Componente | Origem | Commit | Licença |
|---|---|---|---|
| FIRASim (derivado do grSim, Parsian SSL Team) | https://github.com/VSSSLeague/FIRASim | `8955749` | GPL-3.0 |
| vartypes (Stefan Zickler) | https://github.com/jpfeltracco/vartypes | `5853b6d` | LGPL-3.0; `xmlParser` sob BSD |
| VSSSProto | https://github.com/VSSSLeague/VSSSProto | `41ac52f` | sem arquivo de licença no repositório |
| FIRAClient | https://github.com/VSSSLeague/FIRAClient | `5a1353d` | GPL-3.0 |

## Arquivos derivados de terceiros neste repositório

- `protocol/generated/*_pb2.py`: gerados pelo `protoc` a partir de
  `third_party/FIRASim/msg/*.proto` (FIRASim, GPL-3.0). O `scripts/build_firasim.sh` os
  regenera. Ficam versionados para que o cliente do FIRASim importe sem compilar.

## Bibliotecas Python

Versões fixadas em `requirements.txt`, `pyproject.toml` e `requirements-analise.txt`.

| Biblioteca | Licença |
|---|---|
| PyTorch | BSD-3-Clause |
| Gymnasium | MIT |
| NumPy | BSD-3-Clause |
| protobuf | BSD-3-Clause |
| Matplotlib | licença Matplotlib (baseada na PSF) |
| pandas, SciPy | BSD-3-Clause |
| pytest | MIT |

## Ferramentas usadas na coleta do TD3+BC

Os vídeos de `midia/videos/td3bc_vi/` foram renderizados no computador do Vi a partir da
telemetria UDP do FIRASim, com scripts próprios da coleta e o FFmpeg (binário estático
v7.0.2, via `imageio-ffmpeg`). Esses scripts e o FFmpeg não estão neste repositório;
ficaram no backup.

## Referências científicas

- Lim et al. *Evolutionary Univector Field-based Navigation with Collision Avoidance for
  Mobile Robot*. IFAC, 2008. Base do `src/vsss_ai/uvf.py` (Eqs. 2, 4, 5 e 6).
- T. Lillicrap et al. *Continuous control with deep reinforcement learning*. ICLR, 2016.
  Base do DDPG.
- S. Fujimoto, H. van Hoof, D. Meger. *Addressing Function Approximation Error in
  Actor-Critic Methods*. ICML, 2018. TD3.
- S. Fujimoto, S. Gu. *A Minimalist Approach to Offline Reinforcement Learning*. NeurIPS,
  2021. Inspiração do termo de imitação do TD3+BC.
- IEEE Very Small Size Soccer: regras e ambiente de simulação da VSSS League.
