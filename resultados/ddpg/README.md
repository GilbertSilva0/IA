# DDPG base × DDPG + UVF (comparação principal)

Execuções da Etapa 24D (base) e da Etapa 27 (UVF), seed 0 nos dois braços, com os mesmos
pesos iniciais e os mesmos cenários de treino. FIRASim original, colisão v2 (contato
físico), notebook principal.

| Pasta | Execução | Episódios | Conteúdo |
|---|---|---:|---|
| `base_seed0/` | DDPG base, recompensa de progresso | **107** (parada operacional; ver `INTERRUPCAO_OPERACIONAL.md`) | `summary.json`, `episodes.csv`, perfil executado, **6 avaliações** (ep. 0–100), checkpoints dos ep. 0, 20 e 100 |
| `uvf_seed0/` | DDPG + UVF, recompensa da Eq. 2 | **200** | idem, **11 avaliações** (ep. 0–200), checkpoints dos ep. 0, 60 e 200 |
| `uvf_classico/` | UVF clássico, sem aprendizado | — | avaliação nos mesmos 20 cenários: **19/20** |
| `graficos/` | figuras da análise final (cópias de `analysis/stage29/figures/`) | — | 7 PNG |

## Métricas

Cada `evaluations/episode_XXXX.json` tem o resultado de cada um dos 20 cenários (`dev20`,
avaliação determinística sem ruído).

| Avaliação (contatos em 20) | ep. 0 | 20 | 40 | 60 | 80 | 100 | 120 | 140 | 160 | 180 | 200 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DDPG base | 0 | 2 | 0 | 2 | 1 | 0 | — | — | — | — | — |
| DDPG + UVF | 0 | 2 | 13 | **16** | 12 | 9 | 8 | 9 | 8 | 5 | **5** |

- `episodes.csv`: uma linha por episódio de treino (recompensa, passos, término, perdas,
  Q médio).
- As trajetórias passo a passo (`evaluations/*.csv`) foram copiadas só para os episódios
  dos checkpoints. As demais estão em `logs/stage24c_ddpg_pilot/`.
- `episode_0000.pt` do base e do UVF têm o mesmo Actor e o mesmo Critic.

## Gráficos

| Arquivo | Conteúdo |
|---|---|
| `s29_fig1_common_episodes.png` | contato por avaliação, base × UVF, episódios 0–100 |
| `s29_fig2_uvf_evolution_and_degradation.png` | evolução e degradação do DDPG + UVF até o ep. 200 |
| `s29_fig3_terminations.png` | motivos de término (contato, colisão, parede, tempo) |
| `s29_fig4_vs_uvf_classic.png` | DDPG × UVF clássico |
| `s29_fig5_q_and_losses.png` | Q médio por episódio e perda do Critic, com o limite teórico de Q de cada braço |
| `s29_fig6_hypothetical_scenarios.png` | **cenários hipotéticos, não executados** (rotulados na figura) |
| `s29_fig7_retrospective_validation.png` | validação retrospectiva dos modelos de projeção (rejeitados) |

Os PDF e SVG, as tabelas derivadas e os testes estatísticos estão em
`analysis/stage29/figures/` e `analysis/stage29/results/`. Para regenerar e conferir por
SHA-256: `python tools/reproduzir_figuras_stage29.py` (exige `logs/`).

## Configurações e relatórios

- Perfis executados: `*/experiment_profile.snapshot.json` (cópia gravada pelo treino) e
  `configs/stage24c_pilot_ddpg_{base,uvf}_seed0_v1.json`.
- Pré-registro: [`docs/STAGE24C_DDPG_PREREGISTRATION.md`](../../docs/STAGE24C_DDPG_PREREGISTRATION.md).
- Análise final: [`analysis/stage29/`](../../analysis/stage29/) (script, tabelas e testes
  estatísticos).
- Parâmetros e equações: [`docs/PARAMETROS_E_EQUACOES.md`](../../docs/PARAMETROS_E_EQUACOES.md).
