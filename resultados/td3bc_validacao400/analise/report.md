# Etapa 23 — Bateria de validação TD3+BC base × UVF (seeds 0 e 1, 400 episódios)

**Veredito pré-registrado: ESTÁVEL: os critérios pré-registrados sustentam iniciar a campanha de 12.000 episódios (decisão final do grupo).** preservação não é melhoria; 2 seeds por variante não permitem afirmar superioridade.

| Execução | Estável | Concluiu | Sem guarda | Avaliações ≥ C₀ − tol. | Colisão final ≤ K₀ + tol. | Q últimos 20 ≤ limite |
|---|---|---|---|---|---|---|
| val400_td3bc_base_seed0 | sim | sim | sim | sim | sim | sim |
| val400_td3bc_uvf_seed0 | sim | sim | sim | sim | sim | sim |
| val400_td3bc_base_seed1 | sim | sim | sim | sim | sim | sim |
| val400_td3bc_uvf_seed1 | sim | sim | sim | sim | sim | sim |

Consistência entre seeds: base: consistente (preservada); uvf: INCONSISTENTE (preservada, preservada com indício de melhoria)

Estado da campanha: **COMPLETED** — todas as posições processadas (concluídas ou paradas pela guarda)

Episódios de treino: planejados 400, executados 400, não executados 0 (por parada da guarda: 0). Episódios de avaliação: 480.

| # | Execução | Estado | Classificação | Episódios | C₀ | Contato última aval. (ep.) | Selecionado (ep., contato) | Guarda |
|---|---|---|---|---|---|---|---|---|
| 1 | val400_td3bc_base_seed0 | completed | preservada | 100/100 | 100% | 90% (100) | 0, 100% | 0 |
| 2 | val400_td3bc_uvf_seed0 | completed | preservada | 100/100 | 100% | 90% (100) | 0, 100% | 0 |
| 3 | val400_td3bc_base_seed1 | completed | preservada | 100/100 | 95% | 100% (100) | 20, 100% | 0 |
| 4 | val400_td3bc_uvf_seed1 | completed | preservada com indício de melhoria | 100/100 | 95% | 95% (100) | 0, 95% | 0 |

## Critics e Actor (último bloco da sonda; treino com exploração à parte)

| Execução | Q₁ | Q₂ | \|Q₁−Q₂\| | Q médio últimos 20 ep. | Loss Critics (último bloco) | Atualizações Critic / Actor | Desvio do BC16 (rad) |
|---|---|---|---|---|---|---|---|
| val400_td3bc_base_seed0 | 3.46 | 3.47 | 0.358 | 3.42 | 0.657 | 3290 / 1645 | 0.246 |
| val400_td3bc_uvf_seed0 | 2.52 | 2.54 | 0.290 | 2.58 | 0.521 | 4524 / 2262 | 0.461 |
| val400_td3bc_base_seed1 | 3.13 | 3.12 | 0.333 | 3.07 | 0.457 | 3324 / 1662 | 0.266 |
| val400_td3bc_uvf_seed1 | 3.47 | 3.46 | 0.332 | 3.61 | 0.528 | 3335 / 1667 | 0.253 |

## Treino com exploração (totais)

| Execução | Contatos | Colisões obst. | Colisões parede | Timeouts | Passos |
|---|---|---|---|---|---|
| val400_td3bc_base_seed0 | 92 | 1 | 7 | 0 | 3290 |
| val400_td3bc_uvf_seed0 | 87 | 2 | 9 | 2 | 4524 |
| val400_td3bc_base_seed1 | 94 | 0 | 6 | 0 | 3324 |
| val400_td3bc_uvf_seed1 | 95 | 0 | 5 | 0 | 3335 |

## Avaliações determinísticas (contato / colisões / timeouts / passos até o contato)

- **val400_td3bc_base_seed0**: ep 0: 100% / 0 / 0 / 38.9; ep 20: 95% / 1 / 0 / 37.3; ep 40: 95% / 1 / 0 / 37.6; ep 60: 100% / 0 / 0 / 34.8; ep 80: 95% / 1 / 0 / 35.6; ep 100: 90% / 2 / 0 / 36.9
- **val400_td3bc_uvf_seed0**: ep 0: 100% / 0 / 0 / 37.4; ep 20: 100% / 0 / 0 / 37.8; ep 40: 95% / 1 / 0 / 34.5; ep 60: 95% / 0 / 1 / 37.6; ep 80: 95% / 1 / 0 / 36.1; ep 100: 90% / 2 / 0 / 37.9
- **val400_td3bc_base_seed1**: ep 0: 95% / 1 / 0 / 33.5; ep 20: 100% / 0 / 0 / 36.8; ep 40: 95% / 1 / 0 / 34.6; ep 60: 95% / 0 / 1 / 36.3; ep 80: 100% / 0 / 0 / 34.4; ep 100: 100% / 0 / 0 / 33.8
- **val400_td3bc_uvf_seed1**: ep 0: 95% / 1 / 0 / 39.3; ep 20: 95% / 1 / 0 / 31.8; ep 40: 90% / 2 / 0 / 34.3; ep 60: 95% / 1 / 0 / 42.1; ep 80: 90% / 2 / 0 / 32.1; ep 100: 95% / 1 / 0 / 32.0

## Por variante (só execuções com avaliação final)

| Variante | Completas | Interrompidas | Contato final (média ± dp) | Colisão final | Contato selecionado |
|---|---|---|---|---|---|
| base | 2 | 0 | 0.950 ± 0.071 (n=2) | 0.050 ± 0.071 (n=2) | 1.000 ± 0.000 (n=2) |
| uvf | 2 | 0 | 0.925 ± 0.035 (n=2) | 0.075 ± 0.035 (n=2) | 0.975 ± 0.035 (n=2) |

## Pares por seed (última avaliação disponível)

| Seed | Base | UVF | UVF − base | Só base | Só UVF | Ambas finais |
|---|---|---|---|---|---|---|
| 0 | 90% | 90% | +0% | 1 | 1 | sim |
| 1 | 100% | 95% | -5% | 1 | 0 | sim |

## Notas

- avaliação determinística em 20 cenários de desenvolvimento; treino com exploração à parte
- o Actor inicial BC16 recebe a direção UVF na observação 16D (ambas as variantes)
- n = 2 seeds por variante: resultados descritivos; conjunto final reservado NÃO usado
- execuções interrompidas não são contadas como completas

Curvas: training_contact.png, evaluation_contact.png, evaluation_collisions.png, q_per_episode.png, deviation_from_bc16.png, q1_q2_probe.png, q_twin_gap.png, critic_grad_norm.png
