# TD3+BC — bateria de validação de 400 episódios (notebook principal)

> Não é a campanha de 12.000 episódios, que está em [`../td3bc_vi/`](../td3bc_vi/) e
> rodou no computador do Vi. Também não é o DDPG.

Executada em 12/11/2026 no **notebook principal**, antes da campanha, para verificar se
o TD3+BC online preservava a política do BC16: 4 execuções × 100 episódios (base e uvf,
seeds 0 e 1). Veredito pré-registrado: **ESTÁVEL**. Relatório do supervisor:
[`analise/report.md`](analise/report.md).

| Pasta | Conteúdo |
|---|---|
| `val400_td3bc_uvf_seed0/` | uma das 4 execuções (uvf, seed 0): `summary.json`, `episodes.csv`, perfil executado, 6 avaliações e o checkpoint do ep. 100 |
| `analise/` | relatório, tabelas e gráficos do supervisor para as 4 execuções (cópia de `logs/stage23_validation_400/results/`) |

O checkpoint `val400_td3bc_uvf_seed0/checkpoints/episode_0100.pt` é o **único checkpoint
TD3+BC disponível**: os da campanha de 12.000 episódios ficaram no computador do Vi. O
`main.py` (opção 5) o usa para inspecionar e avaliar o TD3+BC ao vivo, identificado como
checkpoint da validação.

As outras três execuções completas estão em `logs/stage23_validation_400/runs/` (local,
fora do Git) e no backup.
