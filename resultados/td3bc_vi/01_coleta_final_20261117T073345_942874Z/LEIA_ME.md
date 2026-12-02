# Coleta documental TD3+BC — parcial

Captura UTC: 2026-11-17T07:33:57.862862+00:00

Campanha: COMPLETED; episódios de treino persistidos: **12000 / 12.000**.

| Execução | Episódios | Processo ativo | Contatos | Obstáculos | Paredes | Timeouts |
|---|---:|---|---:|---:|---:|---:|
| td3bc_base_seed0 | 2000/2000 | False | 1788 | 68 | 140 | 4 |
| td3bc_uvf_seed0 | 2000/2000 | False | 1821 | 42 | 120 | 17 |
| td3bc_base_seed1 | 2000/2000 | False | 1847 | 46 | 91 | 16 |
| td3bc_uvf_seed1 | 2000/2000 | False | 1795 | 54 | 141 | 10 |
| td3bc_base_seed2 | 2000/2000 | False | 1853 | 40 | 96 | 11 |
| td3bc_uvf_seed2 | 2000/2000 | False | 1809 | 60 | 114 | 17 |

## Gráficos

Arquivos PNG para apresentação e PDF/SVG vetoriais para artigo.

![Aprendizado](graficos/01_aprendizado.png)

![Actor e Critics](graficos/02_actor_critics.png)

![Avaliações](graficos/03_avaliacoes.png)

![Desfechos](graficos/04_desfechos.png)

## Interpretação e rastreabilidade

- CSVs em `dados/`; resumos brutos e avaliações em `fontes/`.
- Cada execução tem seu próprio limite de episódios nesta captura; podem avançar durante a leitura das outras.
- Contadores não incluem aquecimento dos Critics nem avaliações.
- Treino com exploração e avaliação determinística estão separados.
- Média móvel usa até 20 episódios anteriores; o começo tem janelas menores.
- Comparações pareadas incluem somente a mesma seed e o mesmo episódio de avaliação.
- Desvios entre seeds finais só são calculados com pelo menos duas seeds completas; ausências não recebem zero.
- O estado legado por execução `interrupted`/`early_abort` é classificador de recuperação; processo ativo é conferido à parte.
- Vídeos são observações contínuas, não escolhidas por sucesso; podem incluir avaliação e resets.
- Quadros em 2D vêm de telemetria UDP real; não são captura da janela 3D nem reexecução de checkpoint.
- Esta coleta não demonstra melhoria ou superioridade UVF. Resultados parciais não garantem estabilidade futura.
- Arquivos científicos divergentes do manifesto: 0.
