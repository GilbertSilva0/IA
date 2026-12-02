# Índice de mídia

Imagens e vídeos **reais** do projeto, com origem e finalidade. Nenhum foi criado ou
editado para a apresentação. O SHA-256 e o tamanho de cada arquivo estão em
[`INDICE.csv`](INDICE.csv) (114 arquivos, 22,6 MB).

## Vídeos — TD3+BC, computador do Vi (`videos/td3bc_vi/`)

- **O que são:** clipes contínuos de 20 s (1280×720, 10 fps) gravados durante a
  campanha de 12.000 episódios. Mostram a **telemetria real** recebida do FIRASim por
  UDP, renderizada em 2D; **não são captura de tela** do simulador.
- **Como foram agendados:** marcos 0, 250, 500, 1.000, 1.500 e 1.900 de cada execução,
  sem escolher sucessos. Podem mostrar treino (com ruído), avaliação e resets. O marco
  é o primeiro clipe disponível a partir do episódio indicado.
- **Arquivos por clipe:** `.mp4`, `.json` (episódios antes/depois, horário e SHA-256 do
  MP4) e `_preview.png` (quadro de prévia). O SHA-256 de cada MP4 foi conferido com o
  registrado no `.json` na hora da gravação.
- **Origem:** pasta `documentacao_td3bc/videos/` do computador do Vi (MP4) e
  `07_videos_metadados/` do pacote `TD3BC_RESULTADOS_CIENTIFICOS_12000.zip` (JSON e PNG).
  A telemetria bruta (`.jsonl`) e os logs do codificador ficaram no backup.
- **Finalidade:** ilustrar o comportamento do TD3+BC na apresentação. Não são
  vídeos do DDPG.

| Execução | Marco | Episódios durante o clipe | Vídeo |
|---|---:|---|---|
| td3bc_base_seed0 | 0 | 199→199 | [`td3bc_base_seed0_marco0000_20261116T031042Z.mp4`](videos/td3bc_vi/td3bc_base_seed0_marco0000_20261116T031042Z.mp4) |
| td3bc_base_seed0 | 250 | 254→259 | [`td3bc_base_seed0_marco0250_20261116T031511Z.mp4`](videos/td3bc_vi/td3bc_base_seed0_marco0250_20261116T031511Z.mp4) |
| td3bc_base_seed0 | 500 | 504→510 | [`td3bc_base_seed0_marco0500_20261116T033644Z.mp4`](videos/td3bc_vi/td3bc_base_seed0_marco0500_20261116T033644Z.mp4) |
| td3bc_base_seed0 | 1000 | 1008→1013 | [`td3bc_base_seed0_marco1000_20261116T041827Z.mp4`](videos/td3bc_vi/td3bc_base_seed0_marco1000_20261116T041827Z.mp4) |
| td3bc_base_seed0 | 1500 | 1504→1507 | [`td3bc_base_seed0_marco1500_20261116T050241Z.mp4`](videos/td3bc_vi/td3bc_base_seed0_marco1500_20261116T050241Z.mp4) |
| td3bc_base_seed0 | 1900 | 1905→1911 | [`td3bc_base_seed0_marco1900_20261116T053723Z.mp4`](videos/td3bc_vi/td3bc_base_seed0_marco1900_20261116T053723Z.mp4) |
| td3bc_base_seed1 | 0 | 9→15 | [`td3bc_base_seed1_marco0000_20261116T090002Z.mp4`](videos/td3bc_vi/td3bc_base_seed1_marco0000_20261116T090002Z.mp4) |
| td3bc_base_seed1 | 250 | 253→256 | [`td3bc_base_seed1_marco0250_20261116T092110Z.mp4`](videos/td3bc_vi/td3bc_base_seed1_marco0250_20261116T092110Z.mp4) |
| td3bc_base_seed1 | 500 | 504→510 | [`td3bc_base_seed1_marco0500_20261116T094826Z.mp4`](videos/td3bc_vi/td3bc_base_seed1_marco0500_20261116T094826Z.mp4) |
| td3bc_base_seed1 | 1000 | 1003→1008 | [`td3bc_base_seed1_marco1000_20261116T104000Z.mp4`](videos/td3bc_vi/td3bc_base_seed1_marco1000_20261116T104000Z.mp4) |
| td3bc_base_seed1 | 1500 | 1506→1512 | [`td3bc_base_seed1_marco1500_20261116T112806Z.mp4`](videos/td3bc_vi/td3bc_base_seed1_marco1500_20261116T112806Z.mp4) |
| td3bc_base_seed1 | 1900 | 1907→1910 | [`td3bc_base_seed1_marco1900_20261116T120235Z.mp4`](videos/td3bc_vi/td3bc_base_seed1_marco1900_20261116T120235Z.mp4) |
| td3bc_base_seed2 | 0 | 8→14 | [`td3bc_base_seed2_marco0000_20261116T152548Z.mp4`](videos/td3bc_vi/td3bc_base_seed2_marco0000_20261116T152548Z.mp4) |
| td3bc_base_seed2 | 250 | 252→257 | [`td3bc_base_seed2_marco0250_20261116T154704Z.mp4`](videos/td3bc_vi/td3bc_base_seed2_marco0250_20261116T154704Z.mp4) |
| td3bc_base_seed2 | 500 | 508→513 | [`td3bc_base_seed2_marco0500_20261116T161232Z.mp4`](videos/td3bc_vi/td3bc_base_seed2_marco0500_20261116T161232Z.mp4) |
| td3bc_base_seed2 | 1000 | 1003→1008 | [`td3bc_base_seed2_marco1000_20261116T165855Z.mp4`](videos/td3bc_vi/td3bc_base_seed2_marco1000_20261116T165855Z.mp4) |
| td3bc_base_seed2 | 1500 | 1513→1518 | [`td3bc_base_seed2_marco1500_20261117T033502Z.mp4`](videos/td3bc_vi/td3bc_base_seed2_marco1500_20261117T033502Z.mp4) |
| td3bc_base_seed2 | 1900 | 1912→1916 | [`td3bc_base_seed2_marco1900_20261117T040922Z.mp4`](videos/td3bc_vi/td3bc_base_seed2_marco1900_20261117T040922Z.mp4) |
| td3bc_uvf_seed0 | 0 | 7→11 | [`td3bc_uvf_seed0_marco0000_20261116T054828Z.mp4`](videos/td3bc_vi/td3bc_uvf_seed0_marco0000_20261116T054828Z.mp4) |
| td3bc_uvf_seed0 | 250 | 252→258 | [`td3bc_uvf_seed0_marco0250_20261116T061031Z.mp4`](videos/td3bc_vi/td3bc_uvf_seed0_marco0250_20261116T061031Z.mp4) |
| td3bc_uvf_seed0 | 500 | 501→505 | [`td3bc_uvf_seed0_marco0500_20261116T063241Z.mp4`](videos/td3bc_vi/td3bc_uvf_seed0_marco0500_20261116T063241Z.mp4) |
| td3bc_uvf_seed0 | 1000 | 1007→1012 | [`td3bc_uvf_seed0_marco1000_20261116T071835Z.mp4`](videos/td3bc_vi/td3bc_uvf_seed0_marco1000_20261116T071835Z.mp4) |
| td3bc_uvf_seed0 | 1500 | 1502→1504 | [`td3bc_uvf_seed0_marco1500_20261116T080601Z.mp4`](videos/td3bc_vi/td3bc_uvf_seed0_marco1500_20261116T080601Z.mp4) |
| td3bc_uvf_seed0 | 1900 | 1903→1908 | [`td3bc_uvf_seed0_marco1900_20261116T084652Z.mp4`](videos/td3bc_vi/td3bc_uvf_seed0_marco1900_20261116T084652Z.mp4) |
| td3bc_uvf_seed1 | 0 | 9→13 | [`td3bc_uvf_seed1_marco0000_20261116T121719Z.mp4`](videos/td3bc_vi/td3bc_uvf_seed1_marco0000_20261116T121719Z.mp4) |
| td3bc_uvf_seed1 | 250 | 257→261 | [`td3bc_uvf_seed1_marco0250_20261116T123801Z.mp4`](videos/td3bc_vi/td3bc_uvf_seed1_marco0250_20261116T123801Z.mp4) |
| td3bc_uvf_seed1 | 500 | 507→512 | [`td3bc_uvf_seed1_marco0500_20261116T125952Z.mp4`](videos/td3bc_vi/td3bc_uvf_seed1_marco0500_20261116T125952Z.mp4) |
| td3bc_uvf_seed1 | 1000 | 1005→1011 | [`td3bc_uvf_seed1_marco1000_20261116T135236Z.mp4`](videos/td3bc_vi/td3bc_uvf_seed1_marco1000_20261116T135236Z.mp4) |
| td3bc_uvf_seed1 | 1500 | 1503→1507 | [`td3bc_uvf_seed1_marco1500_20261116T143922Z.mp4`](videos/td3bc_vi/td3bc_uvf_seed1_marco1500_20261116T143922Z.mp4) |
| td3bc_uvf_seed1 | 1900 | 1903→1908 | [`td3bc_uvf_seed1_marco1900_20261116T151328Z.mp4`](videos/td3bc_vi/td3bc_uvf_seed1_marco1900_20261116T151328Z.mp4) |
| td3bc_uvf_seed2 | 0 | 11→16 | [`td3bc_uvf_seed2_marco0000_20261117T042741Z.mp4`](videos/td3bc_vi/td3bc_uvf_seed2_marco0000_20261117T042741Z.mp4) |
| td3bc_uvf_seed2 | 250 | 252→253 | [`td3bc_uvf_seed2_marco0250_20261117T045104Z.mp4`](videos/td3bc_vi/td3bc_uvf_seed2_marco0250_20261117T045104Z.mp4) |
| td3bc_uvf_seed2 | 500 | 509→515 | [`td3bc_uvf_seed2_marco0500_20261117T051544Z.mp4`](videos/td3bc_vi/td3bc_uvf_seed2_marco0500_20261117T051544Z.mp4) |
| td3bc_uvf_seed2 | 1000 | 1008→1013 | [`td3bc_uvf_seed2_marco1000_20261117T055853Z.mp4`](videos/td3bc_vi/td3bc_uvf_seed2_marco1000_20261117T055853Z.mp4) |
| td3bc_uvf_seed2 | 1500 | 1504→1511 | [`td3bc_uvf_seed2_marco1500_20261117T065009Z.mp4`](videos/td3bc_vi/td3bc_uvf_seed2_marco1500_20261117T065009Z.mp4) |
| td3bc_uvf_seed2 | 1900 | 1908→1914 | [`td3bc_uvf_seed2_marco1900_20261117T072406Z.mp4`](videos/td3bc_vi/td3bc_uvf_seed2_marco1900_20261117T072406Z.mp4) |

## Imagens — UVF clássico (`imagens/uvf_classico/`)

Geradas por `tools/plot_uvf_evaluation.py` na validação do critério de contato físico
(03/11/2026): 30 cenários, 29 contatos, colisão
v1. O número de referência do artigo (**19/20**, colisão v2, os mesmos 20 cenários do
DDPG) está em `resultados/ddpg/uvf_classico/`.

| Arquivo | Finalidade |
|---|---|
| [`rates.png`](imagens/uvf_classico/rates.png) | taxas de contato e de colisão do UVF clássico |
| [`steps_to_physical_contact.png`](imagens/uvf_classico/steps_to_physical_contact.png) | passos até o contato físico |
| [`steps_to_target.png`](imagens/uvf_classico/steps_to_target.png) | passos até o alvo (métrica histórica, < 5 cm) |
| [`trajectories.png`](imagens/uvf_classico/trajectories.png) | trajetórias do UVF clássico nos cenários |
| [`trajectories_until_physical_contact.png`](imagens/uvf_classico/trajectories_until_physical_contact.png) | trajetórias até o contato físico com a bola |
| [`uvf_field.png`](imagens/uvf_classico/uvf_field.png) | campo univetorial (setas) em um cenário de avaliação |

## Gráficos de resultados (fora desta pasta)

Os gráficos ficam junto dos dados que os geraram, para não quebrar as referências dos
scripts de análise.

| Pasta | PNG | Conteúdo |
|---|---:|---|
| `analysis/stage29/figures/` | 7 | análise final do DDPG (Etapa 29), geradas por `stage29_analyze.py`; também em PDF e SVG |
| `resultados/ddpg/graficos/` | 7 | DDPG base × DDPG + UVF: figuras da análise final (cópias de `analysis/stage29/figures/`) |
| `resultados/td3bc_validacao400/analise/` | 8 | TD3+BC, validação de 400 episódios (notebook principal) |
| `resultados/td3bc_vi/01_coleta_final_20261117T073345_942874Z/graficos/` | 4 | TD3+BC, 12.000 episódios: gráficos originais da campanha (computador do Vi) |

**Não há vídeos do DDPG.** A busca por `.mp4`, `.avi`, `.webm`, `.mkv`, `.mov` e `.gif` em todo o
material original encontrou apenas os 36 clipes do TD3+BC acima.
