# TD3+BC — resultados científicos, 12.000 episódios

Cópia somente leitura dos resultados da campanha `stage23-td3bc-online-base-vs-uvf-12k-v1`
(TD3+BC base × UVF, seeds 0/1/2, 2.000 episódios cada), extraída da cópia do computador do Vi
(`Desktop\IA`, idêntica ao `IA.rar`). Sem pesos de redes, replay buffers, vídeos MP4 ou dependências.
Nenhum arquivo original foi alterado; cada cópia foi conferida byte a byte (SHA-256).

## Execuções

| Execução | Status | Episódios | Avaliações | Sucessos | Obstáculos | Paredes | Time limit | Passos | Guarda |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| td3bc_base_seed0 | completed | 2000 | 21 (0–2000) | 1788 | 68 | 140 | 4 | 69191 | 0 |
| td3bc_base_seed1 | completed | 2000 | 21 (0–2000) | 1847 | 46 | 91 | 16 | 78785 | 0 |
| td3bc_base_seed2 | completed | 2000 | 21 (0–2000) | 1853 | 40 | 96 | 11 | 72928 | 0 |
| td3bc_uvf_seed0 | completed | 2000 | 21 (0–2000) | 1821 | 42 | 120 | 17 | 77766 | 0 |
| td3bc_uvf_seed1 | completed | 2000 | 21 (0–2000) | 1795 | 54 | 141 | 10 | 73867 | 0 |
| td3bc_uvf_seed2 | completed | 2000 | 21 (0–2000) | 1809 | 60 | 114 | 17 | 76398 | 0 |

Cada avaliação determinística (ruído 0,0) cobre 20 cenários congelados, nos episódios 0, 100, …, 2.000.

## Estrutura

- `01_coleta_final_20261117T073345_942874Z/` — fotografia final (campanha COMPLETED).
  - `dados/episodios.csv` — 12.000 episódios de treino: recompensa (total/base/UVF), passos, sucesso,
    motivo de término, colisões, perdas do Actor/Critic, Q médio, Q alvo, ruído, distância mínima.
  - `dados/sondas_actor_critics.csv` — 12.000 sondas: Q1/Q2, gap entre Critics, normas de gradiente,
    perda BC, desvio do BC16 (média, p90, fração > 30°), periodicidade.
  - `dados/avaliacoes.csv` (126 linhas) e `dados/avaliacoes_por_cenario.csv` (2.520 linhas) — todas as avaliações.
  - `dados/comparacao_pareada_mesmo_horizonte.csv`, `dados/medias_desvios_finais.csv`, `dados/execucoes.csv`.
  - `fontes/<execução>/` — `summary.json` oficial (episódios, avaliações, guarda, retomada, configuração),
    os 21 `episode_XXXX.json` das avaliações, `stage22_probe.csv`, `runtime.json` e manifestos SHA-256 dos checkpoints.
  - `graficos/` — PNG, PDF e SVG. `MANIFEST.sha256.json` — manifesto original da coleta (conferido: 0 divergências).
- `02_preregistro_e_perfis/` — `pacote_original/docs/STAGE23_PREREGISTRATION.md`, perfis
  `configs/stage23_td3bc_*_v1.json` das seis execuções, guardas, protocolo, preflight e testes.
- `03_documentacao_campanha/` — LEIA_ME, EVENTOS_OPERACIONAIS (queda de energia), NOTAS_DE_FORMATO,
  estado e logs do coletor, scripts `ferramentas/*.py` que geraram CSVs e gráficos.
- `04_queda_energia_diagnostico/` — relatório de diagnóstico, eventos Windows, auditoria do checkpoint e
  evidências oficiais pré-queda (`runs/*/episodes.csv`, `evaluations/*.csv` com trajetórias, `summary.json`,
  `experiment_profile.snapshot.json`, `campaign_journal.jsonl`, `supervisor.log`).
- `05_retomada_20261116/` — relatório da retomada, journal e estado após retomada, prechecks, logs do supervisor.
- `06_supervisao_stage24b/` — instalação, preflight, monitoramento e exportação na máquina do Vi.
- `07_videos_metadados/` — metadados JSON, prévias PNG e logs dos 36 vídeos (MP4 excluídos).
- `VALIDACAO.json` — as 92 verificações executadas e seus resultados.
- `MANIFESTO_SHA256.csv` / `.json` — caminho, tamanho e SHA-256 de cada arquivo do pacote.

## Queda de energia e retomada (base seed 2)

- Antes da queda: 1050 episódios registrados (0–1049), avaliações até 1.000.
- Retomada a partir de `checkpoints/episode_1000.pt`; 50 episódios (1000–1049) refeitos.
- Episódios 0–999 da série final idênticos ao registro pré-queda (exceto `wall_time_s`): True.
- Avaliações 0–1.000 idênticas antes e depois: True.
- Série final sem duplicações (episódios 0–1999 contíguos, 21 avaliações únicas): True.
- Os registros originais dos episódios 1000–1049 estão em
  `04_queda_energia_diagnostico/evidencias_antes_summary/runs/td3bc_base_seed2/`. Não os somar à série final.

## Dados ausentes ou incompletos

- Checkpoints .pt, replay buffers .npz e init (critic_init.pt, actor_best.pt BC16): excluídos por instrução; não existem nesta cópia (apenas manifestos SHA-256 de cada .pt em fontes/*/manifestos_checkpoints).
- Relatório oficial do supervisor (logs/stage23/results/report.md) e results_stage23_20261117_043314.zip: citados em proveniencia.json, NÃO presentes na cópia do computador do Vi.
- Trajetórias passo a passo das avaliações finais (runs/*/evaluations/episode_XXXX.csv) e episodes.csv oficiais pós-campanha: NÃO presentes. Existem apenas no estado pré-queda (04_queda_energia_diagnostico/evidencias_antes_summary/runs/, 5 execuções). Os dados por episódio e por cenário de todas as avaliações estão nos summary.json e episode_XXXX.json da coleta final.
- recovery_archive/20261116_234759 oficial da base seed 2: não presente; o registro original dos episódios 1000–1049 está preservado em 04_queda_energia_diagnostico/evidencias_antes_summary/runs/td3bc_base_seed2/summary.json.
- experiment_profile.snapshot.json: presente só para 5 execuções pré-queda (uvf_seed2 ainda não iniciara). Os perfis versionados das 6 execuções estão em 02_preregistro_e_perfis/pacote_original/configs/ e o SHA-256 do perfil consta em cada summary.json (experiment_profile_sha256).
- Vídeos MP4 e telemetria bruta JSONL (Protobuf base64): excluídos por serem binários pesados; metadados JSON, prévias PNG e logs dos vídeos incluídos.
- Coletas intermediárias (129 fotografias temporais anteriores) não incluídas: são estados parciais; a coleta final contém a trajetória corrente completa. Ver NOTAS: não concatenar coletas.

## Como usar

Use `01_.../dados/*.csv` para gráficos e comparações (é a trajetória corrente, sem duplicatas).
Não concatene coletas nem misture os dados pré-queda com a série final.
