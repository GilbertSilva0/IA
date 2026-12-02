# TD3+BC — campanha de 12.000 episódios (computador do Vi)

> **Investigação complementar. Não é o DDPG do artigo.** Os 12.000 episódios são de
> TD3+BC online: 6 execuções × 2.000 (base e uvf × seeds 0, 1 e 2). Todas partem do Actor
> BC16, que imita o UVF clássico. Os resultados do DDPG estão em [`../ddpg/`](../ddpg/).

- **Onde e quando:** computador do Vi, de 15/11/2026 (23h51, horário de Brasília) a
  17/11/2026, com o mesmo código deste repositório (`src/`, `ddpg/` e os perfis
  `configs/stage23_td3bc_*` são idênticos, byte a byte, aos do pacote executado).
- **Origem destes arquivos:** pacote `TD3BC_RESULTADOS_CIENTIFICOS_12000.zip`
  (SHA-256 `b9f4c2a3…cae1e`), preservado no backup. Os caminhos internos do pacote foram
  mantidos, e cada arquivo confere com o `MANIFESTO_SHA256.csv` original.
- **Leia primeiro:** [`LEIA_ME.md`](LEIA_ME.md), escrito no fim da campanha. Ele traz a
  tabela das execuções, a estrutura do pacote e a queda de energia com a retomada da
  execução base seed 2 (nenhum episódio foi contado duas vezes).

## Resultado

| Execução | Episódios | Contatos no treino | Guarda |
|---|---:|---:|---:|
| td3bc_base_seed0 | 2.000 | 1.788 | 0 |
| td3bc_base_seed1 | 2.000 | 1.847 | 0 |
| td3bc_base_seed2 | 2.000 | 1.853 | 0 |
| td3bc_uvf_seed0 | 2.000 | 1.821 | 0 |
| td3bc_uvf_seed1 | 2.000 | 1.795 | 0 |
| td3bc_uvf_seed2 | 2.000 | 1.809 | 0 |

- Avaliação determinística nos 20 cenários dev20 nos episódios 0, 100, …, 2.000.
- Contato na avaliação final (média de 3 seeds): **95%** (base) e **90%** (uvf).
- 5 de 6 execuções **preservaram** a política pela regra pré-registrada (Etapa 23, §7). O
  `main.py`, opção 5, recalcula essa classificação a partir de `dados/avaliacoes.csv`.
- O shaping UVF (β = 0,01, somado à base) **não melhorou** o resultado.

## Conteúdo

| Caminho | Tipo | Conteúdo |
|---|---|---|
| `01_coleta_final_20261117T073345_942874Z/dados/` | métricas | `episodios.csv` (12.000 linhas de treino), `avaliacoes.csv` (126 avaliações), `avaliacoes_por_cenario.csv` (2.520 linhas), `sondas_actor_critics.csv`, `execucoes.csv`, `medias_desvios_finais.csv`, `comparacao_pareada_mesmo_horizonte.csv` |
| `01_coleta_final_20261117T073345_942874Z/graficos/` | gráficos | `01_aprendizado`, `02_actor_critics`, `03_avaliacoes` e `04_desfechos`, em PNG, PDF e SVG |
| `02_preregistro_e_perfis/pacote_original/` | configurações | perfis das 6 execuções, protocolo, guardas e `STAGE23_PREREGISTRATION.md` |
| `03_documentacao_campanha/` | relatórios | `LEIA_ME.md`, `EVENTOS_OPERACIONAIS.md` (queda de energia), `NOTAS_DE_FORMATO.md` |
| `04_queda_energia_diagnostico/` | relatório | diagnóstico da queda de energia e auditoria do checkpoint usado na retomada |
| `05_retomada_20261116/` | relatório | relatório e diário da retomada |
| `LEIA_ME.md`, `VALIDACAO.json`, `MANIFESTO_SHA256.csv` | integridade | resumo, as 92 verificações do pacote e o SHA-256 de cada arquivo |

**Não incluídos:** checkpoints `.pt` e replay buffers da campanha (ficaram no computador
do Vi; só os manifestos SHA-256 existem), coletas intermediárias e evidências brutas
pré-queda (no backup) e os vídeos, que estão em
[`../../midia/videos/td3bc_vi/`](../../midia/videos/td3bc_vi/).

## Arquivos locais que não vão para o GitHub

Os arquivos abaixo registram caminhos do computador do Vi (com o nome do usuário). Eles
ficam nesta cópia local e no backup, mas o `.gitignore` os exclui da publicação. Nenhum
deles é necessário para as conclusões: os números estão em `dados/*.csv`.

| Caminho (em `resultados/td3bc_vi/`) | Arquivos | Conteúdo |
|---|---:|---|
| `01_coleta_final_20261117T073345_942874Z/fontes/` | 276 | `summary.json` oficial, avaliações (`episode_XXXX.json`), sondas e manifestos dos checkpoints de cada execução |
| `01_coleta_final_20261117T073345_942874Z/proveniencia.json` | 1 | proveniência da coleta final |
| `VALIDACAO.json` | 1 | as 92 verificações do pacote |
| `02_preregistro_e_perfis/` (exceto `pacote_original/`) | 6 | relatório inicial da Etapa 24B, inventários, preflight e testes no computador do Vi |
| `03_documentacao_campanha/` (exceto os três `.md`) | 11 | logs e estado do coletor; scripts que geraram CSVs, gráficos e vídeos |
| `04_queda_energia_diagnostico/` | 2 | relatório do diagnóstico da queda de energia e auditoria do checkpoint |
| `05_retomada_20261116/` | 2 | relatório e diário da retomada |

O resumo da queda de energia e da retomada, sem dados pessoais, está no
[`LEIA_ME.md`](LEIA_ME.md) e em `03_documentacao_campanha/EVENTOS_OPERACIONAIS.md`, que
são publicados.
