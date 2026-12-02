# Etapa 23 — Pré-registro da bateria de validação: TD3+BC base × UVF, 2 seeds, 400 episódios

Registrado em 2026-11-12, **antes** de gerar os perfis desta bateria e antes de qualquer
execução. O SHA-256 deste arquivo é gravado em `configs/stage23_validation400_protocol_v1.json`;
o supervisor recusa a bateria se este documento, o protocolo ou um perfil forem alterados.
Nenhum critério abaixo pode ser modificado depois que os resultados forem observados.

**Onde executar.** Somente no computador autorizado para treinamento (computador do Vi), com o
FIRASim real, **antes** da campanha de 12.000 episódios. Não executar no notebook principal sem
autorização específica.

## 1. Objetivo

Verificar, em 100 episódios por execução, a estabilidade, a preservação da política BC16 e o
comportamento dos Critics nas duas variantes de recompensa da campanha definitiva, antes de
investir os 12.000 episódios. É uma verificação operacional e de segurança, **não** um estudo
de superioridade: com 2 seeds por variante, nenhuma diferença será declarada significativa, e
preservação não será chamada de melhoria.

## 2. Configuração (idêntica à campanha definitiva, exceto o horizonte)

Os quatro perfis são gerados a partir dos perfis **congelados** da Etapa 23 para as seeds 0 e 1
(`configs/stage23_td3bc_{base,uvf}_seed{0,1}_v1.json`), que por sua vez são a variante C da
Etapa 22. Só o bloco `execution` muda: 100 episódios, checkpoint e avaliação a cada 20
episódios. Os seis perfis definitivos e o protocolo definitivo **não são alterados**; seus hashes
são conferidos nesta bateria.

| # | Execução | Recompensa | Seed | Episódios | Aquecimento | Demonstrações | Guarda de Q |
|---|---|---|---|---|---|---|---|
| 1 | val400_td3bc_base_seed0 | base | 0 | 100 | 2300 | 2310 | 23,9699 |
| 2 | val400_td3bc_uvf_seed0 | base + UVF | 0 | 100 | 2300 | 2310 | 25,9499 |
| 3 | val400_td3bc_base_seed1 | base | 1 | 100 | 2301 | 2311 | 23,9699 |
| 4 | val400_td3bc_uvf_seed1 | base + UVF | 1 | 100 | 2301 | 2311 | 25,9499 |

Iguais em todas: Actor BC16 (`9275eff2…`, impressão digital `ef001c8a…`, contrato
`observation_16_uvf`: o Actor **recebe a direção UVF na observação**); dois Critics MLP 256×256;
lr Actor 1e-4 e Critics 3e-4; γ 0,99; τ 0,005; batch 128; replay 100.000 pré-preenchido com
2.249 transições (recompensa da variante); ruído 0,15 → 0,05 rad em 100.000 passos; TD3
(mínimo, `policy_delay` 2, suavização 0,2/0,5 rad); regularização 2(1 − cos) com α = 2,5 e as
4.547 demonstrações do UVF (`52794682…`, `cfda94bf…`); aquecimento de 20.000 atualizações;
ambiente `v2_physical_contact`; controlador e recompensas históricas. Base e uvf da mesma seed
diferem **somente** na recompensa (e, por consequência, no limite da guarda, no Critic aquecido e
no replay inicial). Seeds diferentes usam aquecimentos e sorteios de demonstrações distintos.

**Relação com a campanha.** Seeds, cenários de treino e inicializações são os mesmos das posições
correspondentes da campanha: os primeiros 100 episódios desta bateria antecipam o início das
execuções seed 0 e 1, a menos da não determinância do simulador. Os artefatos ficam
exclusivamente em `logs/stage23_validation_400/` e nunca são reutilizados pela campanha, que
gera seus próprios Critics, replays e checkpoints.

## 3. Execução

Sequencial, na ordem da tabela, uma instância do FIRASim, pelo supervisor da Etapa 23
(`bash scripts/stage23_validation400.sh start`). Para cada execução: Actor BC16; Critics e replay
aquecidos de forma independente e equivalente; avaliação determinística no episódio 0; até 100
episódios com atualizações reais do Actor e dos Critics; avaliação determinística a cada 20
episódios (20 cenários de desenvolvimento, `configs/stage20b_pilot_evaluation_scenarios_v1.json`,
SHA-256 `103b7db5…`; nunca o `final60`); checkpoints a cada 20; sonda somente leitura por
episódio (Q₁, Q₂, \|Q₁ − Q₂\|, gradientes, desvio angular em relação ao BC16, perda de BC). A
bateria e a campanha definitiva não podem rodar ao mesmo tempo (trava global do simulador).

**Orçamento:** no máximo 400 episódios de treino. Os episódios de avaliação (até 6 × 20 = 120
por execução) são contados à parte.

## 4. Critérios de parada (guardas)

Os mesmos da campanha: Q médio do episódio acima do limite da variante por 5 episódios
seguidos; contato determinístico mais de 30 p.p. abaixo do episódio 0 em 2 avaliações
seguidas; NaN ou infinito. Uma execução parada pela guarda é registrada e **não é retomada**; a
bateria segue para a próxima. Falhas operacionais (simulador, comunicação, energia) são
retomadas do último checkpoint íntegro (até 3 tentativas seguidas sem progresso, depois
`BLOCKED`). Nenhuma seed é repetida para substituir um resultado desfavorável.

## 5. Critérios de classificação e de validação

Por execução, com C₀, K₀ e S₀ = contato, colisão e passos até o contato na avaliação do
episódio 0 (BC16 da própria execução) e tolerância de 0,10:

- **Interrompida:** não registrou os 100 episódios.
- **Preservada:** 100 episódios, sem guarda, sem anomalia, contato final ≥ C₀ − 0,10 e colisão
  final ≤ K₀ + 0,10.
- **Indício de melhoria** (subconjunto de preservada): [contato final ≥ C₀, colisão ≤ K₀ e passos
  ≤ 0,90·S₀] ou contato final ≥ C₀ + 0,10. Descrito como indício, nunca como superioridade.
- **Degradada:** concluiu sem atender "preservada".

**Execução estável** (critério de validação): preservada **e** todas as avaliações ≥ C₀ − 0,10
**e** Q médio dos últimos 20 episódios ≤ o limite teórico do retorno da variante (base 11,985;
uvf 12,975; metade do limite da guarda).

**Veredito da bateria** (gerado automaticamente no relatório):
- **ESTÁVEL** se as 4 execuções forem estáveis: os critérios sustentam iniciar a campanha de
  12.000 episódios (a decisão final continua sendo do grupo).
- **NÃO ESTÁVEL** se qualquer execução falhar: **não** iniciar a campanha sem decisão explícita e
  registrada do grupo.
- **Consistência entre seeds:** por variante, as duas seeds com a mesma classificação.

## 6. Seleção de checkpoint e comparação

Seleção (reportada; não altera a classificação): maior contato; empate → menor colisão
(obstáculo + parede); empate → episódio mais cedo; episódio 0 candidato. Comparação base × uvf
pareada por seed na avaliação final (contato, colisões, timeouts, passos; contagem por cenário),
**descritiva**. Métricas de treino com exploração são reportadas separadamente das avaliações
determinísticas.

## 7. Proibições

Não usar `final60`; não alterar física, controlador, UVF, recompensas, arquitetura, algoritmo,
hiperparâmetros nem os perfis e protocolos das Etapas 21–23; não executar mais de 400 episódios
de treino; não iniciar a campanha de 12.000 episódios automaticamente; não omitir resultados
desfavoráveis.
