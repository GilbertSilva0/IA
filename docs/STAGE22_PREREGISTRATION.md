# Etapa 22 — Pré-registro: estabilização do DDPG e estudos complementares com TD3 e TD3+BC

Registrado em 2026-11-12, **antes** da implementação das variantes e antes de qualquer
piloto. O SHA-256 deste arquivo é gravado em `configs/stage22_protocol_v1.json`, e o
executor dos pilotos recusa rodar se este documento ou o protocolo forem alterados.
Nenhum critério abaixo pode ser modificado após a observação de resultados; desvios
inevitáveis serão registrados como desvios, com justificativa, no relatório de resultados.

## 1. Contexto e escopo

A Etapa 21 executou seis treinamentos DDPG (base e base + shaping UVF, seeds 0–2) a partir
do Actor BC16. As seis execuções foram interrompidas pela guarda de Q (episódios 105–163).
O melhor checkpoint de todas foi o episódio 0 (contato determinístico ≈ 98%), e o contato
no último checkpoint foi ≈ 8% (base) e ≈ 7% (UVF).

Esta etapa é **exploratória**. Ela investiga quais intervenções impedem a degradação da
política BC16 durante o aprendizado por reforço. Os resultados não podem estabelecer
superioridade estatística: há uma seed por variante e 20 cenários de avaliação.

A comparação científica original do artigo (UVF clássico × DDPG sem shaping × DDPG com
shaping) já possui resultados na Etapa 21 e **não é substituída**. TD3 e a variante com
regularização por demonstrações são **estudos complementares de estabilidade**, e não o
método originalmente proposto.

## 2. Perguntas e hipóteses

| # | Pergunta | Hipótese registrada |
|---|---|---|
| Q1 | Ajustes pequenos no DDPG (ruído 0,15 rad e lr do Critic 3e-4) preservam a política? | H1: reduzem a velocidade de degradação, mas não garantem preservação em 100 episódios. |
| Q2 | Dois Critics (TD3) reduzem a superestimação de Q? | H2: o Q médio de B fica abaixo do de A nos mesmos episódios. |
| Q3 | A regularização por demonstrações preserva a navegação? | H3: C preserva o contato determinístico dentro de 10 p.p. do BC16. |
| Q4 | Se houver melhoria, ela vem do aprendizado ou só da preservação do BC16? | H4: espera-se preservação, não melhoria; melhoria exige o critério da seção 9.3. |

Estabilidade não é melhoria. Uma política que mantém o desempenho inicial sem melhorá-lo
será descrita como **preservada**, nunca como aperfeiçoada.

## 3. Elementos comuns a todas as variantes (não alterados)

- Ambiente `vsss_navigation_env_v2_physical_contact_stage18`, colisão `v2_physical_contact`,
  tolerância 0,0002 m, `max_steps` 600, intervalo de controle 0,1 s.
- Observação `observation_16_uvf` (16 valores, sem normalização) e ação unidimensional
  `absolute_heading_radians` em (−π, π), produzida por `π·tanh`.
- Controlador diferencial, critério de sucesso `oriented_square_circle_contact_v1`,
  prioridade de terminação e semântica de timeout: iguais à Etapa 21.
- **Recompensa**: `base_original` em todas as variantes (sem shaping UVF). Justificativa:
  isolar o efeito do algoritmo; o efeito do shaping já foi medido na Etapa 21.
- Arquitetura: Actor e Critic(s) MLP 256×256 ReLU, idênticas às históricas.
- Actor inicial: BC16, `logs/stage19b_bc/training/bc16_round0/actor_best.pt`
  (SHA-256 `9275eff2…e9ee`, impressão digital dos pesos `ef001c8a…c53c2`).
- Replay pré-preenchido com as 2.249 transições `warmup_train` de
  `data/stage20b/warmup_transitions_v1.npz` (recompensa base), como nas Etapas 20B/21.
- Critic(s) aquecido(s) com o Actor congelado: 20.000 atualizações, seed de aquecimento
  2201, mesmo dataset e ordem; cada variante usa a sua própria regra de atualização do
  Critic e a sua própria taxa de aprendizado (A: metade-Critic do DDPG; B e C: metade-Critic
  do TD3).
- Hiperparâmetros comuns: γ = 0,99, τ = 0,005, batch 128, replay 100.000, lr do Actor 1e-4,
  1 passo de gradiente do Critic por passo de ambiente, `warmup_steps` = `update_after_steps` = 1.

## 4. Variantes (alterações isoladas)

Referência histórica (Etapas 20B/21): DDPG, ruído gaussiano 0,5 → 0,05 rad em 100.000
passos, lr do Critic 1e-3.

### Variante A — DDPG estabilizado (`ddpg_stabilized`)
- Código DDPG histórico **inalterado** (`DDPGAgent`).
- Duas alterações simultâneas: ruído inicial 0,5 → **0,15 rad** (o final continua 0,05 e o
  decaimento continua em 100.000 passos) e lr do Critic 1e-3 → **3e-4**.
- Os efeitos individuais do ruído e da taxa de aprendizado **não** podem ser separados sem
  ablações adicionais, que não fazem parte desta etapa.
- Sem clipping de Q.

### Variante B — TD3 (`td3`)
Hiperparâmetros de A, mais os três mecanismos do TD3 (Fujimoto et al., 2018):
- dois Critics independentes, com inicializações e otimizadores próprios;
- alvo de Bellman com o **mínimo** dos dois Critics-alvo;
- **atualização atrasada** do Actor: a cada 2 atualizações dos Critics (`policy_delay` = 2);
  Actor-alvo e Critics-alvo são atualizados por média móvel (τ) apenas nessas atualizações;
- **suavização da política-alvo**: ruído gaussiano σ = 0,2 rad, cortado em ±0,5 rad,
  somado à ação do Actor-alvo e depois limitado a [−π, π], como no TD3 original.
  - Desvio documentado: o TD3 original define σ = 0,2 e c = 0,5 para ações normalizadas em
    [−1, 1]. Aqui os valores são aplicados em radianos, sem multiplicar por π, porque 0,2·π
    rad seria maior que o próprio ruído de exploração de A.
- Objetivo do Actor: −mean Q₁(s, π(s)), como no TD3.
- Exploração: o mesmo ruído gaussiano de A (0,15 → 0,05 rad).
- O TD3 não é apresentado como o DDPG original.

### Variante C — TD3 com regularização por demonstrações (`td3_bc_online`)
Tudo de B, mais um termo supervisionado no objetivo do Actor, inspirado no TD3+BC
(Fujimoto & Gu, 2021):

  L_actor = −λ · mean_{s∼replay} Q₁(s, π(s)) + mean_{(s_d, a_d)∼demo} 2·(1 − cos(π(s_d) − a_d)),
  com λ = α / mean_{s∼replay} |Q₁(s, π(s))|, sem gradiente através de λ, e α = 2,5.

- **Perda angular periódica**: 2(1 − cos Δ) é a distância de corda ao quadrado no círculo
  unitário. Trata +π e −π como a mesma direção e aproxima Δ² para Δ pequeno, a mesma escala
  da MSE do TD3+BC. Não se usa diferença angular linear.
- **Origem das demonstrações**: as 4.547 transições de *treino* usadas para treinar o BC16,
  vindas de `logs/stage19b_bc/demonstrations/{pilot_expert,full_expert}/transitions.csv`,
  com apenas os episódios do especialista que terminaram em contato (regra da Etapa 19B).
  O rótulo `a_d` é o heading do UVF especialista (`label_heading`).
- **Frequência**: o termo é aplicado em toda atualização do Actor (a cada 2 atualizações
  dos Critics), com um minibatch de demonstrações de 128 amostras, sorteado por um gerador
  próprio de seed fixa e independente do replay.
- **Relação com o objetivo de reforço**: o termo de Q mantém a escala adimensional do
  TD3+BC (λ normaliza pela magnitude de Q). O termo supervisionado puxa a política para o
  UVF especialista. α = 2,5 é o valor padrão publicado e não foi ajustado.
- **Adaptação**: o TD3+BC publicado é um algoritmo *offline*: o termo de BC usa o mesmo
  minibatch do dataset fixo, e os estados são normalizados. Aqui o treinamento é *online*,
  o termo de Q usa o replay (interações próprias) e o termo de BC usa um minibatch separado
  de demonstrações, sem normalizar os estados. Portanto, esta variante é uma **adaptação
  online inspirada no TD3+BC** e não deve ser tratada como equivalente ao algoritmo publicado.
- Esta variante **não** é "DDPG + reward shaping UVF": a recompensa é a base.

## 5. Descontinuidade angular (investigação, sem alterar as variantes)

A ação ±π representa a mesma direção física, mas o Critic recebe o ângulo bruto. Nesta etapa:
- testes de periodicidade documentam que a perda angular trata ±π como iguais e que o Critic
  **não** é periódico por construção;
- a magnitude |Q(s, π) − Q(s, −π)| é medida em estados do replay: nos Critics iniciais, nos
  checkpoints da Etapa 21 (episódio 0 e parada de segurança) e por episódio nos pilotos;
- o efeito sobre os gradientes é registrado como |∂Q/∂a| perto de ±π e como a fração das
  ações do Actor a menos de 0,1 rad de ±π.

A representação da ação **não** é alterada em A, B ou C. Uma representação com seno e
cosseno fica registrada como ablação futura, a ser identificada separadamente.

## 6. Seeds, cenários e orçamento

- Seed de treinamento: **2202**, a mesma para A, B e C. Cenários de treino:
  `reset_seed = 10.000.000 + 2202·100.000 + episódio` (namespace aleatório do ambiente).
- Seed de aquecimento dos Critics: **2201**. Seed do sorteio das demonstrações (C): **2203**.
  Seed da sonda de diagnóstico: **2204**.
- Avaliação determinística (ruído 0): `configs/stage20b_pilot_evaluation_scenarios_v1.json`
  (20 cenários de desenvolvimento, os mesmos das Etapas 20B e 21), após os episódios
  0, 20, 40, 60, 80 e 100. Os 60 cenários finais (`final60`) **não** são usados.
- **Orçamento de treino: no máximo 100 episódios por variante e 300 no total.** Os episódios
  de avaliação determinística (no máximo 6 × 20 = 120 por variante) são contados e
  reportados separadamente.
- Validação curta no FIRASim (antes dos pilotos e fora do orçamento dos pilotos): 2
  episódios de treino da variante A e 2 da variante C, em diretórios `smoke/`. Servem só
  para verificar que o caminho de código funciona no simulador real e não entram em
  nenhuma conclusão.
- Ordem: A → B → C, sequencial. Nenhuma seed adicional. Nenhuma execução é repetida para
  substituir resultado desfavorável. Uma falha de infraestrutura (simulador, comunicação,
  energia) é retomada do último checkpoint íntegro. Episódios refeitos nesse caso são
  reportados explicitamente e não são contados duas vezes.
- Checkpoint a cada 20 episódios. O checkpoint do episódio 0 é preservado como referência.

## 7. Métricas registradas

Por episódio de treino (com exploração), em `episodes.csv`: retorno, passos, término,
contato, colisões com obstáculo e parede, timeout, Q médio do minibatch, alvo médio,
perdas, ruído e distância mínima.

Por episódio, em `stage22_probe.csv` (sonda somente leitura sobre 512 estados do replay,
com gerador próprio, sem consumir o RNG do replay e sem passo de otimizador):
- Q₁ médio e máximo; Q₂ médio, mínimo(Q₁, Q₂) e |Q₁ − Q₂| (TD3);
- norma do gradiente da perda do Critic e do termo de reforço do Actor;
- perda de BC nas demonstrações (calculada em todas as variantes, com otimização só em C);
- desvio angular |wrap(π(s) − π_BC16(s))|: média, p90 e fração acima de 30°;
- periodicidade: média de |Q₁(s, π) − Q₁(s, −π)|, |∂Q₁/∂a| em ±π e fração de ações a menos
  de 0,1 rad de ±π.

Por avaliação determinística: taxa de contato real, colisões com obstáculo e parede,
timeouts, passos até o contato, retorno e progresso (distância mínima). O desempenho de
treino com exploração é sempre reportado separado da avaliação determinística.

## 8. Critérios de interrupção (guarda)

São os da Etapa 20B/21 para a recompensa base (`configs/stage20b_guard_base_v1.json`,
SHA-256 `a454b97c…2a66`), aplicados a todas as variantes:
- Q médio do episódio > 23,9699 (2 × o limite teórico do retorno) por 5 episódios
  consecutivos. No TD3 o Q monitorado é Q₁ no minibatch, a mesma grandeza do DDPG;
- contato determinístico mais de 30 p.p. abaixo da avaliação do episódio 0 em 2 avaliações
  consecutivas;
- NaN ou infinito, corrupção de checkpoint, incompatibilidade de ambiente ou erro de
  comunicação com o simulador interrompem sempre.

A guarda não é desativada para completar o orçamento. Uma parada da guarda é um resultado,
e a causa é registrada.

## 9. Critérios de classificação (aplicados por variante)

Notação: C₀ = taxa de contato na avaliação do episódio 0 (BC16 da própria execução);
K₀ = taxa de colisão (obstáculo + parede) no episódio 0; S₀ = média de passos até o contato
no episódio 0. A **avaliação final** é a do episódio 100.

9.1 **Interrompida**: a guarda ou uma falha não recuperável parou a execução antes de 100
episódios.

9.2 **Preservada**: 100 episódios concluídos, sem evento de guarda e sem anomalia numérica,
**e** contato final ≥ C₀ − 0,10, **e** colisão final ≤ K₀ + 0,10.

9.3 **Indício de melhoria** (subconjunto de preservada): contato final ≥ C₀, colisão
final ≤ K₀ **e** passos até o contato ≤ 0,90 · S₀; **ou** contato final ≥ C₀ + 0,10. Com uma
seed e 20 cenários, isto é descrito como indício e nunca como superioridade.

9.4 **Degradada**: concluiu 100 episódios sem atender a 9.2.

9.5 **Superestimação (pergunta Q2)**: compara-se o Q₁ médio por episódio de B e de A nos
episódios em comum (1..min(n_A, n_B)). B **reduz a superestimação** se a média de B nos
últimos 20 episódios em comum for ≤ 0,75 × a de A, **ou** se A for interrompida pela guarda
de Q e B não. O limite teórico de referência é 11,985 (metade do limite da guarda).

9.6 **Elegível para uma campanha maior**: preservada (9.2), com **todas** as avaliações
≥ C₀ − 0,10, Q médio dos últimos 20 episódios ≤ 11,985 e nenhum evento de guarda. Se mais de
uma variante for elegível, a recomendação é a mais simples (A antes de B antes de C), a menos
que só uma variante mais complexa tenha indício de melhoria (9.3). Uma campanha maior exige
**nova autorização** e não é iniciada automaticamente.

## 10. Seleção de checkpoint

A mesma regra das Etapas 20B/21: entre as avaliações (episódios 0, 20, …, 100), maior taxa
de contato; em empate, menor taxa de colisão (obstáculo + parede); em empate, o episódio
mais cedo. O episódio 0 é candidato. O checkpoint selecionado é **reportado**, mas a
classificação da seção 9 usa a avaliação final, para não premiar a simples
não-atualização da política.

## 11. Procedimento de comparação

1. Cada variante é comparada com o seu próprio episódio 0 (BC16) e com a referência
   histórica da Etapa 21 (base, seeds 0–2).
2. A × B × C: classificação (seção 9), curvas de contato determinístico, Q₁, perda do Critic,
   desvio angular em relação ao BC16 e eventos da guarda, todas nos mesmos 20 cenários e com
   a mesma seed de treino.
3. Comparação pareada por cenário (contato só em X × contato só em Y) na avaliação final.
4. Nenhum teste de significância é aplicado (n = 1 seed). As diferenças são descritivas.

## 12. Proibições

Não usar `final60`; não alterar o ambiente físico, o controlador, as recompensas ou os
perfis e protocolos congelados das etapas anteriores; não sobrescrever checkpoints
históricos; não modificar FHOBots; não iniciar treinamentos de 2.000 episódios nem a
campanha de 12.000; não exceder 300 episódios de treino; não omitir resultados
desfavoráveis; não alterar estes critérios após os pilotos.
