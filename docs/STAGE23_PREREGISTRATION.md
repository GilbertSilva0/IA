# Etapa 23 — Pré-registro: TD3+BC online com recompensa base × base + shaping UVF (12.000 episódios)

Registrado em 2026-11-12, **antes** de gerar os perfis definitivos e de qualquer execução
da campanha. O SHA-256 deste arquivo é gravado em `configs/stage23_protocol_v1.json`. O
executor (`tools/stage23_orchestrator.py`) e o preflight recusam a campanha se este documento,
o protocolo ou qualquer perfil forem alterados. Nenhum critério abaixo pode mudar depois
que os resultados forem observados.

## 1. Base científica

- Etapa 21: DDPG original (base e + shaping UVF, seeds 0–2, Actor BC16) degradou nas seis
  execuções. Todas foram paradas pela guarda de Q, e o melhor checkpoint foi o episódio 0.
- Etapa 22 (pilotos pré-registrados, seed 2202, 100 episódios, recompensa base): A (DDPG
  estabilizado) foi interrompida; B (TD3) degradou; C (TD3 com regularização periódica por
  demonstrações do UVF, adaptação online inspirada no TD3+BC) **preservou** a política
  (95% → 95%) e foi a única elegível para uma campanha maior (critério 9.6).
- Esta etapa compara **duas configurações de C**, que diferem intencionalmente **apenas no
  reward shaping UVF**.

**Inicialização declarada.** O Actor inicial é o BC16 (Etapa 19B): Behavior Cloning do UVF
especialista, com contrato `observation_16_uvf`. **A observação de 16 valores inclui
explicitamente a direção do UVF** (índices 8 e 9). Portanto, as duas variantes partem de uma
política que já imita o UVF e recebe a direção UVF como entrada, e a regularização puxa para
as demonstrações do UVF. Isso vale igualmente para as duas variantes e precisa constar de
qualquer apresentação dos resultados.

## 2. Pergunta

Partindo do mesmo Actor BC16 e com a mesma regularização por demonstrações, acrescentar o
shaping UVF (`uvf_v2_beta_0_01`, β = 0,01) à recompensa base muda a navegação aprendida
(contato, colisões, timeouts, passos até a bola) e a estabilidade do treinamento?

A comparação central do artigo (UVF clássico × DDPG sem shaping × DDPG com shaping) foi
executada na Etapa 21 e **não é substituída**. Esta é uma comparação complementar, com
TD3+BC online, e deve ser apresentada assim.

## 3. Elementos congelados (idênticos aos da variante C da Etapa 22)

| Elemento | Valor (origem) |
|---|---|
| Actor inicial | BC16 `logs/stage19b_bc/training/bc16_round0/actor_best.pt`, SHA-256 `9275eff2…e9ee`, impressão digital `ef001c8a…c53c2` |
| Observação / ação | `observation_16_uvf` (16 valores, sem normalização) / `absolute_heading_radians` em (−π, π) por `π·tanh` |
| Ambiente | `vsss_navigation_env_v2_physical_contact_stage18`, colisão `v2_physical_contact`, tolerância 0,0002 m, 600 passos, 0,1 s |
| Arquitetura | Actor e 2 Critics MLP 256×256 ReLU |
| lr Actor / Critics | 1e-4 / 3e-4 |
| γ, τ, batch, replay | 0,99; 0,005; 128; 100.000 |
| Exploração | gaussiana 0,15 → 0,05 rad em 100.000 passos |
| TD3 | alvo pelo mínimo de 2 Critics; `policy_delay` 2; suavização σ 0,2 rad, corte 0,5 rad |
| Regularização | −λ·mean Q₁(s,π(s)) + mean 2(1 − cos(π(s_d) − a_d)), λ = 2,5 / mean\|Q₁\| |
| Demonstrações | 4.547 transições de treino do BC16 (`pilot_expert` + `full_expert`, só episódios do especialista com contato), minibatch 128 a cada atualização do Actor |
| Replay inicial | 2.249 transições `warmup_train` de `data/stage20b/warmup_transitions_v1.npz` (com a recompensa da variante) |
| Aquecimento dos Critics | 20.000 atualizações com o Actor congelado, regra do Critic do TD3 (`tools/stage22_prepare_initialization.py`) |
| Recompensa base | `base_original` (sucesso +10, colisão/fora −10, progresso ×1, penalidade 0,01 por passo) |
| Shaping UVF | `uvf_v2_beta_0_01`: β = 0,01, penalidade relativa 0,01, vmax 0,5 m/s (o mesmo da Etapa 21) |
| Cenários de avaliação | `configs/stage20b_pilot_evaluation_scenarios_v1.json` (20 cenários de desenvolvimento) |
| Guardas | `configs/stage20b_guard_base_v1.json` (Q > 23,9699) e `configs/stage20b_guard_uvf_v1.json` (Q > 25,9499): 5 episódios seguidos; contato > 30 p.p. abaixo do episódio 0 em 2 avaliações seguidas |
| Seleção de checkpoint | maior contato; empate → menor colisão (obstáculo + parede); empate → episódio mais cedo; episódio 0 candidato |

## 4. Parâmetros novos desta etapa (fixados aqui, antes de qualquer execução)

| Parâmetro | Valor | Justificativa técnica |
|---|---|---|
| Variantes | `base` e `uvf` | O objeto da comparação. A recompensa é o único fator manipulado. |
| Seeds de treino | 0, 1, 2 | As mesmas da Etapa 21. O namespace de cenários de treino (`10.000.000 + seed·100.000 + episódio`) fica idêntico entre as variantes da mesma seed e entre as Etapas 21 e 23. |
| Episódios por execução | 2.000 (total 12.000) | Orçamento definitivo do projeto (Etapa 21). |
| Seed do aquecimento | 2300 + seed | Compartilhada por base e uvf da mesma seed (pareamento) e distinta entre seeds (independência), como na política da Etapa 21 (2100 + seed). |
| Seed do sorteio das demonstrações | 2310 + seed | Mesmo pareamento e independência. Na Etapa 22 era um valor fixo (2203) porque havia uma só seed. |
| Checkpoints e avaliações | a cada 100 episódios + episódio 0 | Frequência validada da Etapa 21 para execuções de 2.000 episódios (21 avaliações × 20 cenários = 420 episódios de avaliação por execução, contados à parte do orçamento). A frequência de 20 da Etapa 22 multiplicaria por 5 o custo de avaliação. |
| Guarda de Q por variante | base 23,9699; uvf 25,9499 | 2 × o limite teórico do retorno de cada recompensa (configurações da Etapa 20B/21). É a única diferença derivada da recompensa, além do Critic aquecido e do replay inicial. |
| Seed da sonda | 2304 | Só diagnóstico, somente leitura. |
| Recuperação operacional | até 3 tentativas consecutivas sem progresso por execução | Distingue queda transitória (simulador, comunicação, energia) de bloqueio persistente. Ver seção 6. |

## 5. Condições de equivalência (verificadas automaticamente)

Para cada seed, base e uvf compartilham: Actor inicial; demonstrações e seed de sorteio;
arquitetura e hiperparâmetros (blocos `ddpg` e `algorithm` idênticos); ambiente e contrato;
blocos `reward` idênticos (a variante só liga ou desliga o shaping); seed de treino, cenários
de treino e seed de aquecimento; dataset e número de atualizações do aquecimento; orçamento,
frequência de checkpoint e de avaliação; cenários de avaliação; regras de seleção e de guarda.
Diferem só em `execution.variant` (recompensa), no limite de Q da guarda (derivado da
recompensa) e, por consequência, no Critic aquecido e no replay pré-preenchido. Entre seeds,
nenhuma execução usa Critic, replay, otimizador ou checkpoint de outra.

## 6. Política operacional (pré-registrada)

- Ordem sequencial: base 0, uvf 0, base 1, uvf 1, base 2, uvf 2. Uma instância do FIRASim.
- **Parada científica (guarda)**: a execução é registrada como `stopped_by_guard`, **não é
  retomada** e a campanha segue para a próxima posição. Os episódios não executados contam
  como "não executados por parada da guarda".
- **Falha operacional** (simulador, comunicação, processo encerrado, energia): retomada
  automática a partir do último checkpoint íntegro, sem contar episódios duas vezes (os
  episódios posteriores ao checkpoint são arquivados em `recovery_archive/`). Se a falha
  ocorrer antes da avaliação do episódio 0, o diretório parcial é preservado com outro nome
  e a execução recomeça do zero, para não perder a referência BC16. Depois de 3 tentativas
  consecutivas sem progresso de episódio, a campanha entra em `BLOCKED`, registra a causa e
  para, sem fingir continuidade.
- **Parada solicitada** (`stop`): termina o episódio atual, salva checkpoint e não inicia
  nova execução. `resume` continua do ponto salvo.
- A campanha pode terminar antes de 12.000 episódios (paradas da guarda ou bloqueio). O
  resumo distingue episódios planejados, executados e não executados, com o motivo.

## 7. Análise pré-registrada

Por execução: contato determinístico no episódio 0 (C₀), na avaliação final e no checkpoint
selecionado; colisões com obstáculo e parede; timeouts; passos até o contato; retorno; Q e
métricas dos Critics (sonda); desvio angular em relação ao BC16; eventos da guarda.
Classificação de cada execução com os critérios da Etapa 22, aplicados ao horizonte de 2.000
episódios (tolerância de 10 p.p.): **interrompida** (não registrou os 2.000 episódios),
**preservada** (2.000 episódios, sem guarda, contato final ≥ C₀ − 0,10 e colisão final
≤ K₀ + 0,10), **indício de melhoria** (preservada e [contato ≥ C₀, colisão ≤ K₀ e passos
≤ 0,90·S₀] ou contato ≥ C₀ + 0,10) e **degradada** (concluiu sem preservar).

Comparação primária: contato na **avaliação final** (episódio 2.000 ou a última disponível,
identificada), base × uvf, pareada por seed: diferença por seed, média e desvio padrão por
variante (n = 3) e contagem pareada por cenário (contato só em base × só em uvf).
Secundárias: checkpoint selecionado, colisões, timeouts, passos e Q. Com n = 3 seeds e 20
cenários de desenvolvimento, os resultados são **descritivos**. Nenhuma afirmação de
superioridade será feita sem a avaliação final no conjunto reservado, que exige congelamento
dos checkpoints e nova autorização. Execuções interrompidas são identificadas como tais e
nunca contadas como completas.

## 8. Proibições

Não usar `final60` durante o treinamento; não alterar a física, o controlador, o UVF, as
recompensas, a arquitetura, o algoritmo nem os perfis históricos; não executar instâncias
paralelas do FIRASim; não retomar uma execução parada pela guarda; não repetir uma execução
para substituir resultado desfavorável; não acrescentar seeds.
