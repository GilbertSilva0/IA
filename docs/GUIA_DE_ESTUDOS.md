# Guia de estudos — do VSSS ao DDPG, usando o nosso código

Leia na ordem. Cada seção termina com **"Veja no código"** e **"Teste você mesmo"**,
que apontam para a opção do menu (`python main.py`) onde o assunto aparece com
números reais.

---

## A. O que é futebol de robôs VSSS

**Very Small Size Soccer** (IEEE VSSS):

- dois times de 3 robôs pequenos (cubos de até 7,5 cm) jogam com uma bola de golfe
  laranja;
- o campo tem 1,50 m × 1,30 m;
- uma câmera acima do campo vê tudo, e um computador decide o movimento de cada robô;
- os robôs recebem só a velocidade das duas rodas: são robôs de **tração diferencial**,
  que giram mudando a diferença entre as rodas.

**FIRASim** é um simulador físico 3D dessa modalidade, baseado no grSim e no motor de
física ODE. Ele envia "quadros de visão" pela rede (UDP + Protobuf) e recebe comandos de
roda. No projeto:

- o FIRASim fica em `third_party/FIRASim` e **não foi modificado**;
- o robô usado é o perfil "Parsian": um chassi quadrado de semilado 3,75 cm
  (`config.py:103`);
- o campo nominal é de 1,5 × 1,3 m (`env.py:138–139`), e o ambiente confere essas medidas
  no reset (`env.py:461–464`).

**A tarefa do projeto é uma simplificação do jogo.**

- Um robô azul (o agente) precisa **encostar na bola**.
- Três robôs amarelos servem de obstáculos: são parados no reset (`stop_all`) e não
  recebem comando de movimento, mas podem ser empurrados.
- Os outros dois robôs azuis são desligados e colocados fora do campo (`env.py:311–321`).
- Não há gol, passe nem adversário ativo.

> **Veja no código:** `VSSSNavigationEnv`, docstring em `env.py:127–134`.

---

## B. Qual problema de navegação estamos resolvendo

Dado onde estão o robô, a bola e os 3 adversários, **para que lado o robô deve andar
agora** para chegar à bola sem bater em ninguém nem na parede?

Há duas formas de responder:

1. **Algoritmo de navegação clássico:** uma fórmula geométrica, o **Univector Field
   (UVF)**, calcula a direção. Não aprende nada.
2. **Aprendizado por reforço:** uma rede neural (o Actor do **DDPG**) aprende a escolher
   a direção por tentativa e erro.

**Pergunta científica** (título: *Univector Field como Reward Shaping para Navegação de
Robôs Móveis com Aprendizado por Reforço Profundo no VSSS*): usar o UVF para **dar
recompensa** ao DDPG ajuda o robô a aprender a navegar?

Três políticas são comparadas, nos **mesmos 20 cenários** de teste:

| Política | Aprende? | Recompensa |
|---|---|---|
| UVF clássico | não | não usa |
| DDPG base | sim | progresso até a bola |
| DDPG + UVF | sim | Eq. 2: quanto a velocidade segue o UVF |

O **sucesso** é o contato físico do chassi com a bola (`oriented_square_circle_contact`).

> **Teste você mesmo:** opção 1 do `main.py`, passo E. Mostra por que "chegar a menos de 5 cm" não
> serve como critério: o contato frontal acontece a 5,9 cm entre os centros.

---

## C. Como funciona o Univector Field

Um **campo univetorial** dá, para cada ponto do campo, um vetor de comprimento 1: a
direção a seguir. O robô "segue as setas". No código, `UnivectorField.direction`
(`uvf.py:204`) monta esse vetor em três etapas.

1. **Ir até o alvo (move-to-goal).** Duas espirais hiperbólicas, uma horária e uma
   anti-horária, ficam ao lado da bola (`uvf.py:76–123`).
   - Longe da bola, as setas fazem uma curva suave.
   - Perto, convergem para a bola chegando pela orientação final desejada
     (`target_heading_rad = 0`, aproximação pelo lado +x).
2. **Evitar o obstáculo mais próximo.**
   - O obstáculo é "deslocado" pela velocidade relativa (obstáculo virtual, Eq. 5,
     `uvf.py:184`).
   - Calcula-se uma direção de fuga: repulsão + uma componente tangencial para contornar.
     **A componente tangencial é uma extensão nossa**, declarada em `uvf.py:132–137`.
3. **Misturar as duas** com um peso gaussiano w (Eq. 6, `uvf.py:174`).
   - Longe do obstáculo, w ≈ 0: só vai ao alvo.
   - A menos de 10,7 cm, w = 1: só desvia.
   - A mistura é feita nos ângulos, por interpolação circular (`uvf.py:248–249`).

**Exemplo** (cenário `clear_line-000`):

- o adversário mais próximo está a 26,7 cm;
- w = exp(−½·((0,267 − 0,107)/0,0457)²) ≈ 0,002;
- a direção final é −128,7°, quase igual ao move-to-goal (−128,8°).

**Onde o UVF aparece no projeto** (isso cai na defesa):

1. **Na observação dos dois braços:** s[8], s[9] (`env.py:243–244`).
2. **No controlador dos dois braços:** perto de adversários, o avanço cai até 20%
   (`env.py:650–655`).
3. **Na recompensa, só no braço UVF:** `uvf_reward` (`env.py:696–704`).
4. **Como política pronta:** UVF clássico, `UVFPolicy` (`policy.py:17`).

Os dois braços DDPG veem o UVF (itens 1 e 2). O experimento mede só o efeito do item 3,
**o termo de recompensa**.

> **Teste você mesmo:** opção 1, passo B. O menu desenha o campo em setas com o UVF real:
> R é o robô, B a bola e X os adversários.

---

## D. O que é aprendizado por reforço

| Termo | Significado | No nosso código |
|---|---|---|
| Agente | quem decide | `DDPGAgent` (`agent.py:36`) |
| Ambiente | o mundo | `VSSSNavigationEnv` + FIRASim |
| Estado s | o que o agente vê | 16 números (`env.py:230`) |
| Ação a | o que o agente faz | 1 ângulo em [−π, π] |
| Recompensa r | nota de cada passo | `base_reward` + `uvf_reward` |
| Episódio | do reset até contato, colisão, parede ou 600 passos | `train_episode` (`training.py:51`) |
| Retorno | soma das recompensas futuras, descontadas por γ = 0,99 | `G = r₀ + 0,99·r₁ + 0,99²·r₂ + …` |
| Política π | regra que leva estado → ação | o Actor |
| Q(s, a) | retorno esperado ao fazer a em s e seguir π depois | o Critic |

O ciclo de um passo é `s → a → (FIRASim anda 0,1 s) → r, s'`, repetido até o episódio
acabar.

O agente não recebe a "resposta certa", como no aprendizado supervisionado. Recebe só a
nota r e precisa descobrir quais ações levam a notas altas **no futuro**. Por isso existe
o desconto γ: uma recompensa daqui a 100 passos vale 0,99¹⁰⁰ ≈ 0,37 de uma recompensa
agora.

**Dois tipos de término** (importante no Bellman):

- **`terminated`** (contato, colisão, parede): o episódio acabou de verdade. Não há
  futuro.
- **`truncated`** (600 passos): o episódio foi cortado pelo relógio. O futuro existiria,
  então ainda conta (`agent.py:113–117`).

---

## E. Como o DDPG funciona neste projeto

DDPG = *Deep Deterministic Policy Gradient* (Lillicrap et al., 2016). É feito para ações
**contínuas**, como um ângulo. Tem quatro peças.

### E.1 Actor μ(s): quem decide

- Rede 16 → 256 → 256 → 1.
- Saída `π·tanh(z)`: sempre um ângulo válido (`networks.py:34`).
- **Exemplo** (ep. 60): z = −1,2027 → a = −150,2°.
  - O FIRASim registrou −150,2° como primeira ação nesse cenário, na avaliação
    histórica (opção 3 (ou 2, para o base), seção C).
  - Nos 20 cenários, a diferença mediana foi de 0,01°.

### E.2 Critic Q(s, a): quem avalia

- Rede 17 → 256 → 256 → 1.
- Diz quanto retorno espera de uma ação.
- **Exemplo:** para o mesmo estado, a opção 3 (ou 2, para o base) (seção D) mostra Q para 25 ângulos. O
  Actor aprende a escolher ângulos de Q alto.

### E.3 Replay buffer: a memória

- Cada passo (s, a, r, s', terminated, truncated) é guardado (`replay_buffer.py:47`).
- Para aprender, sorteiam-se 128 passos quaisquer (`replay_buffer.py:80`).
- Assim o agente reaproveita experiências antigas e não aprende só com passos seguidos,
  que são muito parecidos entre si.
- No ep. 60 do UVF, o checkpoint guarda **8.957 transições reais** do FIRASim.

### E.4 Redes-alvo: estabilidade

O Critic aprende a prever y = r + γ·Q(s', μ(s')). Mas y depende do próprio Critic: é
como correr atrás da própria sombra. Por isso usam-se **cópias lentas**, μ' e Q'
(`agent.py:57–60`), que andam só 0,5% por atualização (τ = 0,005, `agent.py:26`).

### E.5 O passo de aprendizado, `update` (`agent.py:119–146`)

1. Sorteia 128 transições.
2. **Alvo:** y = r + 0,99 · (1 − terminated) · Q'(s', μ'(s')).
   - Exemplo real: y = 0,005 + 0,99 · 11,566 = 11,455.
3. **Critic:** minimiza (Q(s,a) − y)².
   - Exemplo: Q = 11,872, erro de +0,417.
4. **Actor:** minimiza −Q(s, μ(s)), ou seja, muda os pesos para o Critic dar nota maior
   à ação escolhida.
5. **Redes-alvo:** θ' ← 0,995·θ' + 0,005·θ.

### E.6 Exploração

- Nos primeiros 256 passos, ações aleatórias.
- Depois, ação do Actor + ruído gaussiano. O σ cai de 0,5 a 0,05 rad em 100.000 passos
  (`ddpg/config.py:69`).
- No fim do treino do UVF (35.531 passos), σ ainda era 0,34 rad.

### E.7 Treino × avaliação

| | Treino | Avaliação |
|---|---|---|
| Ruído | sim | não |
| Cenários | aleatórios | 20 fixos |
| Replay e update | sim | não |

O "desempenho" relatado é o da **avaliação** (`evaluation.py:22`), feita a cada 20
episódios. A função confere ao final que não mudou os pesos (`evaluation.py:148–154`).

> **Teste você mesmo:** opção 3 (ou 2, para o base). Cada seção (A a I) corresponde a uma peça acima, com o
> checkpoint verdadeiro, e o SHA-256 do arquivo é conferido antes e depois.

---

## F. O que muda com a recompensa UVF

| | DDPG base | DDPG + UVF |
|---|---|---|
| Nota por passo | quanto **encurtou a distância** até a bola | quanto a **velocidade seguiu a seta do UVF** |
| Tamanho típico | < 0,05 por passo | até ±0,96 por passo |
| Contornar um obstáculo | pode **aumentar** a distância e dar nota negativa | dá nota positiva se o robô segue o campo, que já contorna |
| Ficar parado | −0,01 | −0,01 |
| Terminais | +10 / −10 / −10 | +10 / −10 / −10 |

**Intuição.** O progresso só diz "mais perto" ou "mais longe". O UVF diz **qual
direção** é boa em cada ponto, inclusive desviando. É uma "dica" densa sobre a trajetória.

**O que aconteceu** (seed 0, mesmos pesos iniciais e mesmos cenários):

| Episódio | Base (contatos em 20) | UVF (contatos em 20) |
|---:|---:|---:|
| 0 | 0 | 0 |
| 20 | 2 | 2 |
| 40 | 0 | **13** |
| 60 | 2 | **16** |
| 80 | 1 | 12 |
| 100 | 0 | 9 |
| 200 | — (parou no 107) | 5 |

- O base aprendeu a **não bater**: trocou paredes por timeouts (13–15/20 nos episódios
  80–100).
  - Ficou quase parado, oscilando no lugar (Etapa 25B: mediana de 0,015–0,017 m/s).
  - Como o tempo esgotado não é punido, parar custa ~−1 descontado; colidir custa −10.
- O UVF aprendeu a **chegar à bola** cedo, depois **degradou**.
  - Ao mesmo tempo, o Q subiu sem parar (até ~22) e o erro do Critic triplicou.
  - Isso é **co-ocorrência**, não causa comprovada.

**Cuidado:** a escala da Eq. 2 é ~20× maior que a do progresso. Retornos e Q **não são
comparáveis** entre os braços; compara-se a **taxa de contato**.

> **Teste você mesmo:** opção 1, passo D, mostra as duas recompensas para os mesmos
> movimentos. A opção 3 (ou 2, para o base), seção F, recalcula as recompensas de todas as transições
> gravadas e mostra que batem com `rewards.py`.

---

## G. O que é o TD3+BC e por que foi investigado

**História:**

1. **Etapa 19B:** treinou-se um Actor por imitação do UVF, o **BC16** (Behavior Cloning
   com 16 entradas). Ele copia o UVF quase perfeitamente, porque recebe a direção UVF na
   entrada.
2. **Etapa 21:** o DDPG começou do BC16, com uma política já boa. Nas 6 execuções, o DDPG
   **perdeu** essa política. Todas foram paradas pela guarda de Q entre os episódios 105
   e 163.
3. **Etapa 22:** a pergunta passou a ser "como **preservar** a política?". Foram testadas
   3 variantes:
   - **A**, DDPG com menos ruído e lr menor: parada pela guarda;
   - **B**, TD3: degradou (100% → 55%);
   - **C**, TD3+BC online: **preservou** (95% → 95%).
4. **Etapa 23:** a variante C rodou em escala: 3 seeds × 2 recompensas × 2.000 episódios
   = **12.000 episódios**.

**O que é o TD3.** Um DDPG com três correções (Fujimoto et al., 2018), em `td3.py:159`:

- dois Critics, usando o **menor** dos dois no alvo, o que reduz a superestimação de Q;
- Actor atualizado a cada 2 passos;
- ruído no alvo.

**O que é o "+BC".** O Actor também é treinado para ficar perto das ações do UVF
especialista: `−λ·Q + 2(1 − cos(μ(s_d) − a_d))`, em `td3.py:224–237`.

**Resultado** (opção 5):

- 5 de 6 execuções ficaram "preservadas" pela regra pré-registrada;
- médias finais: 95% (base) e 90% (UVF);
- acrescentar o shaping UVF **não melhorou**.

**Por que isso NÃO é resultado do DDPG:**

- o algoritmo é outro (2 Critics e termo de imitação);
- o Actor começa sabendo navegar (BC16);
- a recompensa UVF é outra (β = 0,01, somada).

A pergunta respondida é "preservação de uma política boa", não "aprender do zero".

---

## H. O que os resultados realmente demonstram

Pode afirmar:

1. Com seed 0, os mesmos pesos iniciais e os mesmos cenários de treino, o **DDPG + UVF
   (Eq. 2) aprendeu a alcançar a bola muito antes** que o DDPG base: 13–16/20 nos
   episódios 40–60, contra 0–2/20.
   - McNemar pareado por cenário: p entre 0,0002 e 0,004 nos episódios 40–100.
2. A vantagem **não foi estável**: 16/20 no episódio 60 e 5/20 no 200. 12 dos 16 cenários
   resolvidos no pico se perderam (p = 0,003), em todas as categorias.
3. Nenhum DDPG superou o **UVF clássico** (19/20).
   - O melhor DDPG + UVF (16/20) não difere de forma detectável (p = 0,375), mas foi
     escolhido nos mesmos cenários em que foi medido: estimativa otimista.
   - O final (5/20) é pior (p = 0,0001).
4. O **TD3+BC** a partir do BC16 **preservou** a política por 2.000 episódios. O shaping
   UVF não trouxe ganho nesse cenário.

---

## I. Limitações que precisam ser ditas

1. **Uma seed por braço** no DDPG. Os testes estatísticos comparam políticas nos
   cenários; não generalizam para outras inicializações.
2. **Orçamento curto.** O base parou no episódio 107, por decisão operacional (tempo de
   execução, não guarda). O UVF fez 200 dos 2.000 planejados. Não há resultado em 2.000
   episódios; projeções foram rejeitadas (Etapa 29, `EXPLORATORY_SCENARIOS_ONLY`).
3. **Só cenários de desenvolvimento** (dev20), também usados para escolher o melhor
   checkpoint. O conjunto reservado não foi usado.
4. **UVF nos dois braços** (observação e controlador). O efeito medido é o do termo de
   recompensa, não o do UVF como um todo.
5. **Diferenças em relação ao artigo** (PR-24C §4–§6):
   - sucesso por contato físico, em vez de "< 5 cm";
   - Eq. 2 no lugar do progresso;
   - terminais ±10 e c = 0,01 ainda "a verificar no artigo";
   - τ, warmup e agenda do ruído escolhidos pelo projeto;
   - observação sem normalização.
6. **Simulador em tempo real, não determinístico:** cada passo dura 96–112 ms simulados.
7. **Problemas conhecidos e mantidos por fidelidade ao método:**
   - costura ±π na ação;
   - Critic único sem calibração;
   - timeout sem penalidade.
8. **A degradação do UVF não foi explicada.** Só se observou que ela coincide com a
   subida do Q.

---

## Glossário rápido

- **Bootstrap:** usar a própria estimativa Q(s') para formar o alvo de Q(s).
- **Checkpoint:** arquivo `.pt` com pesos, otimizadores, replay e contadores.
- **Off-policy:** aprende com dados gerados por outra política; aqui, as ações antigas
  com ruído guardadas no replay.
- **Reward shaping:** acrescentar ou trocar termos da recompensa para guiar o
  aprendizado.
- **SAT:** teste dos eixos separadores, usado para detectar colisão entre quadrados
  girados.
- **McNemar:** teste para duas políticas avaliadas nos mesmos cenários; olha só os
  cenários em que elas discordam.
- **Wilson:** intervalo de confiança para proporções; funciona bem com n = 20.
