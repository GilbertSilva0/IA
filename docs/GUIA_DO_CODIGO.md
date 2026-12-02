# Guia do código — o que cada arquivo faz, linha por linha

Este guia explica o código **científico verdadeiro** (`academic_ai/src/vsss_ai` e
`academic_ai/ddpg`), na ordem em que os dados passam por ele. Os números de linha
foram conferidos no código atual. A opção 6 do menu (`python main.py`) os recalcula
automaticamente com `ast`, então dá para provar ao professor que estão certos.

Os exemplos numéricos vêm de execuções reais do `main.py`: cenário
`s20b-pilot-dev-clear_line-000` e checkpoint `episode_0060.pt` do DDPG + UVF.

---

## 0. Mapa do fluxo de dados

```
 FIRASim ──UDP──► firasim_client.py ──WorldFrame──► env.py::_observation ──s (16)──┐
                                                        │  └─ uvf.py::direction     │
                                                        │                            ▼
                                  controller.py ◄──a (rumo)── ddpg/networks.py::Actor (+ ruído no treino)
                                        │
                              rodas (esq., dir.)
                                        ▼
 FIRASim ◄──UDP── firasim_client.py::hold_wheels_until_frame (~0,1 s) ──► novo quadro
                                        ▼
       env.py::_termination_reason + rewards.py ──► r, terminated, truncated, s'
                                        ▼
   [TREINO]  replay_buffer.py::add ──► agent.py::update (Critic, Actor, redes-alvo)
   [AVALIAÇÃO] evaluation.py: sem ruído, sem replay, sem update; só conta desfechos
                                        ▼
                   checkpoint.py::save_checkpoint (a cada 20 episódios)
```

| Ordem | Arquivo | Pergunta que responde |
|---:|---|---|
| 1 | [firasim_client.py](../src/vsss_ai/firasim_client.py) | Como conversamos com o simulador? |
| 2 | [env.py](../src/vsss_ai/env.py) | O que é um episódio, um estado, um passo e um término? |
| 3 | [uvf.py](../src/vsss_ai/uvf.py) | Para onde o campo univetorial manda ir? |
| 4 | [controller.py](../src/vsss_ai/controller.py) | Como um ângulo vira velocidade de roda? |
| 5 | [rewards.py](../src/vsss_ai/rewards.py) | Quanto vale cada passo? |
| 6 | [config.py](../src/vsss_ai/config.py) | Onde estão os números do ambiente? |
| 7 | [policy.py](../src/vsss_ai/policy.py) | Como é o UVF clássico, sem aprendizado? |
| 8 | [ddpg/networks.py](../src/vsss_ai/ddpg/networks.py) | Como são o Actor e o Critic? |
| 9 | [ddpg/agent.py](../src/vsss_ai/ddpg/agent.py) | Como o DDPG escolhe ações e aprende? |
| 10 | [ddpg/replay_buffer.py](../src/vsss_ai/ddpg/replay_buffer.py) | Onde ficam as experiências? |
| 11 | [ddpg/config.py](../src/vsss_ai/ddpg/config.py) | Quais são os hiperparâmetros? |
| 12 | [ddpg/training.py](../src/vsss_ai/ddpg/training.py) | Como é um episódio de treino? |
| 13 | [ddpg/evaluation.py](../src/vsss_ai/ddpg/evaluation.py) | Como é uma avaliação? |
| 14 | [ddpg/checkpoint.py](../src/vsss_ai/ddpg/checkpoint.py) | Como os pesos são gravados e carregados? |
| 15 | [ddpg/train.py](../ddpg/train.py) | Qual script rodou os experimentos? |
| 16 | [ddpg/td3.py](../src/vsss_ai/ddpg/td3.py) | O que muda no TD3+BC (complementar)? |

---

## 1. `firasim_client.py` — a ponte com o simulador

1. **Responsabilidade.** Falar com o FIRASim pela rede: receber quadros de visão e
   enviar comandos de roda e de reposicionamento.
2. **Recebe.** Pacotes UDP Protobuf da visão (multicast `224.0.0.1:10002`). Envia
   comandos para `127.0.0.1:20011`.
3. **Faz.** Decodifica o pacote em `WorldFrame`: bola, robôs azuis e amarelos, medidas
   do campo. Descarta quadros repetidos ou antigos.
4. **Devolve.** `WorldFrame` ([linha 75](../src/vsss_ai/firasim_client.py#L75)) com
   `RobotState(x, y, orientation, vx, vy, angular_velocity)`
   ([linha 41](../src/vsss_ai/firasim_client.py#L41)).
5. **Próximo componente.** `env.py` usa o quadro para montar o estado e checar o término.
6. **Funções indispensáveis.**
   - `receive_frame` ([272](../src/vsss_ai/firasim_client.py#L272)): espera um quadro *mais novo* que o último.
   - `hold_wheels_until_frame` ([308](../src/vsss_ai/firasim_client.py#L308)): envia as rodas e
     devolve o primeiro quadro recebido depois de 0,1 s de relógio.
   - `replace` ([199](../src/vsss_ai/firasim_client.py#L199)): reposiciona robôs e bola no reset.
     A visão usa radianos, mas o FIRASim espera graus no reposicionamento; a conversão
     está só aqui (docstring, linhas 1–5).
7. **Onde mostrar.** `hold_wheels_until_frame`, linhas 308–342. O comentário explica que
   o FIRASim não tem um `step()` bloqueante: o passo de 0,1 s é medido no relógio.

> **Treino × avaliação:** idêntico nos dois. O FIRASim roda em tempo real e **não é
> determinístico** (Etapas 25A/26A): o mesmo comando pode dar resultados ligeiramente
> diferentes.

---

## 2. `env.py` — o ambiente Gymnasium `VSSSNavigationEnv`

1. **Responsabilidade.** Transformar o FIRASim em um problema de aprendizado por reforço
   (RL): `reset()` inicia um episódio; `step(ação)` avança 0,1 s e devolve
   `(s', r, terminated, truncated, info)`.
2. **Recebe.** Uma ação de shape `(1,)`: o **rumo absoluto desejado**, em radianos, no
   intervalo [−π, π] ([linhas 198–202](../src/vsss_ai/env.py#L198)).
3. **Faz.** Monta o estado, aciona o controlador, espera o simulador, detecta término e
   calcula a recompensa.
4. **Devolve.** Estado de 16 números, recompensa, `terminated`, `truncated` e o dicionário
   `info` (motivo do término, recompensas separadas, rodas e posições).
5. **Próximo componente.** O agente DDPG (treino ou avaliação).

### 2.1 `_observation` — o estado de 16 números ([linhas 230–251](../src/vsss_ai/env.py#L230))

```python
230 def _observation(self, frame):
231     robot = self._active_robot(frame)          # robô azul 0 (o agente)
232     obstacles = self._obstacle_robots(frame)   # amarelos 0, 1, 2 (adversários)
233     uvf = self._uvf(frame).direction           # vetor unitário do UVF
234     values = [robot.x, robot.y,                # s[0], s[1]  posição (m)
237               sin(θ), cos(θ),                  # s[2], s[3]  orientação sem descontinuidade
239               robot.vx, robot.vy,              # s[4], s[5]  velocidade (m/s)
241               ball.x - robot.x, ball.y - robot.y,  # s[6], s[7] vetor até a bola
243               uvf[0], uvf[1]]                  # s[8], s[9]  direção do UVF
246     for obstacle in obstacles:                 # s[10..15]   vetores até os 3 adversários
247         values.extend((obstacle.x - robot.x, obstacle.y - robot.y))
249     if observation.shape != (16,) or not finite: raise   # contrato verificado
```

- **Por que sen/cos e não θ?** −179° e +179° são quase o mesmo rumo, mas números muito
  diferentes. Com (sen, cos), ficam próximos.
- **Observação sem normalização:** metros, m/s e vetores unitários convivem no mesmo
  vetor (perfil: `"observation_normalization": "none"`).
- **Exemplo real** (cenário `clear_line-000`, opção 1 do menu):
  `s = [+0.343, +0.339, −0.944, −0.329, 0, 0, −0.672, −0.428, −0.625, −0.780, −0.261, +0.057, …]`.
  A bola está a √(0,672² + 0,428²) = 0,797 m. O UVF aponta para −128,7°.

### 2.2 `reset` ([linhas 451–504](../src/vsss_ai/env.py#L451))

- **Treino:** sorteia um cenário aleatório (`_sample_scenario`,
  [260](../src/vsss_ai/env.py#L260)), com a seed `10.000.000 + 100.000·seed + episódio`
  ([training.py:43](../src/vsss_ai/ddpg/training.py#L43)).
  - Margem de 0,15 m das paredes.
  - Robôs a pelo menos 0,25 m entre si; bola a pelo menos 0,35 m do agente.
- **Avaliação:** recebe um cenário fixo por `options["scenario"]` (linha 466).
- `_apply_and_validate_reset` ([401](../src/vsss_ai/env.py#L401)) reenvia o
  reposicionamento até 3 quadros seguidos ficarem dentro das tolerâncias. As tolerâncias
  valem para posição, orientação e velocidade.
  - O reset aceita até 2,5 cm de erro de posição. Por isso o estado real difere um pouco
    do cenário ideal: na opção 3 (ou 2, para o base) o Actor dá ações com diferença mediana de 0,01° e
    máxima de 1,3°.

### 2.3 `step` — um passo de 0,1 s ([linhas 638–763](../src/vsss_ai/env.py#L638))

| Linhas | O que acontece |
|---|---|
| 642–646 | Confere se a ação é finita, tem shape (1,) e está em [−π, π]. |
| 649 | Calcula o UVF no quadro **antes** do passo. |
| 650–655 | `speed_scale = max(0,20; 1 − peso_gaussiano·(1 − 0,20))`: perto de um adversário, o avanço cai até 20%. **Vale para os dois braços (base e UVF).** |
| 656–658 | `controller.command(orientação atual, ação, speed_scale)` → rodas. |
| 659–667 | Envia as rodas e espera o próximo quadro (≈ 0,1 s). |
| 668–669 | Se o quadro não mudou, erro (nunca reaproveita quadro). |
| 674–681 | Distância até a bola antes (`previous_distance`) e depois (`current_distance`). |
| 682–688 | `_termination_reason`. Se não terminou e chegou a 600 passos: `truncated`, com motivo `time_limit`. |
| 689–705 | Recompensa: `base_reward(...)` + (`uvf_reward(...)` se `use_uvf_reward`). O UVF da recompensa é calculado no quadro **depois** do passo. |
| 706–709 | Se o episódio acabou, para as rodas. |
| 711–762 | `info`: motivo, recompensas separadas, rodas, posição etc. |
| 763 | `return s', r, terminated, truncated, info` |

### 2.4 Término e contato

- `_termination_reason` ([528–555](../src/vsss_ai/env.py#L528)) verifica, nesta ordem:
  colisão com adversário → fora do campo → parede → contato com a bola. **Segurança vem
  antes do sucesso:** se colidir e tocar a bola no mesmo quadro, conta como colisão
  (comentário das linhas 532–533).
- `oriented_square_circle_contact` ([40–83](../src/vsss_ai/env.py#L40)) é o critério de
  **sucesso**:
  1. leva o centro da bola para o referencial do robô (linhas 76–77);
  2. acha o ponto do quadrado mais próximo com `clamp` (78–79);
  3. há contato se a distância ≤ raio da bola + 0,1 mm (83).
- **Exemplo:** robô de semilado 3,75 cm e bola de raio 2,15 cm.
  - Contato frontal a 5,90 cm entre centros; a 6,00 cm, não.
  - Com o robô girado 45°, o canto alcança 7,45 cm.
  - "Centro a menos de 5 cm" só aconteceria com a bola **dentro** do robô.
- O modelo de colisão usado nos experimentos é o `v2_physical_contact` (Etapa 18): chassi
  contra chassi por SAT, mais as faces dos cantos do campo, com tolerância de 0,2 mm
  (`_chassis_contact_v2` em [567](../src/vsss_ai/env.py#L567) e `_boundary_contact_v2` em
  [575](../src/vsss_ai/env.py#L575)).

---

## 3. `uvf.py` — Univector Field

1. **Responsabilidade.** Dada a posição do robô, da bola e dos adversários, devolver um
   **vetor unitário**: a direção em que o robô deveria andar.
2. **Recebe.** `robot (x, y)`, `target (x, y)`, lista de obstáculos e velocidades.
3. **Faz.** Combina dois campos.
   - **Move-to-goal:** duas espirais hiperbólicas.
   - **Repulsão:** desvio do obstáculo mais próximo, ponderado por uma gaussiana.
4. **Devolve.** `UVFResult` ([25](../src/vsss_ai/uvf.py#L25)), com a direção final e os
   valores intermediários.
5. **Próximo componente.**
   - `env._observation` coloca a direção em s[8], s[9].
   - `env.step` usa o peso gaussiano para reduzir a velocidade.
   - `rewards.uvf_reward` usa a direção na recompensa do braço UVF.
   - `policy.UVFPolicy` transforma a direção em ação (UVF clássico).
6. **Base bibliográfica.** Lim et al., *Evolutionary Univector Field-based Navigation
   with Collision Avoidance for Mobile Robot*, IFAC 2008, Eqs. 2, 4, 5 e 6 (docstring,
   linhas 1–10). A docstring avisa que **não** é a mesma formulação do FHOBots.

### Funções, linha por linha

- **`hyperbolic_spiral_angle`** ([76–89](../src/vsss_ai/uvf.py#L76)), Eq. 2:
  - `rho`, `theta` = coordenadas polares do robô em relação ao centro da espiral;
  - fora do raio `de` (linha 86): `φ = θ ± (π/2)·(2 − (de + Kr)/(ρ + Kr))`;
  - dentro (88): `φ = θ ± (π/2)·√(ρ/de)`;
  - `+` = horário (CW), `−` = anti-horário (CCW).
- **`move_to_goal_angle`** ([91–123](../src/vsss_ai/uvf.py#L91)), Eq. 4:
  - translada e gira o mundo para o alvo ficar na origem, com a orientação final
    desejada no eixo x (linhas 100–101);
  - acima da faixa |y| < de usa uma espiral; abaixo, a outra (119–122);
  - dentro da faixa, mistura as duas proporcionalmente a y (109–118).
- **`virtual_obstacle`** ([184–202](../src/vsss_ai/uvf.py#L184)), Eq. 5: desloca o
  obstáculo por `Ko·(v_obst − v_robô)`, limitado à distância. Como os adversários
  estão parados, o deslocamento é pequeno.
- **`gaussian_weight`** ([174–182](../src/vsss_ai/uvf.py#L174)), Eq. 6:
  - se `d ≤ d_min` (0,107 m), o peso é 1: só desvia;
  - fora disso, `exp(−½((d − d_min)/σ)²)`, com σ = 4,57 cm.
- **`avoidance_direction`** ([129–172](../src/vsss_ai/uvf.py#L129)): repulsão radial +
  componente **tangencial** (ganho 2), para contornar o obstáculo em vez de travar
  na frente dele. **Extensão própria do projeto, declarada no comentário das linhas
  132–137; não é do artigo.**
- **`direction`** ([204–261](../src/vsss_ai/uvf.py#L204)), composição final:
  - acha o obstáculo virtual mais próximo (237–239);
  - calcula o peso (242) e a direção de desvio (243);
  - interpola os **ângulos** (248–249): `ângulo = move + peso·wrap(desvio − move)`. A
    interpolação circular evita o salto em ±π.

**Exemplo real** (opção 1):

- move-to-goal = −128,8°;
- adversário mais próximo a 0,267 m, peso = exp(−½((0,267 − 0,107)/0,0457)²) ≈ 0,0022;
- direção final = −128,7° (quase nenhum desvio, porque o adversário está longe).

O menu desenha o campo inteiro em setas.

---

## 4. `controller.py` — de ângulo para rodas

1. **Responsabilidade.** Transformar o **rumo desejado** (a ação) em velocidades das
   duas rodas.
2. **Recebe.** Orientação atual θ, rumo desejado e `speed_scale`.
3. **Faz.** `command` ([39–67](../src/vsss_ai/controller.py#L39)), linha por linha:
   - 49: `erro = wrap(desejado − θ)`, o menor ângulo entre os dois, em (−π, π];
   - 50: `alinhamento = max(0, cos(erro))`; se o erro for maior que 90°, não avança;
   - 51: `avanço = 18 · alinhamento · speed_scale`;
   - 52–56: `giro = clamp(8 · erro, ±18)`;
   - 57–66: `esquerda = clamp(avanço − giro, ±24)` e `direita = clamp(avanço + giro, ±24)`.
4. **Devolve.** `WheelCommand(left, right, heading_error, forward, turn)`.
5. **Próximo componente.** `env.step` envia as rodas ao FIRASim.

**Exemplo real** (opção 1, cenário 0):

- θ = −109,2°, ação = −128,7°, erro = −19,5° = −0,340 rad;
- avanço = 18 · cos(19,5°) · 0,998 = 16,94;
- giro = 8 · (−0,340) = −2,72;
- esquerda = 19,66 e direita = 14,22: o robô curva para a direita, girando no sentido
  horário.

> A convenção "erro positivo → roda direita mais rápida → giro anti-horário" foi validada
> no FIRASim real (`logs/controller_real_20261103_173820.json`, docstring 29–34).

---

## 5. `rewards.py` — a recompensa

1. **Responsabilidade.** Calcular as duas parcelas da recompensa, separadas para
   comparação.
2. **Recebe.**
   - `base_reward`: as distâncias antes e depois e o motivo do término.
   - `uvf_reward`: a direção do UVF e a velocidade do robô.
3. **Faz.**
   - `base_reward` ([21–35](../src/vsss_ai/rewards.py#L21)):
     - 27: `r = progress_scale·(d_antes − d_depois)`;
     - 28: `r −= base_step_penalty`;
     - 29–34: +10 no contato; −10 na colisão; −10 fora do campo ou na parede.
   - `uvf_reward` ([38–75](../src/vsss_ai/rewards.py#L38)):
     - 61–65: normaliza a direção (F̂);
     - 66–69: produto escalar F̂·v;
     - 70–72: `β·(F̂·v / vmax − c)`.
4. **Devolve.** Um número cada. `env.step` soma `total = base + uvf`
   (`RewardBreakdown`, [11–18](../src/vsss_ai/rewards.py#L11)).
5. **Próximo componente.** O replay buffer (treino) ou a soma do retorno (avaliação).

**Os dois braços do experimento usam as MESMAS funções com números diferentes:**

| | `progress_scale` | `base_step_penalty` | `use_uvf_reward` | β | c |
|---|---:|---:|---|---:|---:|
| DDPG base | 1,0 | 0,01 | não | — | — |
| DDPG + UVF | **0,0** | **0,0** | sim | **1,0** | 0,01 |

No braço UVF, a Eq. 2 **substitui** o progresso (decisão registrada no pré-registro 24C,
§4). Em `base_reward` sobra só o terminal ±10. O custo por passo passa a ser o `c` de
dentro da Eq. 2.

**Exemplos** (opção 1), para um robô que andou 3 cm em direção à bola a 0,30 m/s:

- **base:** 1·0,03 − 0,01 = **+0,02**;
- **UVF, velocidade alinhada ao campo:** 0,30/0,5 − 0,01 = **+0,59**;
- **UVF, velocidade perpendicular:** **−0,01**;
- **UVF, velocidade contrária:** **−0,61**;
- **parado:** −0,01 nos dois braços. É o mesmo custo de passo, por isso "ficar oscilando"
  sai barato no base.

**Verificação com dados reais** (opção 3 (ou 2, para o base), seção F): recalculei a recompensa de todas as
transições do replay buffer gravado no checkpoint, só a partir dos estados s e s'.

| Checkpoint | Transições | Maior diferença | Terminais |
|---|---:|---:|---|
| UVF, ep. 60 | 8.957 | 5,8·10⁻⁸ | 18 contatos (+10), 36 colisões ou paredes (−10) |
| base, ep. 100 | 25.084 | 1,0·10⁻⁷ | 10 contatos, 62 colisões ou paredes |

Essas diferenças são só arredondamento de float32.

---

## 6. `config.py` — números do ambiente

- `RewardConfig` ([26](../src/vsss_ai/config.py#L26)): recompensas. O perfil executado
  sobrescreve todos os campos.
- `ControllerConfig` ([70](../src/vsss_ai/config.py#L70)): 18, 8, 18, 24 e 0,20.
- `UVFConfig` ([80](../src/vsss_ai/config.py#L80)): de, Kr, σ, Ko, d_min e ganhos.
- `EnvironmentConfig` ([97](../src/vsss_ai/config.py#L97)):
  - geometria: semilado 0,0375 m e bola de 0,0215 m;
  - limites: 600 passos e 0,1 s por passo;
  - tolerâncias de reset e amostragem;
  - modelo de colisão.
- A docstring (linhas 1–6) diz que os valores de **recompensa e controle** eram
  provisórios. Os perfis da Etapa 24C os congelaram por hash.
- `ExperimentProfile.environment_config()`
  ([experiment_config.py:135](../src/vsss_ai/experiment_config.py#L135)) mostra o que o
  perfil muda: `max_steps`, `control_interval_s`, `use_uvf_reward`, `reward` e colisão. O
  resto vem dos padrões acima.

---

## 7. `policy.py` — UVF clássico (referência sem aprendizado)

`UVFPolicy.predict` ([17–28](../src/vsss_ai/policy.py#L17)) lê s[8], s[9] e devolve
`atan2(s[9], s[8])`: anda exatamente para onde o campo aponta.

- Usa o mesmo ambiente, o mesmo controlador e os mesmos 20 cenários.
- Resultado: 19/20 contatos (`resultados/ddpg/uvf_classico/uvf_classic.json`).

---

## 8. `ddpg/networks.py` — Actor e Critic

- `_linear_stack` ([9–15](../src/vsss_ai/ddpg/networks.py#L9)): Linear → ReLU → Linear → ReLU.
- **Actor** ([18–34](../src/vsss_ai/ddpg/networks.py#L18)):
  - estrutura 16 → 256 → 256 → 1;
  - última camada iniciada em U(−0,003; 0,003) (linhas 30–31), para a ação inicial
    ficar perto de 0;
  - saída: `π·tanh(z)` (linha 34), sempre dentro de [−π, π].
- **Critic** ([37–53](../src/vsss_ai/ddpg/networks.py#L37)):
  - recebe estado **e** ação concatenados, 17 → 256 → 256 → 1 (linha 53);
  - devolve Q(s, a), o retorno esperado ao tomar a ação a no estado s e seguir a
    política depois.
- **Parâmetros:** 70.401 no Actor e 70.657 no Critic (opção 3 (ou 2, para o base), seção B).

**Exemplo real** (ep. 60, cenário 0): `z = −1,2027` → `π·tanh(−1,2027) = −2,6216 rad = −150,2°`.

- Na avaliação histórica do FIRASim, a primeira ação gravada para esse cenário foi
  −150,2°.
- O UVF clássico mandaria −128,7°.

---

## 9. `ddpg/agent.py` — o algoritmo DDPG

### `__init__` ([37–69](../src/vsss_ai/ddpg/agent.py#L37))

- Cria Actor e Critic (46–56).
- **Redes-alvo:** `actor_target` e `critic_target` são cópias exatas (`deepcopy`), sem
  gradiente (57–60).
- Um otimizador Adam para cada rede: lr 1e-4 no Actor e 1e-3 no Critic (61–66).
- `noise_rng`: gerador próprio do ruído de exploração (67).

### `select_action` ([74–90](../src/vsss_ai/ddpg/agent.py#L74))

- 79–83: passa o estado pelo Actor, sem gradiente.
- 84–87: **só se `explore=True`** (treino), soma ruído gaussiano N(0, σ²).
- 88–90: recorta em ±π.

### `random_action` ([92](../src/vsss_ai/ddpg/agent.py#L92))

Ação uniforme em [−π, π], usada nos 256 primeiros passos.

### `bellman_target` ([108–117](../src/vsss_ai/ddpg/agent.py#L108))

```python
111 next_actions = self.actor_target(next_states)            # μ'(s')
112 next_q = self.critic_target(next_states, next_actions)   # Q'(s', μ'(s'))
115 return rewards + gamma * (1 - terminated) * next_q       # y
```

- Usa `terminated`, **não** `truncated` (comentário 113–114). Um episódio cortado por
  tempo continua tendo futuro, então mantém o *bootstrap*.
- Contato, colisão e parede acabam com o futuro: y = r.

### `update` ([119–146](../src/vsss_ai/ddpg/agent.py#L119)): um passo de aprendizado

| Linhas | Passo |
|---|---|
| 122 | sorteia 128 transições do replay |
| 124 | calcula y (alvo de Bellman) com as redes-alvo |
| 126–127 | `critic_loss = MSE(Q(s,a), y)` |
| 128–130 | gradiente e Adam no **Critic** |
| 132–133 | `actor_loss = −média Q(s, μ(s))`: o Actor sobe na "curva" do Critic |
| 134–136 | gradiente e Adam no **Actor** (o gradiente passa pelo Critic até o Actor) |
| 138–139 | `soft_update` das duas redes-alvo com τ = 0,005 |

### `soft_update` ([26–33](../src/vsss_ai/ddpg/agent.py#L26))

`θ' ← (1 − τ)·θ' + τ·θ`.

### Exemplos reais (opção 3 (ou 2, para o base), ep. 60, sem treinar)

**Bellman**, transição 300:

- r = +0,005;
- Q'(s', μ'(s')) = 11,566;
- y = 0,005 + 0,99 · 11,566 = 11,455;
- Q(s, a) = 11,872, logo erro TD = +0,417.

Transição terminal 8956 (contato): y = r = +10,462.

**Soft update:**

- um peso com θ = −0,093056 e θ' = −0,088841;
- θ' novo = 0,995 · (−0,088841) + 0,005 · (−0,093056) = −0,088862;
- é idêntico ao resultado da função real.

**Critic como "juiz":**

- no cenário 0, entre 25 ângulos, o maior Q está em −165°;
- o Actor escolheu −150,2° (Q = 17,99);
- Q(−180°) = 17,73 e Q(+180°) = 13,81 são o **mesmo rumo físico**, mas o Critic dá
  valores diferentes: é a **costura ±π**.

---

## 10. `ddpg/replay_buffer.py` — memória de experiências

- `__init__` ([22–42](../src/vsss_ai/ddpg/replay_buffer.py#L22)):
  - vetores pré-alocados para 100.000 transições;
  - `position` circular: quando enche, sobrescreve a mais antiga (linha 77).
- `add` ([47–78](../src/vsss_ai/ddpg/replay_buffer.py#L47)):
  - confere shapes e valores finitos;
  - grava (s, a, r, s', terminated, truncated).
- `sample` ([80–91](../src/vsss_ai/ddpg/replay_buffer.py#L80)):
  - sorteio **uniforme sem repetição** de 128 índices;
  - misturar passos de episódios diferentes reduz a correlação entre amostras.
- `state_dict` ([93](../src/vsss_ai/ddpg/replay_buffer.py#L93)): o conteúdo do replay vai
  **dentro** do checkpoint. Por isso a opção 3 (ou 2, para o base) mostra transições reais do FIRASim:
  8.957 no ep. 60 do UVF e 25.084 no ep. 100 do base.

> Nos experimentos comparados o replay nunca encheu: 35.531 passos no UVF, abaixo de
> 100.000. Nenhuma experiência foi descartada.

---

## 11. `ddpg/config.py` — hiperparâmetros

- `DDPGConfig` ([11–31](../src/vsss_ai/ddpg/config.py#L11)): valores padrão. O comentário
  da linha 23 diz que τ, warmup, frequência e decaimento são "provisórios porque o artigo
  não os especifica".
- `noise_standard_deviation` ([69–73](../src/vsss_ai/ddpg/config.py#L69)): interpolação
  linear de 0,5 a 0,05 rad em 100.000 passos. Exemplos:
  - σ(8.957) = 0,460;
  - σ(35.531) = 0,340: no fim do treino do UVF o ruído ainda era alto.
- Tabela completa: [PARAMETROS_E_EQUACOES.md](PARAMETROS_E_EQUACOES.md).

---

## 12. `ddpg/training.py` — um episódio de TREINO

`train_episode` ([51–200](../src/vsss_ai/ddpg/training.py#L51)):

| Linhas | O que acontece |
|---|---|
| 63–71 | `reset` com a seed de treino (namespace 10.000.000+), separada dos cenários de avaliação |
| 81 | até 600 passos |
| 82, 89–91 | nos primeiros 256 passos totais, ação aleatória; depois, Actor + ruído |
| 92 | `env.step(ação)` |
| 99–109 | verificações: valores finitos, variante coerente, total = base + UVF, base sem termo UVF |
| 127–129 | `replay.add(s, a, r, s', terminated, truncated)` |
| 130 | conta o passo (é ele que reduz o ruído) |
| 136–146 | se já passou de 256 passos e há 128 transições: `agent.update(replay)`, 1 vez por passo |
| 164–165 | para quando `terminated` ou `truncated` |
| 175–200 | devolve o resumo do episódio: sucesso, motivo, perdas médias, Q médio, ruído |

**Contas reais:**

- atualizações = passos − 255, porque a primeira atualização ocorre no passo 256;
- UVF: 35.531 passos → 35.276 atualizações;
- base: 28.085 passos → 27.830 atualizações.

---

## 13. `ddpg/evaluation.py` — AVALIAÇÃO

`evaluate_scenarios` ([22–155](../src/vsss_ai/ddpg/evaluation.py#L22)):

- 32–34: guarda uma cópia dos pesos, dos contadores e do estado do RNG.
- 45–52: reset com o **cenário fixo** (20 cenários `dev20`).
- 58: `select_action(..., explore=False)`: **sem ruído**.
- Não há `replay.add` nem `update`.
- 148–154: no fim, confere que os pesos, os contadores e o RNG **não mudaram**. Se
  tivessem mudado, daria erro.
- `aggregate_episodes` ([158](../src/vsss_ai/ddpg/evaluation.py#L158)): conta contatos,
  colisões, paredes e timeouts.

### Treino × avaliação, lado a lado

| | Treino (`train_episode`) | Avaliação (`evaluate_scenarios`) |
|---|---|---|
| Cenários | aleatórios, seed 10.000.000 + episódio | 20 fixos, iguais para todos |
| Ação | aleatória (256 passos), depois Actor + ruído | Actor, sem ruído |
| Replay | recebe cada transição | não é usado |
| Atualização das redes | a cada passo | nunca |
| Para que serve | aprender | medir, de forma comparável, a cada 20 episódios |
| Onde estão os resultados | `episodes.csv`, `summary.json` | `evaluations/episode_XXXX.{json,csv}` |

---

## 14. `ddpg/checkpoint.py` — gravar e carregar

- `save_checkpoint` ([75–135](../src/vsss_ai/ddpg/checkpoint.py#L75)):
  - grava pesos, otimizadores, replay, estado de treino, RNG e versões;
  - escrita **atômica**: arquivo temporário e depois `os.replace`;
  - gera um manifesto `.sha256.json`.
- `read_checkpoint` ([155–188](../src/vsss_ai/ddpg/checkpoint.py#L155)):
  - confere o SHA-256 e o tamanho contra o manifesto;
  - confere se o checkpoint está numa fronteira de episódio.
- `load_agent_for_evaluation` ([250–261](../src/vsss_ai/ddpg/checkpoint.py#L250)): recria
  o agente (`make_agent`) e carrega os pesos, **sem** replay e **sem** RNG global. É o que
  a opção 3 (ou 2, para o base) usa.
- `build_from_checkpoint` ([218–247](../src/vsss_ai/ddpg/checkpoint.py#L218)): agente +
  replay, para retomar o treino. A opção 3 (ou 2, para o base) só usa essa função para **ler** o replay.

Checkpoints dos experimentos:

- versionados (cópias conferidas): `resultados/ddpg/base_seed0/checkpoints/episode_{0000,0020,0100}.pt`
  e `resultados/ddpg/uvf_seed0/checkpoints/episode_{0000,0060,0200}.pt`;
- todos os originais (a cada 20 episódios e `safe_stop_episode_0107.pt`) ficam em
  `logs/stage24c_ddpg_pilot/runs/*/checkpoints/`, fora do Git.

---

## 15. `ddpg/train.py` — o script que rodou os experimentos

Comando registrado na Etapa 27:

```
ddpg/train.py --experiment-config configs/stage24c_pilot_ddpg_uvf_seed0_v1.json --run-id ...
  --output-dir logs/stage24c_ddpg_pilot/runs/pilot_ddpg_uvf_seed0 --guard-config ...
  --evaluate-initial --evaluation-scenarios configs/stage20b_pilot_evaluation_scenarios_v1.json
  --allow-long-training --device cpu
```

O caminho dentro de `main` ([157](../ddpg/train.py#L157)):

1. `load_experiment_profile` (235);
2. `seed_everything(seed)` (342);
3. `make_agent(...)` (346): sem bloco `algorithm` no perfil, cria o `DDPGAgent`
   original;
4. `VSSSNavigationEnv(config=env_config)` (627);
5. avaliação inicial e periódica com `evaluate_scenarios` (678);
6. `train_episode` (742);
7. guarda de Q (758): para se o Q médio passar de 2 × o limite teórico por 5 episódios;
8. `save_checkpoint` a cada 20 episódios (792).

> O `main.py` **não** chama este script: nada é treinado. Ele é citado para mostrar de onde
> vieram os dados.

---

## 16. `ddpg/td3.py` — TD3 e TD3+BC (investigação complementar)

> Não é o DDPG do artigo. O próprio arquivo diz isso na docstring, linhas 1–15.

- `TD3Agent` ([159](../src/vsss_ai/ddpg/td3.py#L159)) herda do `DDPGAgent` e acrescenta:
  - **2 Critics**; o alvo usa o **mínimo** dos dois (`bellman_target`, 194–203). Isso
    reduz a superestimação de Q;
  - **suavização do alvo**: ruído de 0,2 rad, cortado em ±0,5 (187–192);
  - **atualização atrasada** do Actor, a cada 2 passos (`update`, 239–262).
- **TD3+BC online** (`actor_objective`, [224–237](../src/vsss_ai/ddpg/td3.py#L224)):
  - perda do Actor = `−λ·média Q₁(s, π(s)) + média 2(1 − cos(π(s_d) − a_d))`, com
    λ = 2,5 / média|Q₁|;
  - o segundo termo puxa o Actor para as **ações do UVF especialista** (demonstrações);
  - `periodic_action_loss` ([108–115](../src/vsss_ai/ddpg/td3.py#L108)) usa cosseno,
    porque +π e −π são o mesmo rumo.
- `make_agent` ([311–329](../src/vsss_ai/ddpg/td3.py#L311)):
  - sem `algorithm` no perfil, cria um `DDPGAgent` (é o caso do DDPG comparado);
  - com `td3_bc_online`, cria um `TD3Agent` com demonstrações (Etapa 23).

---

## 17. O `main.py` e a pasta `demo/`

O `main.py` só **importa e exibe** o código científico. Ele não reimplementa nenhum
algoritmo.

| Arquivo | Papel | Usa do projeto |
|---|---|---|
| `main.py` | menu com 6 opções; confere dependências; reabre no WSL se faltar torch ou gymnasium | — |
| `demo/caminhos.py` | caminhos, `sys.path`, SHA-256, manifestos, abrir figuras | nada científico |
| `demo/uvf_recompensas.py` | opção 1: estado, UVF (mapa de setas), controlador, recompensas e contato | `env`, `uvf`, `controller`, `rewards`, `policy`, `experiment_config` |
| `demo/ddpg_checkpoint.py` | opções 2, 3 e 5: checkpoint real, Actor, Critic, replay, Bellman (DDPG ou TD3) e redes-alvo | `checkpoint`, `agent`, `td3`, `rewards` |
| `demo/firasim.py` | avaliação **ao vivo**, sempre pelos scripts oficiais | `ddpg/evaluate.py`, `tools/evaluate_uvf_baseline.py`, `firasim_client` |
| `demo/resultados_ddpg.py` | opção 4: tabelas e figuras, conferidas contra os JSON brutos | `resultados/ddpg`, `analysis/stage29` |
| `demo/resultados_td3bc.py` | opção 5: TD3+BC, conferido contra o manifesto original | `resultados/td3bc_vi` |
| `demo/arquitetura.py` | opção 6: fluxo, linha de cada função (via `ast`) e parâmetros dos perfis | lê `src/` e `configs/` |
| `tests/test_entrega.py` | testes de regressão da entrega | — |

Uma única fórmula foi repetida para exibição: o `speed_scale` de `env.py:650–655`, em
`demo/uvf_recompensas.fator_de_velocidade`. O docstring diz isso. Todo o resto é chamada
direta ao código do projeto.
