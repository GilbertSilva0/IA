# Parâmetros e equações — valores realmente executados

Fontes dos valores:

- **DDPG comparado:** perfis `configs/stage24c_pilot_ddpg_base_seed0_v1.json` e
  `configs/stage24c_pilot_ddpg_uvf_seed0_v1.json`, conferidos também dentro do checkpoint
  (`ddpg_config` e `reward_config`; opção 3 (ou 2, para o base), seção A);
- **padrões do ambiente que o perfil não muda:** `src/vsss_ai/config.py`;
- **TD3+BC:** `configs/stage23_td3bc_*_v1.json`.

Coluna **"Por quê"**:

- traz só a justificativa que está **escrita** em algum documento do projeto, com a
  fonte;
- "**sem justificativa documentada**" quer dizer que procurei e não encontrei. Não
  invente um motivo na defesa: diga que foi uma escolha de engenharia mantida fixa nos
  dois braços.

Abreviações das fontes:

- **Tab. III:** tabela de hiperparâmetros do artigo, conforme a especificação da Etapa 24C;
  o PDF do artigo não está no repositório;
- **PR-24C:** [`STAGE24C_DDPG_PREREGISTRATION.md`](STAGE24C_DDPG_PREREGISTRATION.md);
- **UVF-R:** relatório da avaliação do UVF clássico (documento interno, não publicado);
- **NAV-R:** relatório do ambiente de navegação (documento interno, não publicado);
- **PR-22 e PR-23:** [`STAGE22_PREREGISTRATION.md`](STAGE22_PREREGISTRATION.md) e
  [`STAGE23_PREREGISTRATION.md`](STAGE23_PREREGISTRATION.md).

---

## 1. Tabela de parâmetros do DDPG (base e UVF, idênticos)

| Parâmetro | Valor executado | Onde está no código | Por quê (documentado) |
|---|---|---|---|
| Número de observações | **16** | `env.py:230–251`; `methodology_contract` do perfil | Contrato do projeto: posição, sen/cos, velocidade, vetor à bola, direção UVF e 3 adversários (PR-24C §3). |
| Saída do Actor | **1 número**: rumo absoluto em [−π, π] | `networks.py:34` (`π·tanh`) | Contrato `absolute_heading_radians` (PR-24C §3). |
| Arquitetura | Actor 16→256→256→1; Critic 17→256→256→1; ReLU | `networks.py:9–53` | Tab. III (camadas 256, 256, ReLU). |
| Inicialização da última camada | U(−0,003; 0,003) | `networks.py:30–31, 47–48` | Lillicrap et al. (PR-24C §2). |
| Pesos iniciais | aleatórios, `seed_everything(0)`; **idênticos nos dois braços** | `train.py:342`; `seeding.py` | Pareamento: impressões `6ab29449…` e `5f3c3978…` iguais (Etapa 27). |
| lr do Actor | **1·10⁻⁴** | `agent.py:61–63` | Tab. III. |
| lr do Critic | **1·10⁻³** | `agent.py:64–66` | Tab. III. |
| Otimizador | Adam, sem clipping de gradiente | `agent.py:61–66` | Sem justificativa documentada além de PR-24C §2 descrever o uso. |
| γ (desconto) | **0,99** | `agent.py:115` | Tab. III. |
| τ (redes-alvo) | **0,005** | `agent.py:138–139` | **Escolha do projeto** (Etapa 5); "o artigo não especifica" (`ddpg/config.py:23`). |
| Replay buffer | **100.000** transições, uniforme, circular | `replay_buffer.py` | Tab. III. |
| Batch | **128** | `agent.py:122` | Tab. III. |
| Ruído de exploração | gaussiano, σ de **0,5 → 0,05 rad**, linear em **100.000** passos | `ddpg/config.py:69–73`; `agent.py:84–87` | Valores da Tab. III; a **agenda** linear em 100.000 passos é escolha do projeto (PR-24C §6). |
| Passos aleatórios iniciais | **256** (ação uniforme) | `training.py:82, 89–90` | Escolha do projeto (Etapa 7) (PR-24C §6). |
| Início das atualizações | passo **256** | `training.py:136–139` | Escolha do projeto (Etapa 7). |
| Atualizações por passo | **1** | `training.py:141` | Escolha do projeto. |
| Normalização da observação | **nenhuma** | perfil `"observation_normalization": "none"` | Escolha do projeto (PR-24C §6). Listada como limitação (§7.B). |
| Passos por episódio | **600** | `env.py:684`; perfil | Tab. III. |
| Intervalo de decisão | **0,1 s** de relógio (96–112 ms simulados) | `env.py:664`; `config.py:110` | Sem justificativa documentada; variação medida na Etapa 26A. |
| Episódios planejados | 2.000 por seed (piloto: 200) | perfil `execution.episodes = 200` | Tab. III (2.000); piloto de 200 (PR-24C §8). |
| **Episódios executados** | **base: 107**, **UVF: 200** | `summary.json` de cada execução | Base parado **a pedido**, por tempo de execução (`resultados/ddpg/base_seed0/INTERRUPCAO_OPERACIONAL.md`); não foi a guarda. |
| Passos executados | base 28.085; UVF 35.531 | `summary.json` | Atualizações = passos − 255. |
| Seeds | **1 por braço (seed 0)** | perfil | Orçamento do piloto (PR-24C §8). Limitação principal. |
| Avaliação | episódio 0 e a cada **20** episódios; **20 cenários** dev20; sem ruído | `evaluation.py`; perfil | PR-24C §8. Base: 6 avaliações; UVF: 11. |
| Guarda de segurança | para se Q médio > 2 × limite teórico por 5 episódios: base > 23,97; UVF > 218 | `initialization.py:147` (`TrainingGuard`) | PR-24C §4 (limites teóricos). **Não disparou** em nenhum braço. |
| Seleção do "melhor" checkpoint | maior contato; empate → menos colisões; empate → mais cedo | protocolo 24C | Regra pré-registrada (`stage24c_pilot_protocol_v1.json`). |

## 2. Recompensas e penalizações

| Componente | DDPG base | DDPG + UVF | Onde | Por quê |
|---|---|---|---|---|
| Termo denso | progresso `1·(d_antes − d_depois)` | `(F̂·v)/vmax` | `rewards.py:27, 70–72` | Decisão do usuário (13/11/2026): no braço UVF a Eq. 2 **substitui** o progresso (PR-24C §4). |
| Custo por passo | −0,01 | −c = −0,01 (dentro da Eq. 2) | `rewards.py:28, 71` | c = 0,01: "**verificar no artigo**" (pendência registrada). |
| vmax | — | 0,5 m/s | `config.py:37` | Sem justificativa escrita para 0,5. PR-24C §4.4 registra que a velocidade nominal máxima é 0,48 m/s (24 rad/s × 0,02 m). |
| β | — (termo desligado) | 1,0 | perfil | Eq. 2 literal. As Etapas 7C–23 usavam β = 0,01 **somado** ao base; isso não vale aqui (PR-24C §4.1). |
| Contato com a bola | +10 | +10 | `rewards.py:29–30` | "**Verificar no artigo**" (PR-24C §4.3). |
| Colisão com adversário | −10 | −10 | `rewards.py:31–32` | Idem. |
| Parede ou fora do campo | −10 | −10 | `rewards.py:33–34` | Idem. |
| Tempo esgotado (600) | nada; `truncated` mantém bootstrap | idem | `agent.py:113–117` | Semântica do Gymnasium (`timeout_semantics` do perfil). Efeito: parar custa pouco (PR-24C §7.B). |
| Escala por passo | < 0,05 | até ±0,96 | — | Cerca de 20× maior no UVF; **retornos e Q não são comparáveis** entre braços (PR-24C §4.4). |
| Shaping preserva a política ótima? | — | **não se afirma** | — | O produto escalar não é *potential-based* (PR-24C §4.5). |

## 3. Contato, colisões e término

| Parâmetro | Valor | Onde | Por quê |
|---|---|---|---|
| Critério de sucesso | contato quadrado orientado (chassi) × círculo (bola) | `env.py:40–83, 506–515` | Contato frontal ocorre a 5,9 cm entre centros; "< 5 cm" exigiria penetração (PR-24C §5). |
| Semilado do chassi | 0,0375 m | `config.py:103` | Perfil Parsian ativo no FIRASim (`config/Parsian.ini`, comentário da linha 102). |
| Raio da bola | 0,0215 m | `config.py:104` | Sem justificativa escrita. É o raio de uma bola de golfe, a bola do VSSS. |
| Tolerância de contato com a bola | 0,1 mm | `config.py:108` | "Folga numérica" (comentário da linha 107). |
| Modelo de colisão | `v2_physical_contact` | perfil | A v1 detectava 19/34 contatos reais; a v2, 34/34 (Etapa 18; PR-24C §7.A). |
| Tolerância de colisão | 0,2 mm | `config.py:131` | Média geométrica entre a maior folga em contato (0,043 mm) e a menor folga sem contato (0,80 mm) medidas no FIRASim (comentário 128–130). |
| Prioridade no mesmo quadro | colisão > fora > parede > contato | `env.py:140–145, 528–555` | "Impede premiar uma política que alcance a bola colidindo" (comentário 532–533). |
| Limite de tempo | 600 passos → `truncated` | `env.py:684–686` | Tab. III. |
| Métrica secundária | menor distância entre centros < 5 cm | `env.py:517–522` | Só relatório; não termina o episódio (PR-24C §5). |

## 4. Controlador e UVF (iguais nos dois braços)

| Parâmetro | Valor | Onde | Por quê |
|---|---|---|---|
| Velocidade nominal de roda | 18 rad/s | `config.py:71` | **Provisório, sem justificativa documentada** (NAV-R; docstring de `config.py`). |
| Ganho de giro | 8 | `config.py:72` | Idem. |
| Componente máxima de giro | 18 | `config.py:73` | Idem. |
| Limite de roda | 24 rad/s | `config.py:74` | Idem. |
| Redução perto de adversário | até 20% do avanço | `config.py:76`; `env.py:650–655` | Sem justificativa numérica documentada. Aplica-se **aos dois braços** (PR-24C §3, "Etapa 13"). |
| de (raio da espiral) | 0,0755485 m | `config.py:81` | "Valores provisórios já presentes no ambiente da Etapa 2" (UVF-R §6). |
| Kr (suavização) | 0,0691405 m | `config.py:82` | Idem. |
| σ (gaussiana) | 0,0457 m | `config.py:84` | Valor otimizado informado por Lim et al. (comentário 83). |
| Ko (deslocamento do obstáculo) | 0,12 s | `config.py:85` | Idem. |
| d_min | 0,107 m | `config.py:92` | Dois chassis quadrados podem se tocar pelos cantos até 2√2·0,0375 = 0,1061 m (comentário 89–91). |
| Ganho de repulsão / tangencial | 1 / 2 | `config.py:87–88` | Extensão própria "para evitar mínimos locais"; sem justificativa para os números. |
| Rumo final no alvo | 0 rad | `config.py:93` | "Coerente com aproximação para o lado +x" (UVF-R §6). |

## 5. Cenários

| Parâmetro | Valor | Por quê |
|---|---|---|
| Treino | aleatório; seed = 10.000.000 + 100.000·seed + episódio | Espaço de seeds separado dos cenários de avaliação (`training.py:43–48`). É o mesmo nos dois braços: ambos veem os mesmos cenários de treino. |
| Margem das paredes | 0,15 m | Maior que o raio circunscrito do chassi, 0,053 m (`config.py:119`). |
| Distância mínima entre robôs / até a bola | 0,25 m / 0,35 m | Sem justificativa documentada. |
| Avaliação | 20 cenários fixos `dev20`: 5 categorias × 4 | Categorias: `clear_line`, `blocked_line`, `offset_target`, `reverse_heading`, `ball_near_wall`. São cenários **de desenvolvimento**; o conjunto reservado (`final60`) não foi usado. |

## 6. Número de episódios — tabela de verdade

| Experimento | Algoritmo | Episódios de treino | Avaliações | Situação |
|---|---|---:|---|---|
| Etapa 24D, base seed 0 | **DDPG** | **107** | 6 × 20 cenários | parada operacional a pedido |
| Etapa 27, UVF seed 0 | **DDPG** | **200** | 11 × 20 cenários | concluída |
| UVF clássico | sem aprendizado | 0 | 1 × 20 cenários | 19/20 |
| Etapa 23, 6 execuções | **TD3+BC** (Actor BC16) | **6 × 2.000 = 12.000** | 21 × 20 por execução | concluída (17/11/2026) |
| Etapa 7, base seed 0 | DDPG, colisão **v1** | 2.000 | 12 cenários | protocolo antigo; só ilustração |
| Etapa 21, 6 execuções | DDPG a partir do BC16 | 105–163 cada | — | todas paradas pela guarda de Q |

> **Nunca diga** "o DDPG foi treinado por 12.000 episódios". Os 12.000 são do TD3+BC.
> Nenhum DDPG chegou a 2.000 episódios no protocolo comparado.

---

## 7. Equações em linguagem de estudante

### 7.1 Estado

s = [x, y, sen θ, cos θ, vx, vy, bx − x, by − y, Fx, Fy, o1x − x, o1y − y, o2x − x, o2y − y, o3x − x, o3y − y]

- (bx, by) é a bola;
- (Fx, Fy) é a direção unitária do UVF;
- oᵢ são os adversários.

16 números ao todo.

### 7.2 Actor (política determinística)

μ(s) = π · tanh( W₃ · ReLU( W₂ · ReLU( W₁·s + b₁ ) + b₂ ) + b₃ )

- A tanh espreme o resultado em (−1, 1); multiplicar por π dá um ângulo em (−π, π).
- Exemplo (ep. 60, cenário 0): z = −1,2027 → tanh = −0,8345 → a = −2,6216 rad = −150,2°.

### 7.3 Exploração (só no treino)

a = clip( μ(s) + ε , −π, π ),  ε ~ Normal(0, σₜ²)
σₜ = 0,5 + min(t / 100.000, 1) · (0,05 − 0,5)

- t = número de passos já dados.
- Exemplo: σ = 0,46 rad no passo 8.957 (ep. 60). No ep. 200 do UVF (passo 35.531), σ ainda era 0,34.

### 7.4 Controlador

erro = wrap(a − θ)
avanço = 18 · max(0, cos erro) · fator
giro = clamp(8·erro, −18, 18)
roda_esq = clamp(avanço − giro, ±24)
roda_dir = clamp(avanço + giro, ±24)

`fator` = max(0,20; 1 − w_gauss·0,80): cai perto de um adversário.

### 7.5 Recompensas

base:  r = (d_{t−1} − d_t) − 0,01 + R_terminal
UVF:   r = (F̂ · v) / 0,5 − 0,01 + R_terminal     (Eq. 2, β = 1)
R_terminal = +10 (contato), −10 (colisão, parede ou fora), 0 (demais casos, inclusive tempo esgotado)

Leitura da Eq. 2: F̂·v é a "parte da velocidade que vai na direção que o UVF manda".

- Andar a 0,30 m/s na direção certa: +0,59 por passo.
- Andar de lado: −0,01.
- Andar ao contrário: −0,61.

### 7.6 Limite teórico do Q (usado na guarda)

- **UVF:** cada passo vale no máximo 1 − 0,01 = 0,99 (se |v| ≤ vmax). A soma descontada
  infinita é 0,99 / (1 − 0,99) = 99, mais o terminal +10: **109**.
- **Base:** o progresso total não passa da diagonal do campo, √(1,5² + 1,3²) = 1,985 m,
  mais o terminal +10: **11,98**.
- Guarda = 2 × o limite: 218 e 23,97.
- Q observado: UVF chegou a 22,4; base, a 6,2. Nenhum passou do limite.

### 7.7 Alvo de Bellman (o que o Critic tenta prever)

y = r + γ · (1 − terminated) · Q'( s', μ'(s') )

- Q' e μ' são as **redes-alvo**.
- Se o episódio acabou por contato, colisão ou parede, não há futuro: y = r.
- Se acabou por tempo (`truncated`), o futuro continua contando.
- Exemplo real: y = 0,005 + 0,99 · 11,566 = 11,455.

### 7.8 Perdas

Critic:  L_Q = média( (Q(s,a) − y)² )
Actor:   L_μ = − média( Q(s, μ(s)) )

- Minimizar L_μ é **aumentar** o Q da ação que o Actor escolhe.
- O gradiente vai do Critic até o Actor pela regra da cadeia, com ∂Q/∂a · ∂μ/∂θ. É o
  "deterministic policy gradient".

### 7.9 Redes-alvo

θ' ← (1 − τ)·θ' + τ·θ,  τ = 0,005

- Cada atualização move a rede-alvo 0,5% em direção à rede treinada.
- Meia-vida ≈ ln 2 / 0,005 ≈ 139 atualizações.
- Isso evita que o alvo y "fuja" enquanto o Critic tenta alcançá-lo.

### 7.10 UVF (Lim et al., 2008)

- **Espiral hiperbólica** (Eq. 2): φ = θ ± (π/2)·(2 − (de + Kr)/(ρ + Kr)) se ρ > de;
  senão φ = θ ± (π/2)·√(ρ/de).
- **Move-to-goal** (Eq. 4): duas espirais, horária e anti-horária, com centros
  deslocados ±de do alvo.
  - Na faixa |y| < de, as duas se misturam linearmente em y.
- **Obstáculo virtual** (Eq. 5): o = o_real + Ko·(v_obst − v_robô), limitado à
  distância atual.
- **Peso gaussiano** (Eq. 6):
  - w = 1 se d ≤ d_min;
  - senão w = exp(−½·((d − d_min)/σ)²).
- **Composição:** ângulo = φ_goal + w · wrap(φ_desvio − φ_goal).

### 7.11 TD3 e TD3+BC (só a investigação complementar)

TD3:     y = r + γ(1 − term) · min( Q'₁(s', ã), Q'₂(s', ã) ),
         ã = clip( μ'(s') + clip(N(0, 0,2²), ±0,5), ±π )

TD3+BC:  L_μ = −λ · média Q₁(s, μ(s)) + média 2·(1 − cos(μ(s_d) − a_d)),
         λ = 2,5 / média|Q₁|

- (s_d, a_d) são estados e ações do **UVF especialista**.
- O termo com cosseno trata +π e −π como o mesmo rumo.

---

## 8. Parâmetros do TD3+BC (Etapa 23) — **outro experimento**

| Parâmetro | Valor | Por quê |
|---|---|---|
| Actor inicial | **BC16** (imitação do UVF, Etapa 19B) | É a variante C da Etapa 22, a única que preservou a política (PR-23 §1). |
| lr do Critic | 3·10⁻⁴ | Herdado da variante A da Etapa 22 ("DDPG estabilizado": ruído e lr reduzidos juntos; efeitos não separados) (PR-22). |
| Ruído | 0,15 → 0,05 rad | Idem. |
| Critics | 2; alvo pelo mínimo | TD3, Fujimoto et al. (2018). |
| `policy_delay` | 2 | Idem. |
| Suavização do alvo | σ 0,2 rad, corte 0,5 rad | TD3 original. **Desvio documentado:** aplicado em radianos, sem multiplicar por π (PR-22). |
| α | 2,5 | "Valor padrão publicado e não foi ajustado" (PR-22). |
| Demonstrações | 4.547 transições do UVF especialista (com contato); minibatch 128 | PR-22, variante C. |
| Replay inicial / aquecimento dos Critics | 2.249 transições; 20.000 atualizações com Actor congelado | PR-23 §3. |
| `warmup_steps` / `update_after_steps` | 1 / 1 | O Actor já parte do BC16 e o replay já está pré-preenchido (PR-24C §6). |
| Recompensa | base (progresso, −0,01, ±10) + **0,01 ×** Eq. 2 somada | Perfil `uvf_v2_beta_0_01` das Etapas 7B/7C: β = 0,01 para o shaping não dominar o terminal (PR-24C §7.A). |
| Seeds × episódios | 3 × 2 variantes × 2.000 = **12.000** | Orçamento definitivo do projeto (PR-23 §4). |
| Avaliação | a cada 100 episódios, 20 cenários dev20 | PR-23 §4: frequência de 20 multiplicaria o custo por 5. |
| Guardas | base Q > 23,97; uvf Q > 25,95 | 2 × o limite teórico de cada recompensa (PR-23 §4). Nenhuma disparou. |
