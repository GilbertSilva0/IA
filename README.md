# Univector Field como recompensa para DDPG na navegação de robôs VSSS

Projeto acadêmico de aprendizado por reforço profundo no simulador **FIRASim**. Um robô
da categoria **IEEE Very Small Size Soccer (VSSS)** precisa encostar na bola sem colidir
com três adversários. Três políticas são comparadas nos mesmos 20 cenários:

| Política | Aprende? | Recompensa |
|---|---|---|
| **Univector Field (UVF) clássico** | não (campo geométrico) | — |
| **DDPG base** | sim | progresso em direção à bola |
| **DDPG + UVF** | sim | alinhamento da velocidade com o campo UVF (Eq. 2) |

Uma **investigação complementar com TD3+BC** (12.000 episódios, executada no computador
do Vi) é apresentada separadamente. Ela usa outro algoritmo e outra inicialização, e não
faz parte da comparação DDPG.

```bash
python main.py          # menu: demonstrações e avaliações reais, sem treinamento
```

---

## Resultados

Avaliação determinística (sem ruído) em **20 cenários fixos** (`dev20`). Mesmo robô,
mesma física e mesmo critério de sucesso (contato físico com a bola) nas três políticas.

| Política | Episódios de treino executados | Contatos com a bola (de 20) |
|---|---:|---|
| UVF clássico | — | **19/20** |
| DDPG base, seed 0 | **107** | 0–2/20 em todas as avaliações (ep. 0, 20, …, 100) |
| DDPG + UVF, seed 0 | **200** | pico de **16/20 no ep. 60**; **5/20 no ep. 200** |
| TD3+BC (complementar), 6 execuções | **6 × 2.000 = 12.000** | 95–100% no ep. 0; médias finais de 95% (base) e 90% (uvf) |

| Contatos em 20 | ep. 0 | 20 | 40 | 60 | 80 | 100 | 120 | 140 | 160 | 180 | 200 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DDPG base | 0 | 2 | 0 | 2 | 1 | 0 | — | — | — | — | — |
| DDPG + UVF | 0 | 2 | 13 | **16** | 12 | 9 | 8 | 9 | 8 | 5 | **5** |

- **Comparação pareada.** Seed 0 nos dois braços, com os mesmos pesos iniciais e os mesmos
  cenários de treino. As avaliações são comparáveis até o episódio 100.
- **O DDPG + UVF aprendeu antes.** 13/20 contra 0/20 no ep. 40 e 16/20 contra 2/20 no
  ep. 60. McNemar exato pareado por cenário: p ≤ 0,004 nos episódios 40–100.
- **A vantagem não foi estável.** O DDPG + UVF caiu de 16/20 para 5/20; 12 dos 16
  cenários resolvidos no pico se perderam (p = 0,003).
- **Nenhum DDPG superou o UVF clássico.**
- **Uma seed por braço.** A evidência vale dentro da seed, não entre seeds (ver
  [Limitações](#limitações-científicas)).

![DDPG base × DDPG + UVF nos episódios comuns](resultados/ddpg/graficos/s29_fig1_common_episodes.png)

Fontes: avaliações brutas em [`resultados/ddpg/`](resultados/ddpg/), testes estatísticos
em `analysis/stage29/results/stage29_results.json`.

---

## 1. A modalidade VSSS

- Dois times de 3 robôs cúbicos (até 7,5 cm) jogam com uma bola de golfe, num campo de
  1,50 m × 1,30 m.
- Uma câmera vê o campo de cima, e um computador central envia a cada robô a velocidade
  das duas rodas (**tração diferencial**).
- O **FIRASim** simula a modalidade com física 3D (ODE). Ele publica quadros de visão por
  UDP/Protobuf e recebe comandos de roda.
- Usamos o FIRASim original (VSSSLeague, commit `8955749`), **sem modificações**, com o
  robô padrão "Parsian": chassi quadrado de semilado 3,75 cm.

## 2. Objetivo da pesquisa

Verificar se usar o **Univector Field como termo de recompensa** (*reward shaping*)
acelera ou melhora o aprendizado de navegação do **DDPG**, comparando:

1. DDPG com recompensa base (progresso até a bola);
2. DDPG com a recompensa do UVF (Eq. 2: `r = (F̂·v)/vmax − c`);
3. o próprio UVF clássico, como referência sem aprendizado.

**A tarefa.** Um robô azul precisa **encostar na bola**. Três robôs amarelos ficam
parados como obstáculos e podem ser empurrados.

- **Estado** (16 números, [`src/vsss_ai/env.py`](src/vsss_ai/env.py)): posição (2), seno
  e cosseno da orientação (2), velocidade (2), vetor até a bola (2), **direção unitária do
  UVF** (2) e vetores até os 3 adversários (6).
- **Ação:** um número, o **rumo absoluto desejado** em [−π, π]. O controlador diferencial
  ([`controller.py`](src/vsss_ai/controller.py)) converte o rumo em velocidades de roda.
- **Passo:** 0,1 s. **Episódio:** até 600 passos.
- **Sucesso:** **contato físico** entre o chassi (quadrado orientado) e a bola (círculo).
  O critério "centro a menos de 5 cm" foi abandonado: o contato frontal acontece a 5,9 cm.
- **Término:** colisão com adversário, parede ou saída do campo, contato com a bola, ou
  600 passos (tempo esgotado, sem penalidade).

## 3. Univector Field

O UVF ([`src/vsss_ai/uvf.py`](src/vsss_ai/uvf.py)) segue Lim et al., *Evolutionary
Univector Field-based Navigation with Collision Avoidance for Mobile Robot* (IFAC, 2008),
Eqs. 2, 4, 5 e 6. Para cada ponto do campo, ele dá **um vetor de comprimento 1**: a
direção a seguir.

1. **Ir até o alvo:** duas espirais hiperbólicas, horária e anti-horária, ao lado da bola.
2. **Evitar o obstáculo mais próximo:** um obstáculo virtual, deslocado pela velocidade
   relativa, gera a direção de fuga. **A componente tangencial é extensão deste projeto.**
3. **Misturar as duas direções** com um peso gaussiano: 1 se o obstáculo estiver a menos
   de 10,7 cm; perto de 0 se estiver longe.

O UVF clássico segue o campo diretamente: `ação = atan2(uvf_y, uvf_x)`
([`policy.py`](src/vsss_ai/policy.py)).

> A direção do UVF também está **na observação** e reduz a velocidade perto de
> adversários **nos dois braços DDPG**. O experimento isola o efeito do **termo de
> recompensa**.

![Campo UVF](midia/imagens/uvf_classico/uvf_field.png)

## 4. DDPG

DDPG (*Deep Deterministic Policy Gradient*, Lillicrap et al., 2016) é um método
actor-critic para ações contínuas. Implementação em
[`src/vsss_ai/ddpg/`](src/vsss_ai/ddpg/):

| Componente | Arquivo | O que faz |
|---|---|---|
| **Actor** μ(s) | `networks.py` | rede 16 → 256 → 256 → 1, saída `π·tanh`: escolhe o rumo |
| **Critic** Q(s, a) | `networks.py` | rede 17 → 256 → 256 → 1: estima o retorno da ação |
| **Redes-alvo** | `agent.py` (`soft_update`) | cópias lentas: θ' ← (1 − τ)θ' + τθ, τ = 0,005 |
| **Replay buffer** | `replay_buffer.py` | 100.000 transições; batches de 128 sorteados uniformemente |
| **Atualização** | `agent.py` (`update`) | Critic minimiza (Q(s,a) − y)², com y = r + γ(1 − terminated)·Q'(s', μ'(s')); Actor maximiza Q(s, μ(s)) |
| **Exploração** | `agent.py`, `config.py` | 256 passos aleatórios; depois ruído gaussiano de 0,5 → 0,05 rad em 100.000 passos |
| **Treino** | `training.py` | episódio com ruído; 1 atualização por passo |
| **Avaliação** | `evaluation.py` | sem ruído e sem atualização; confere que os pesos não mudaram |
| **Checkpoints** | `checkpoint.py` | gravação atômica com manifesto SHA-256 |

Hiperparâmetros dos perfis executados (`configs/stage24c_pilot_ddpg_*_seed0_v1.json`):
lr do Actor 1e-4, lr do Critic 1e-3, γ 0,99, τ 0,005, batch 128, replay 100.000, até 600
passos por episódio. A tabela completa, com a origem de cada valor, está em
[docs/PARAMETROS_E_EQUACOES.md](docs/PARAMETROS_E_EQUACOES.md).

### Recompensa base × recompensa UVF

As duas variantes usam as **mesmas funções** ([`rewards.py`](src/vsss_ai/rewards.py)),
com parâmetros diferentes:

| | DDPG base | DDPG + UVF |
|---|---|---|
| Termo denso | progresso `d(t−1) − d(t)` | `(F̂·v)/vmax`, com vmax = 0,5 m/s (Eq. 2) |
| Custo por passo | −0,01 | −0,01 (o `c` da Eq. 2) |
| Contato / colisão / parede | +10 / −10 / −10 | +10 / −10 / −10 |
| Tempo esgotado | nada (`truncated`, mantém bootstrap) | idem |

Para 0,30 m/s rumo à bola: base +0,02 por passo; UVF +0,59 por passo. As escalas diferem
~20×, por isso **retornos e valores de Q não são comparáveis** entre os braços:
compara-se a taxa de contato.

## 5. TD3+BC — investigação complementar

> **Não é o DDPG do artigo.** Os 12.000 episódios são de TD3+BC, executados no
> computador do Vi. Dados em [`resultados/td3bc_vi/`](resultados/td3bc_vi/).

**Por que foi investigado.** Um Actor treinado por imitação do UVF (**BC16**, Etapa 19B)
foi usado como ponto de partida do DDPG (Etapa 21). O DDPG **perdia** essa política: as 6
execuções foram paradas pela guarda de Q entre os episódios 105 e 163. Na Etapa 22, só o
TD3 com regularização por demonstrações **preservou** a política.

**O que é.** Implementação em [`src/vsss_ai/ddpg/td3.py`](src/vsss_ai/ddpg/td3.py):

- **TD3** (Fujimoto et al., 2018): dois Critics com alvo pelo mínimo, Actor atrasado e
  suavização do alvo;
- **"+BC"** (inspirado em Fujimoto & Gu, 2021): o Actor também é puxado para as ações do
  UVF especialista. Perda: `−λQ + 2(1 − cos(μ(s_d) − a_d))`.

**Campanha (Etapa 23):** base × uvf (β = 0,01, **somado** à base), seeds 0, 1 e 2, 2.000
episódios cada, todas partindo do BC16.

**Resultado:** 5 de 6 execuções **preservaram** a política pela regra pré-registrada;
médias finais de 95% (base) e 90% (uvf); o shaping UVF **não melhorou**. É um estudo de
**preservação**, não de aprendizado a partir do zero.

Vídeos reais da campanha (telemetria do FIRASim renderizada em 2D) em
[`midia/videos/td3bc_vi/`](midia/videos/td3bc_vi/).

---

## Estrutura do projeto

```
main.py                     ponto de entrada (menu); não treina
demo/                       código do menu: só importa e exibe o código científico
src/vsss_ai/                CÓDIGO CIENTÍFICO
  env.py                    ambiente Gymnasium (estado, passo, término, contato)
  uvf.py                    Univector Field
  controller.py             controlador diferencial (rumo → rodas)
  rewards.py                recompensas base e UVF
  policy.py                 UVF clássico
  firasim_client.py         comunicação UDP/Protobuf com o FIRASim
  ddpg/                     DDPG (networks, agent, replay_buffer, training, evaluation, checkpoint)
                            e TD3/TD3+BC (td3.py)
  imitation/                Behavior Cloning do BC16 (Actor inicial do TD3+BC)
  diagnostics/              instrumentação opcional do treino
ddpg/train.py, evaluate.py  scripts oficiais de treino e avaliação
configs/                    perfis executados, protocolos, cenários e guardas (com hashes)
protocol/generated/         mensagens Protobuf do FIRASim (geradas)
data/stage20b/              replay inicial do TD3+BC
resultados/
  ddpg/                     DDPG base e DDPG + UVF (seed 0), UVF clássico e gráficos
  td3bc_vi/                 TD3+BC, 12.000 episódios (computador do Vi)
  td3bc_validacao400/       TD3+BC, bateria de validação de 400 episódios (notebook principal)
analysis/stage29/           análise final: script, tabelas, testes estatísticos e figuras
midia/                      imagens e vídeos, com índice (midia/INDICE.md)
apresentacao/html/          slides da apresentação (abrir index.html no navegador)
docs/                       guias de estudo, do código e de parâmetros; pré-registros
tools/, scripts/            orquestradores, avaliação do UVF, compilação e execução do FIRASim
tests/                      testes automatizados (sem treino)
IA_FINAL.pdf                artigo final
IA.pdf                      proposta inicial do trabalho
```

Não versionados (locais, ignorados pelo Git): `.venv/` (ambiente Python),
`third_party/` (FIRASim compilado), `logs/` (dados brutos completos, ~1,3 GB) e `saidas/`
(saídas do `main.py`).

## Instalação

Testado em **Ubuntu 24.04** (nativo ou WSL2 no Windows), com Python 3.12.

```bash
# 1. Pacotes do sistema
sudo apt update && sudo apt install -y git build-essential cmake ninja-build \
  qtbase5-dev qt5-qmake libqt5opengl5-dev libgl1-mesa-dev libglu1-mesa-dev \
  libprotobuf-dev protobuf-compiler libode-dev libboost-dev python3-venv

# 2. FIRASim e dependências nos commits validados (vão para third_party/)
bash scripts/obter_dependencias_terceiros.sh
bash scripts/build_firasim.sh

# 3. Ambiente Python (.venv com torch CPU, gymnasium, numpy e protobuf)
bash scripts/setup_python_env.sh

# 4. Opcional: ambiente de análise, para reproduzir as figuras
.venv/bin/python -m pip install -r requirements-analise.txt
```

**No Windows sem WSL:** as opções 4, 5 e 6 do `main.py` funcionam só com a biblioteca
padrão. As opções 1, 2 e 3 exigem as bibliotecas acima; se o WSL e o `.venv` existirem,
o menu oferece reabrir a opção no WSL.

## Como executar o FIRASim

No WSL/Ubuntu, na raiz do projeto:

```bash
./scripts/run_firasim.sh &              # com janela gráfica (WSLg no Windows 11/10)
./scripts/run_firasim.sh --headless &   # sem janela
```

O `main.py` detecta o FIRASim pelos quadros de visão (multicast `224.0.0.1:10002`) e
também pode abri-lo sozinho (`--iniciar-firasim`). O FIRASim roda em tempo real e **não é
determinístico**: um episódio novo pode diferir do gravado.

## Como avaliar os modelos

Pelo menu:

```bash
.venv/bin/python main.py                                   # menu
.venv/bin/python main.py --opcao 3 --checkpoint uvf60 --ao-vivo --cenarios 0:5
```

| Opção | O que faz | Código científico usado |
|---|---|---|
| 1. UVF clássico | estado, campo em setas, controlador e recompensas; avaliação ao vivo no FIRASim | `env`, `uvf`, `controller`, `rewards`, `tools/evaluate_uvf_baseline.py` |
| 2. DDPG base | carrega um checkpoint real (ep. 0, 20 ou 100), mostra Actor, Critic, replay, Bellman e redes-alvo; avaliação ao vivo | `src/vsss_ai/ddpg/checkpoint.py`, `agent.py`, `ddpg/evaluate.py` |
| 3. DDPG + UVF | idem (ep. 0, 60 ou 200) | idem |
| 4. Resultados DDPG | tabelas e figuras, conferidas contra as avaliações brutas | `resultados/ddpg`, `analysis/stage29` |
| 5. TD3+BC | resultados dos 12.000 episódios e um checkpoint TD3+BC da validação | `resultados/td3bc_*`, `td3.py` |
| 6. Arquitetura e parâmetros | fluxo de dados, linhas de cada função e parâmetros lidos dos perfis | — |

A avaliação ao vivo usa os scripts oficiais, é **determinística** (sem ruído), **não
treina** e grava apenas em `saidas/`. Sem o FIRASim, o menu informa que a avaliação ao
vivo **não foi executada** e mostra o resultado gravado, identificado como
**HISTÓRICO**.

Comandos diretos (FIRASim aberto):

```bash
# DDPG ou TD3+BC: avaliação oficial nos 20 cenários
PYTHONPATH=src .venv/bin/python ddpg/evaluate.py resultados/ddpg/uvf_seed0/checkpoints/episode_0060.pt \
  --scenarios configs/stage20b_pilot_evaluation_scenarios_v1.json --output-prefix saidas/uvf60

# UVF clássico nos mesmos cenários e no mesmo modelo de colisão
PYTHONPATH=src .venv/bin/python tools/evaluate_uvf_baseline.py \
  --scenarios configs/stage20b_pilot_evaluation_scenarios_v1.json \
  --collision-model v2_physical_contact --output-prefix saidas/uvf_classico
```

O treinamento (`ddpg/train.py`) **não** é necessário para avaliar o trabalho. Os perfis
executados estão em `configs/stage24c_pilot_ddpg_{base,uvf}_seed0_v1.json` (cópia gravada
pelo treino em `resultados/ddpg/*/experiment_profile.snapshot.json`), e o orquestrador do
treino em `scripts/stage24c_ddpg.sh`.

## Como reproduzir os gráficos

```bash
.venv/bin/python tools/reproduzir_figuras_stage29.py
```

- Executa `analysis/stage29/stage29_analyze.py` sem alterá-lo, grava numa pasta
  temporária e compara o SHA-256 das **33 figuras e tabelas** com
  `analysis/stage29/results/output_hashes.csv`.
- Exige os dados brutos de `logs/` (~1,3 GB, não versionados) e o ambiente de análise
  (`requirements-analise.txt`). Num clone do GitHub, restaure `logs/` do backup.
- Sem `logs/`, a opção 4 do menu confere as tabelas finais contra as avaliações brutas
  versionadas em `resultados/ddpg/`.
- Os gráficos do TD3+BC são os originais da campanha
  (`resultados/td3bc_vi/01_coleta_final_20261117T073345_942874Z/graficos/`), conferidos
  pelo manifesto SHA-256 do pacote.

## Testes

```bash
.venv/bin/python -m pytest -q
```

Sem treinamento. Cobrem importações, UVF, recompensas, DDPG, TD3+BC, checkpoints,
integridade dos resultados, o menu e a reprodução das figuras (quando `logs/` existe). Os
testes de avaliação ao vivo só rodam com o FIRASim aberto.

---

## Limitações científicas

1. **Uma seed por braço DDPG.** Os testes de McNemar comparam políticas específicas nos
   mesmos cenários; não há inferência entre treinamentos.
2. **Orçamento curto.** O DDPG base parou no episódio 107, por decisão operacional (tempo
   de execução, não a guarda). O DDPG + UVF fez 200 dos 2.000 episódios planejados. Não há
   resultado em 2.000 episódios, e as projeções foram rejeitadas
   (`EXPLORATORY_SCENARIOS_ONLY`, Etapa 29).
3. **Só cenários de desenvolvimento** (dev20). Eles também serviram para escolher o
   melhor checkpoint, então o 16/20 é otimista. O conjunto reservado não foi usado.
4. **UVF nos dois braços** (observação e redução de velocidade). Mede-se só o efeito do
   termo de recompensa.
5. **Diferenças em relação ao artigo de referência** (pré-registro 24C, §4–§6): sucesso
   por contato físico; Eq. 2 no lugar do progresso; terminais ±10 e c = 0,01 "a verificar
   no artigo"; τ, warmup e agenda do ruído escolhidos pelo projeto; observação sem
   normalização.
6. **Simulador em tempo real, não determinístico.** Cada decisão de 0,1 s de relógio
   corresponde a 96–112 ms simulados.
7. **Problemas conhecidos, mantidos por fidelidade ao método:** costura ±π na ação;
   Critic único; tempo esgotado sem penalidade, o que deixa "ficar parado" barato (o DDPG
   base passou a terminar por tempo esgotado).
8. **A degradação do DDPG + UVF depois do episódio 60 não foi explicada.** Ela coincide
   com o crescimento do Q e do erro do Critic: co-ocorrência, não causa demonstrada.
9. **TD3+BC não é comparável ao DDPG:** outro algoritmo, Actor inicial que já imita o UVF
   e outra recompensa (β = 0,01 somado à base).

## Documentação

- [docs/GUIA_DE_ESTUDOS.md](docs/GUIA_DE_ESTUDOS.md): do VSSS ao DDPG, em ordem.
- [docs/GUIA_DO_CODIGO.md](docs/GUIA_DO_CODIGO.md): cada arquivo, com exemplos numéricos
  reais.
- [docs/PARAMETROS_E_EQUACOES.md](docs/PARAMETROS_E_EQUACOES.md): parâmetros e equações.
- Pré-registros (método fixado antes de cada execução, conferidos por SHA-256 pelos
  orquestradores): [DDPG, Etapa 24C](docs/STAGE24C_DDPG_PREREGISTRATION.md),
  [TD3+BC, Etapa 23](docs/STAGE23_PREREGISTRATION.md),
  [validação de 400 episódios](docs/STAGE23_VALIDATION_400_PREREGISTRATION.md) e
  [Etapa 22](docs/STAGE22_PREREGISTRATION.md).
- [analysis/stage29/](analysis/stage29/): análise final (`stage29_analyze.py`, tabelas
  e testes estatísticos em `results/stage29_results.json`).
- [IA_FINAL.pdf](IA_FINAL.pdf): artigo final. [IA.pdf](IA.pdf): proposta inicial.
- [apresentacao/html/](apresentacao/html/): slides da apresentação.

## Créditos e licenças

Ver [CREDITOS_E_LICENCAS.md](CREDITOS_E_LICENCAS.md). O FIRASim e suas dependências são
de terceiros (GPL-3.0 / LGPL-3.0) e não são versionados aqui; são baixados por
`scripts/obter_dependencias_terceiros.sh`.

## Referências

- Lim et al. *Evolutionary Univector Field-based Navigation with Collision
  Avoidance for Mobile Robot*. IFAC, 2008.
- T. Lillicrap et al. *Continuous control with deep reinforcement learning*. ICLR, 2016.
- S. Fujimoto, H. van Hoof, D. Meger. *Addressing Function Approximation Error in
  Actor-Critic Methods* (TD3). ICML, 2018.
- S. Fujimoto, S. Gu. *A Minimalist Approach to Offline Reinforcement Learning* (TD3+BC).
  NeurIPS, 2021.
- FIRASim: https://github.com/VSSSLeague/FIRASim
