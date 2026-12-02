# Etapa 24C — Pré-registro: DDPG original (base × UVF), piloto de validação e campanha

Registrado em 2026-11-13, **antes** de qualquer episódio de treino desta etapa. O SHA-256
deste arquivo é gravado nos protocolos `configs/stage24c_pilot_protocol_v1.json` e
`configs/stage24c_ddpg_protocol_v1.json`; o supervisor recusa rodar se ele mudar.
Critérios não podem ser alterados depois de observar resultados. Desvios inevitáveis são
registrados como desvios, com justificativa, no relatório de resultados.

Pergunta do artigo: *Univector Field como Reward Shaping para Navegação de Robôs Móveis
com Aprendizado por Reforço Profundo no VSSS*. Comparação principal: DDPG com recompensa
base × DDPG com recompensa do UVF, ambos comparados ao UVF clássico.

Esta etapa é independente da campanha TD3+BC (Etapa 23, computador do Vi). Nada da
Etapa 23 é reutilizado como estado: nenhum Actor BC16, Critic aquecido, replay,
demonstração ou checkpoint.

## 1. Fonte metodológica e limite desta auditoria

O PDF do artigo não está no repositório. A referência usada foi a especificação da
Etapa 24C: Equação 2, `r = (F̂·v)/vmax − c`, e Tabela III (lr do Actor 1e-4, lr do Critic
1e-3, γ 0,99, replay 100.000, batch 128, ruído 0,5 → 0,05, 2.000 episódios por seed, até
600 passos). Itens que dependem do texto integral do artigo estão marcados como
**verificar no artigo** (seção 4).

## 2. Implementação DDPG utilizada

`src/vsss_ai/ddpg/agent.py` (`DDPGAgent`), o mesmo código das Etapas 5–8, 17 e 21,
sem bloco `algorithm` no perfil (caminho histórico; TD3 e TD3+BC não são carregados):

- 1 Actor: 16 → 256 → 256 → 1, ReLU, saída `π·tanh` (heading absoluto em [−π, π]);
- 1 Critic: (16 + 1) → 256 → 256 → 1, ReLU;
- redes-alvo copiadas na criação, soft update τ = 0,005 após cada atualização;
- Bellman `y = r + γ(1 − terminated)·Q'(s', μ'(s'))`; timeout (`truncated`) mantém o bootstrap;
- Critic por MSE, Actor por `−mean Q(s, μ(s))`, Adam, sem clipping de gradiente;
- replay uniforme circular de 100.000, batch 128;
- 256 passos iniciais com ação uniforme em [−π, π]; atualizações a partir do passo 256,
  1 por passo de ambiente;
- exploração gaussiana σ 0,5 → 0,05 rad, decaimento linear em 100.000 passos, ação recortada em ±π;
- camada de saída do Actor e do Critic iniciada em U(−3e-3, 3e-3) (Lillicrap et al.);
  demais camadas com a inicialização padrão do PyTorch;
- **inicialização aleatória reprodutível**: `seed_everything(seed)` antes de construir as
  redes; nenhum `--init-actor`, `--init-critic` ou `--init-replay`. O checkpoint
  `episode_0000.pt` guarda os pesos iniciais.

Sem TD3, sem dois Critics, sem Behavior Cloning, sem regularização por imitação.

## 3. Observação, ação, ambiente e controlador (iguais nas duas variantes)

- Observação `observation_16_uvf` (16 valores, sem normalização): posição (2), sen/cos da
  orientação (2), velocidade (2), vetor até a bola (2), **direção unitária do UVF (2)**,
  vetores até os 3 adversários (6). A direção UVF está na observação das **duas** variantes,
  como prevê a metodologia; a diferença experimental é só a recompensa.
- Ação: heading absoluto em [−π, π]; controlador diferencial inalterado.
- O ambiente usa o peso gaussiano do UVF para reduzir o avanço até 20% perto do adversário
  mais próximo, **nas duas variantes** (Etapa 13). Isso precisa constar no artigo: as duas
  variantes recebem o UVF na observação e no envelope de velocidade.
- Ambiente `vsss_navigation_env_v2_physical_contact_stage18` (colisão física v2, tolerância
  0,2 mm, faces dos cantos), 600 passos, 0,1 s por passo, prioridade de término
  colisão > fora do campo > parede > contato.

## 4. Recompensas

Decisão do usuário (2026-11-13), registrada antes desta preparação: **na variante UVF a
Equação 2 substitui o termo de distância**. As recompensas diferem por inteiro no termo
denso; o custo por passo e os terminais são iguais.

| Componente | DDPG base | DDPG + UVF |
|---|---|---|
| Termo denso | progresso `d(t−1) − d(t)` (m) | `(F̂·v)/vmax`, `vmax` = 0,5 m/s, `F̂` normalizado |
| Custo por passo | −0,01 | −c, c = 0,01 (dentro da Eq. 2) |
| Contato com a bola | +10 | +10 |
| Colisão com adversário | −10 | −10 |
| Parede / fora do campo | −10 | −10 |
| Timeout (600 passos) | nenhum termo terminal; bootstrap mantido | idem |
| Configuração | `progress_scale` 1, `base_step_penalty` 0,01, `use_uvf_reward` falso | `progress_scale` 0, `base_step_penalty` 0, `uvf_beta` 1, `uvf_relative_step_penalty` 0,01 |

Implementação: **nenhuma função de recompensa foi alterada**. A variante UVF usa as funções
existentes (`base_reward` com progresso e custo zerados, deixando só o terminal, e
`uvf_reward` com β = 1, que é exatamente a Eq. 2). Os logs continuam separando
`base_reward_total` (na variante UVF, só o terminal: −10, 0 ou +10) e `uvf_reward_total`
(a soma da Eq. 2). Perfil identificado como `uvf_eq2_replaces_progress_v1`.

Diferenças em relação às etapas anteriores e pontos a **verificar no artigo**:

1. Etapas 7C–21 usavam `r_base + 0,01·Eq.2` (β = 0,01, soma). Isso deixa de valer aqui.
2. A recompensa base usa o **progresso** (diferença de distâncias), não `−distância`.
   *Verificar no artigo* qual das duas é descrita.
3. Terminais ±10 e o valor de `c` = 0,01: *verificar no artigo*.
4. **Escala.** A velocidade nominal máxima é 0,48 m/s (roda a 24 rad/s × raio 0,02 m; o
   maior valor observado nos dados reais da Etapa 20B foi 0,36 m/s). O progresso por passo
   fica abaixo de 0,05 m; o termo `(F̂·v)/vmax` chega a ±0,96 (±0,72 na velocidade
   observada). O termo denso da variante UVF é ~20× maior por passo, e
   em 600 passos pode somar até ±594 contra ±10 do terminal (na base, o progresso soma no
   máximo a diagonal do campo, 1,98 m). Na Etapa 6 (β = 1, somado à base) 26 de 29 falhas
   tiveram retorno positivo. Consequências: retorno acumulado **não** é métrica de
   desempenho comparável entre variantes; o sucesso é medido por contato; Q tem escalas
   diferentes nas duas variantes.
5. O shaping por produto escalar não é potential-based; não se afirma preservação da
   política ótima.

Limites teóricos de Q (a priori, para a guarda e o critério P5):

- base: `diagonal + 10 = 1,98494 + 10 = 11,98494`; guarda em 2× = 23,9699
  (`configs/stage20b_guard_base_v1.json`, reutilizado sem alteração);
- UVF: `0,99/(1 − 0,99) + 10 = 109,0` (supõe |v| ≤ vmax e horizonte infinito pelo bootstrap
  dos timeouts); guarda em 2× = 218,0 (`configs/stage24c_guard_uvf_eq2_v1.json`).

## 5. Critério de sucesso

Decisão do usuário: **contato físico + métrica de 5 cm**.

- Sucesso (término do episódio, recompensa +10, taxa de sucesso): contato quadrado–círculo
  do chassi com a bola (`oriented_square_circle_contact_v1`), idêntico para UVF clássico,
  DDPG base e DDPG + UVF.
- O artigo define sucesso como chegar a menos de 5 cm do alvo. Com robô de semilado
  3,75 cm e bola de raio 2,15 cm, o contato frontal ocorre a 5,9 cm entre centros: "centro
  a < 5 cm" é inatingível sem penetração. Contato e "< 5 cm" **não** são o mesmo critério.
- Métrica secundária, só de relatório (não termina episódio nem dá recompensa): nas
  avaliações determinísticas, a menor **folga** entre o chassi (quadrado orientado) e a
  superfície da bola ao longo do episódio, e a fração de episódios com folga ≤ 5 cm.
  Calculada depois, a partir das trajetórias gravadas (pose do robô e posição da bola em
  cada passo). Também se registra a menor distância entre centros.

## 6. Hiperparâmetros × Tabela III

| Parâmetro | Tabela III | Perfis 24C | Situação |
|---|---|---|---|
| lr do Actor | 1e-4 | 1e-4 | igual |
| lr do Critic | 1e-3 | 1e-3 | igual |
| γ | 0,99 | 0,99 | igual |
| Replay | 100.000 | 100.000 | igual |
| Batch | 128 | 128 | igual |
| Ruído | 0,5 → 0,05 | gaussiano 0,5 → 0,05 rad, linear em 100.000 passos | valores iguais; a agenda não está na Tabela III |
| Episódios por seed | 2.000 | 2.000 (piloto: 200) | igual |
| Passos por episódio | 600 | 600 | igual |
| Camadas ocultas | 256, 256, ReLU | 256, 256, ReLU | igual |
| τ | — | 0,005 | escolha do projeto (Etapa 5) |
| Passos aleatórios iniciais / início das atualizações | — | 256 / 256 | escolha do projeto (Etapa 7) |
| Atualizações por passo | — | 1 | escolha do projeto |
| Normalização da observação | — | nenhuma | escolha do projeto |

Diferenças em relação às Etapas 20B–21: `warmup_steps` e `update_after_steps` voltam de 1
para 256 (lá o Actor partia do BC16 e o replay vinha pré-preenchido; aqui partem do zero);
a recompensa UVF muda (seção 4). Nenhum outro valor muda.

## 7. Histórico de degradação (resumo da auditoria)

**A. Defeitos de implementação já corrigidos.**
- Colisão: contato em repouso com parede/adversário não detectado e faces dos cantos
  ausentes → modelo `v2_physical_contact` (Etapa 18; v1 detectava 19/34 contatos, v2 34/34).
- Retomada que voltava silenciosamente ao ambiente v1 e avaliação sempre v1 → corrigidos
  na Etapa 19A.
- Checkpoints sem rollback fiel → checkpoints atômicos com manifesto e recuperação do último
  íntegro (Etapa 7B).
- Escala do shaping que dominava o terminal → tratada nas Etapas 7B/7C com β = 0,01; nesta
  etapa a escala volta à Eq. 2 literal por decisão metodológica (seção 4).
- Verificados sem defeito (Etapas 13 e 20A.3): eixos, sinal das rodas, semântica da ação,
  Bellman, término × truncamento, alinhamento estado–ação–recompensa, replay, gradiente.

**B. Problemas ainda presentes (não alterados, por fidelidade ao método).**
- Costura ±π: a ação é um ângulo bruto; |Q(s,π) − Q(s,−π)| ≈ 60–70% da faixa de Q entre ações.
- Critic único sem calibração; ∂Q/∂a com direção no nível do acaso nos Critics da 20A.3.
- Timeout sem penalidade terminal e com bootstrap: parar custa ~−1 descontado, colidir ~−10.
- Observações sem normalização (metros, m/s e vetores unitários misturados).

**C. Instabilidade própria do treinamento.** Na única execução longa com inicialização
aleatória (`stage7_base_seed0`, colisão v1), o sucesso no treino subiu de 15% (ep. 0–99)
para 46% (ep. 100–299). Depois, Q médio passou do limite físico (~12) por volta do
ep. 300–400, chegou a 174, e o sucesso caiu para 2–7% sem recuperar. As avaliações
determinísticas foram de 4/12 (ep. 200 e 400) a 0/12 (ep. 1000–2000). A Etapa 17 (100
episódios, aleatório) mostrou o mesmo início: Q de −0,2 a 5,3. Foi diagnosticado como
superestimação e deriva do Critic único, sem anomalia numérica e sem erro de Bellman.
A exploração cai para 0,05 rad depois de ~100.000 passos (~ep. 300).

**D. BC16 × inicialização aleatória.** Nas Etapas 21–22 o Actor partia do BC16 (~98% de
contato). Qualquer deriva era perda da imitação, e as seis execuções DDPG pararam pela
guarda de Q entre os episódios 105 e 163. A pergunta lá era preservação. Aqui ela é
aprendizado a partir do zero. O resultado da Etapa 21 não prova que o DDPG aleatório falha,
e a baixa taxa de sucesso histórica não prova ausência de aprendizado: a Etapa 7 mostrou
aprendizado inicial seguido de colapso.

## 8. Piloto de validação (a executar só após revisão destes critérios)

Protocolo `configs/stage24c_pilot_protocol_v1.json`.

- Execuções: DDPG base seed 0 e DDPG + UVF seed 0, nessa ordem, até 200 episódios cada
  (máximo 400 episódios de treino). Perfis
  `configs/stage24c_pilot_ddpg_{base,uvf}_seed0_v1.json`, idênticos aos perfis definitivos da
  seed 0 exceto pelo bloco `execution`.
- Cenários de treino: `reset_seed = 10.000.000 + 100.000·seed + episódio`, iguais nas duas variantes.
- Avaliação determinística (ruído 0) nos 20 cenários de desenvolvimento
  `configs/stage20b_pilot_evaluation_scenarios_v1.json` (os mesmos das Etapas 20B–23, não
  reservados), antes do primeiro episódio e a cada 20 episódios: 11 avaliações por execução.
- Checkpoint a cada 20 episódios, mais `episode_0000.pt`.
- Referência do UVF clássico: uma avaliação determinística nos mesmos 20 cenários, mesmo
  ambiente v2, sem aprendizado, gravada no diretório do piloto.
- Guarda: Q médio do episódio acima de 2× o limite teórico da variante por 5 episódios
  seguidos → parada segura e registro; **não** é retomada. A regra de queda de contato da
  guarda compara com a avaliação inicial; com política aleatória ela fica praticamente
  inerte, e isso é declarado aqui.
- Diretório: `logs/stage24c_ddpg_pilot/`. Trava global do simulador compartilhada com a
  Etapa 23: piloto, campanha DDPG e TD3+BC nunca usam o FIRASim ao mesmo tempo.
- Duração estimada: 4–10 h no total (episódios de treino de até 60 s; avaliações de 20
  episódios de até 60 s cada).

Critérios, por variante (calculados automaticamente pelo relatório):

| # | Critério | Regra |
|---|---|---|
| P1 | Execução concluída | `completed` com 200 episódios, sem parada pela guarda |
| P2 | Integridade numérica | 0 anomalias numéricas no treino e nas avaliações; perdas e Q finitos |
| P3 | Atualizações reais | `atualizações = passos − 255` e pesos do Actor **e** do Critic diferentes entre `episode_0000.pt` e o checkpoint final |
| P4 | Recompensa conforme a seção 4 | base: shaping total 0 em todo episódio; UVF: termo base de cada episódio ∈ {−10, 0, +10} e shaping ≠ 0 |
| P5 | Q dentro do limite teórico | média do Q dos últimos 20 episódios ≤ limite da variante (11,985 base; 109 UVF) |
| P6 | Evolução observável | (a) contato no treino nos ep. 101–200 ≥ ep. 1–100 + 5 p.p., **ou** (b) maior contato determinístico entre os ep. 20–200 ≥ contato no ep. 0 + 10 p.p. (2 de 20 cenários) |

Veredito do piloto:

- `APTO_PARA_REVISAO_DA_CAMPANHA`: P1–P5 nas duas variantes e P6 em pelo menos uma.
- `FUNCIONAL_SEM_SINAL_DE_APRENDIZADO`: P1–P5 nas duas, P6 em nenhuma. A campanha exige
  decisão explícita do grupo.
- `NAO_APROVADO`: qualquer P1–P5 reprovado. Investigar antes de qualquer campanha.

Não se exige taxa mínima de sucesso (os modelos partem do zero). O piloto tem uma seed e
20 cenários: **não** compara recompensas e não sustenta superioridade de nenhuma variante.
P5 reprovado é o sinal precoce da deriva observada na Etapa 7.

**Alcance de P6.** P6 é só um **indício inicial de aprendizado** em 200 episódios. Não
demonstra convergência, estabilidade em horizonte longo nem superioridade de uma recompensa
sobre a outra. Na Etapa 7, um ganho inicial desse tipo foi seguido de colapso.

## 9. Campanha definitiva (preparada, bloqueada)

Protocolo `configs/stage24c_ddpg_protocol_v1.json`, perfis
`configs/stage24c_ddpg_{base,uvf}_seed{0,1,2}_v1.json` com `execution_authorized: false`. O
`ddpg/train.py` recusa esses perfis até uma autorização explícita posterior ao piloto (que
muda o campo, recalcula os hashes e é registrada).

- 6 execuções × 2.000 episódios = 12.000. Ordem alternada da Etapa 7A: base0, uvf0, uvf1,
  base1, base2, uvf2.
- Base e UVF de uma mesma seed: mesma inicialização das redes, mesmos cenários de treino,
  mesmas seeds de ruído e replay; diferem só na recompensa (bloco `reward`).
- Avaliação determinística antes do primeiro episódio e a cada 100; checkpoint a cada 100.
- Guarda proposta: a mesma do piloto. A política final da guarda é confirmada (ou revista,
  com justificativa) após o piloto e antes de autorizar a campanha.
- Seleção de checkpoint: entre as avaliações (ep. 0, 100, …, 2.000), maior taxa de contato;
  empate → menor taxa de colisão (adversário + parede); empate → episódio mais cedo. O
  checkpoint final (ep. 2.000 ou parada) também é relatado.
- Relato: cada seed; média e desvio-padrão amostral (ddof = 1) entre as 3 seeds; diferenças
  pareadas base − UVF por seed; denominadores explícitos; passos até o contato só entre
  sucessos.
- Comparação com o UVF clássico no conjunto final reservado (`final60`): só depois de
  congelar checkpoints e com autorização própria. O `final60` não é usado nesta etapa.

## 10. Diferenças metodológicas preservadas (a declarar no artigo)

Registradas na auditoria e mantidas sem alteração:

1. **Recompensas terminais**: +10 (contato), −10 (adversário), −10 (parede/fora do campo),
   nenhuma no timeout. Valores do projeto; *verificar no artigo*.
2. **Critério de sucesso**: contato físico chassi–bola (v2), e não "< 5 cm do alvo", que é
   inatingível entre centros no FIRASim. A folga ≤ 5 cm é só métrica secundária.
3. **Escala das recompensas**: o termo da Eq. 2 é ~20× maior por passo que o progresso da
   base. O retorno acumulado não é comparável entre variantes; o Q também não.
4. **Composição**: na variante UVF a Eq. 2 **substitui** o progresso. Custo por passo e
   terminais são iguais nas duas variantes.
5. **Recompensa base**: progresso (diferença de distâncias), não `−distância`; *verificar no artigo*.
6. **UVF nas duas variantes**: direção UVF na observação e redução de velocidade do controlador.
7. Valores fora da Tabela III: τ = 0,005, 256 passos aleatórios iniciais, ruído linear em
   100.000 passos, sem normalização da observação.

## 11. Aprovação

Configuração técnica aprovada pelo usuário em 2026-11-13 (Etapa 24C.1), antes de qualquer
episódio de treino desta etapa. Critérios P1–P6 mantidos como apresentados. Piloto e
campanha não iniciados.

## 12. Proibições

Sem alteração de Actor, Critic, recompensas implementadas, controlador, física, UVF,
critérios ou perfis depois deste registro; sem TD3/BC; sem reutilizar estados da Etapa 23;
sem `final60`; sem instâncias paralelas do FIRASim; sem retomar execução parada pela guarda.
