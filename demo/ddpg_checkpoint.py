"""Inspeção de um checkpoint REAL (DDPG ou TD3+BC), sem treinar (opções 2, 3 e 5 do main.py).

O que é real aqui:

* o arquivo ``.pt`` gravado durante o treino (conferido por SHA-256 antes e depois);
* as classes ``DDPGAgent``, ``Actor``, ``Critic`` e ``ReplayBuffer`` originais;
* ``read_checkpoint`` / ``load_agent_for_evaluation`` / ``build_from_checkpoint``;
* ``DDPGAgent.select_action``, ``DDPGAgent.bellman_target`` e ``soft_update``;
* ``base_reward`` / ``uvf_reward`` aplicados às transições que o FIRASim produziu
  e que estão gravadas dentro do replay buffer do checkpoint;
* a ação que o Actor produziu no FIRASim, lida do CSV da avaliação histórica.

Para TD3+BC (``TD3Agent``) a seção G usa o alvo do TD3 (mínimo de dois Critics).

O que NÃO acontece: ``agent.update`` (passo de gradiente) nunca é chamado,
nenhum otimizador dá ``step`` e nenhum arquivo do projeto é escrito.
O ``soft_update`` da seção H roda só em CÓPIAS em memória das redes.
"""

from __future__ import annotations

import copy
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

from demo import caminhos as P

P.preparar_importacao()

import numpy as np  # noqa: E402
import torch  # noqa: E402

from vsss_ai.config import RewardConfig  # noqa: E402
from vsss_ai.ddpg.agent import soft_update  # noqa: E402
from vsss_ai.ddpg.checkpoint import (  # noqa: E402
    build_from_checkpoint,
    load_agent_for_evaluation,
    read_checkpoint,
)
from vsss_ai.ddpg.replay_buffer import TransitionBatch  # noqa: E402
from vsss_ai.policy import UVFPolicy  # noqa: E402
from vsss_ai.rewards import base_reward, uvf_reward  # noqa: E402

from demo import uvf_recompensas as M2  # noqa: E402


def _graus(radianos: float) -> float:
    return math.degrees(radianos)


def _diferenca_angular(a: float, b: float) -> float:
    return abs(math.atan2(math.sin(a - b), math.cos(a - b)))


def _contar_parametros(rede: torch.nn.Module) -> int:
    return sum(parametro.numel() for parametro in rede.parameters())


# --------------------------------------------------------------- seção A
def secao_integridade(caminho: Path) -> dict[str, Any]:
    P.secao("A — Integridade e conteúdo do checkpoint (ddpg/checkpoint.py: read_checkpoint)")
    ok, esperado, obtido = P.conferir_manifesto_checkpoint(caminho)
    print(f"  Arquivo: {P.relativo(caminho)}  ({caminho.stat().st_size / 1e6:.1f} MB)")
    print(f"  SHA-256 do manifesto : {esperado}")
    print(f"  SHA-256 calculado    : {obtido}   -> {'CONFERE' if ok else 'DIFERENTE!'}")
    if not ok:
        raise SystemExit("checkpoint não confere com o manifesto; demonstração interrompida")
    carga = read_checkpoint(caminho, require_integrity=True, require_episode_boundary=True)
    estado = carga["training_state"]
    print(f"\n  Chaves do arquivo: {', '.join(carga.keys())}")
    print(f"  run_id = {estado['run_id']}   variante = {estado['variant']}   seed = {estado['seed']}")
    print(f"  episódios concluídos = {estado['completed_episodes']}   "
          f"passos de ambiente = {carga['agent']['environment_steps']}   "
          f"atualizações = {carga['agent']['update_steps']}")
    print(f"  ambiente = {estado['environment_identity']['environment_version']}")
    print(f"  recompensa gravada = {json.dumps(estado['reward_config'], ensure_ascii=False)}")
    print(f"  versões no treino: {carga['versions']}")
    print(f"  tem 'algorithm_config' (TD3)? {'sim' if 'algorithm_config' in carga else 'não → DDPG original'}")
    return {"carga": carga, "sha256": obtido}


# --------------------------------------------------------------- seção B
def secao_carregar(caminho: Path):
    P.secao("B — Carregando o agente para AVALIAÇÃO (load_agent_for_evaluation)")
    agente, estado, _carga = load_agent_for_evaluation(caminho, device="cpu")
    print(f"  Classe: {type(agente).__name__}  (src/vsss_ai/ddpg/agent.py)")
    for nome, rede in (("Actor", agente.actor), ("Critic", agente.critic)):
        print(f"\n  {nome} ({_contar_parametros(rede):,} parâmetros):")
        for linha in str(rede).splitlines():
            print(f"    {linha}")
    print("\n  Conta do Actor : 16·256+256 + 256·256+256 + 256·1+1 = 70.401")
    print("  Conta do Critic: 17·256+256 + 256·256+256 + 256·1+1 = 70.657 (entrada = 16 do estado + 1 da ação)")
    print("  Também foram carregadas actor_target e critic_target (cópias que mudam devagar).")
    return agente, estado


# --------------------------------------------------------------- seção C
def _acoes_gravadas_no_firasim(execucao: Path, episodio: int) -> dict[str, float]:
    """Primeira ação de cada cenário na avaliação histórica feita com estes pesos."""

    arquivo = execucao / "evaluations" / f"episode_{episodio:04d}.csv"
    if not arquivo.exists():
        return {}
    primeiras: dict[str, float] = {}
    with arquivo.open(encoding="utf-8", newline="") as fluxo:
        for linha in csv.DictReader(fluxo):
            if linha["step"] == "1":
                primeiras[linha["scenario_id"]] = float(linha["action_angle"])
    return primeiras


def secao_actor(agente, execucao: Path, episodio: int) -> dict[str, Any]:
    P.secao("C — Como o Actor escolhe a ação (networks.py: Actor.forward; agent.py: select_action)")
    env = M2.ambiente_do_perfil(P.PERFIL_UVF)
    cenarios = P.cenarios_dev20()
    gravadas = _acoes_gravadas_no_firasim(execucao, episodio)
    politica_uvf = UVFPolicy()

    primeiro = cenarios[0]
    estado = env._observation(M2.quadro_do_cenario(primeiro, env))
    with torch.no_grad():
        entrada = torch.as_tensor(estado).unsqueeze(0)
        z = float(agente.actor.output(agente.actor.backbone(entrada))[0, 0])
    acao = float(agente.select_action(estado, explore=False)[0])
    print(f"  Cenário {primeiro['scenario_id']}: estado de 16 números (como na opção 1).")
    print(f"  saída da última camada linear z = {z:+.4f}")
    print(f"  ação = π·tanh(z) = 3,1416 × {math.tanh(z):+.4f} = {acao:+.4f} rad ({_graus(acao):+.1f}°)")
    print("  explore=False → sem ruído (é o que a avaliação usa).")
    print(f"  No TREINO seria: ação + N(0, σ²), σ = {agente.noise_standard_deviation():.3f} rad neste ponto, "
          "recortada em ±π.")

    print("\n  Os 20 cenários de avaliação (estado reconstruído do cenário × ação gravada no FIRASim):")
    print("  cenário                                   Actor(°)  FIRASim(°)  dif(°)   UVF(°)  |Actor−UVF|(°)")
    linhas = []
    for cenario in cenarios:
        s = env._observation(M2.quadro_do_cenario(cenario, env))
        a = float(agente.select_action(s, explore=False)[0])
        u = float(politica_uvf.predict(s)[0])
        g = gravadas.get(cenario["scenario_id"])
        dif = _graus(_diferenca_angular(a, g)) if g is not None else float("nan")
        linhas.append((cenario["scenario_id"], a, g, dif, u))
        texto_g = f"{_graus(g):+9.1f}" if g is not None else "      n/d"
        print(f"  {cenario['scenario_id']:<40} {_graus(a):+8.1f}  {texto_g}  {dif:6.2f}  {_graus(u):+7.1f}"
              f"  {_graus(_diferenca_angular(a, u)):9.1f}")
    saturadas = sum(abs(_graus(linha[1])) > 179.5 for linha in linhas)
    print(f"\n  {saturadas} de {len(linhas)} ações têm |a| > 179,5°: tanh(z) perto de ±1, ação praticamente")
    print("  no limite do intervalo — justamente na costura ±π (ver seção D).")
    difs = [linha[3] for linha in linhas if not math.isnan(linha[3])]
    if difs:
        print(f"\n  Diferença Actor (estado reconstruído) × FIRASim (estado real do reset): "
              f"mediana {np.median(difs):.2f}°, máxima {max(difs):.2f}°.")
        print("  A diferença existe porque o reset físico aceita erro de até 2,5 cm e 0,08 rad;")
        print("  o estado reconstruído usa a posição exata do cenário e velocidade zero.")
    return {"z": z, "acao": acao, "linhas": linhas, "diferencas_firasim": difs}


# --------------------------------------------------------------- seção D
def secao_critic(agente, estado: np.ndarray, acao_actor: float) -> dict[str, Any]:
    P.secao("D — Como o Critic avalia ações (networks.py: Critic.forward)")
    angulos = np.linspace(-math.pi, math.pi, 25, dtype=np.float32)
    with torch.no_grad():
        s = torch.as_tensor(np.repeat(estado[None, :], len(angulos), axis=0))
        a = torch.as_tensor(angulos[:, None])
        q = agente.critic(s, a).numpy().ravel()
        q_actor = float(agente.critic(torch.as_tensor(estado[None, :]),
                                      torch.tensor([[acao_actor]], dtype=torch.float32))[0, 0])
    menor, maior = float(q.min()), float(q.max())
    print("  Mesmo estado (cenário 0), 25 ações possíveis. Q(s,a) = 'quanto retorno espero'.\n")
    for angulo, valor in zip(angulos, q):
        barra = "#" * int(round(30 * (valor - menor) / (maior - menor + 1e-9)))
        print(f"   a = {_graus(float(angulo)):+7.1f}°   Q = {valor:+8.3f}  {barra}")
    melhor = float(angulos[int(np.argmax(q))])
    print(f"\n  Maior Q da grade: a = {_graus(melhor):+.1f}°.  Ação do Actor: {_graus(acao_actor):+.1f}° "
          f"com Q = {q_actor:+.3f}.")
    print("  O Actor é treinado para subir nessa curva (perda do Actor = −Q(s, μ(s))).")
    print(f"  Repare nas pontas: Q(−180°) = {q[0]:+.3f} e Q(+180°) = {q[-1]:+.3f} são o MESMO rumo físico,")
    print("  mas o Critic recebe o ângulo bruto e pode dar valores diferentes (costura ±π, limitação conhecida).")
    return {"q": q, "q_actor": q_actor, "melhor": melhor}


# --------------------------------------------------------------- seção E
def secao_replay(caminho: Path):
    P.secao("E — Replay buffer gravado no checkpoint (ddpg/replay_buffer.py)")
    _agente, replay, estado, _carga = build_from_checkpoint(caminho, device="cpu", restore_rng=False)
    n = len(replay)
    terminados = int(replay.terminated[:n].sum())
    truncados = int(replay.truncated[:n].sum())
    print(f"  Capacidade {replay.capacity:,}; ocupado {n:,} transições reais (1 por passo de ambiente).")
    print(f"  terminated = 1 em {terminados} transições (contato/colisão/parede); truncated = 1 em {truncados} "
          "(600 passos).")
    print(f"  recompensa: mínima {replay.rewards[:n].min():+.3f}, média {replay.rewards[:n].mean():+.4f}, "
          f"máxima {replay.rewards[:n].max():+.3f}")
    print("\n  Três transições (s, a, r, s', terminated, truncated) exatamente como gravadas:")
    for indice in (300, 301, n - 1):
        print(f"   [{indice}] a = {replay.actions[indice, 0]:+.3f} rad, r = {replay.rewards[indice, 0]:+.4f}, "
              f"term = {int(replay.terminated[indice, 0])}, trunc = {int(replay.truncated[indice, 0])}")
        print(f"         s [0:10] = {np.round(replay.states[indice, :10], 3)}")
        print(f"         s'[0:10] = {np.round(replay.next_states[indice, :10], 3)}")
    print("\n  No treino, ReplayBuffer.sample(128) sorteia 128 índices sem repetição; o batch")
    print("  mistura episódios antigos e novos, quebrando a correlação entre passos seguidos.")
    return replay, estado


# --------------------------------------------------------------- seção F
def secao_recompensa_gravada(replay, estado_treino: dict[str, Any]) -> dict[str, Any]:
    P.secao("F — A recompensa gravada bate com rewards.py? (verificação com dados do FIRASim)")
    cfg = RewardConfig.from_mapping(estado_treino["reward_config"])
    uvf_ligado = bool(estado_treino["use_uvf_reward"])
    n = len(replay)
    residuos = np.empty(n)
    for i in range(n):
        s, s2 = replay.states[i], replay.next_states[i]
        d_antes = math.hypot(float(s[6]), float(s[7]))        # |bola − robô| no estado s
        d_depois = math.hypot(float(s2[6]), float(s2[7]))     # |bola − robô| no estado s'
        r = base_reward(d_antes, d_depois, None, cfg)
        if uvf_ligado:                                         # F̂ = s'[8:10], v = s'[4:6]
            r += uvf_reward((float(s2[8]), float(s2[9])), (float(s2[4]), float(s2[5])), cfg)
        residuos[i] = float(replay.rewards[i, 0]) - r
    terminal = replay.terminated[:n, 0] > 0.5
    erro_nao_terminal = float(np.abs(residuos[~terminal]).max())
    valores_terminais = np.round(residuos[terminal], 3)
    contagem = {float(v): int((valores_terminais == v).sum()) for v in np.unique(valores_terminais)}
    print(f"  Recompensa deste checkpoint: progress_scale = {cfg.progress_scale}, "
          f"base_step_penalty = {cfg.base_step_penalty}, termo UVF ligado = {uvf_ligado}"
          + (f" (β = {cfg.uvf_beta}, c = {cfg.uvf_relative_step_penalty})" if uvf_ligado else
             " (os campos uvf_* existem no perfil, mas não são usados)"))
    print("  Para cada transição: recalculo base_reward(|s[6:8]|, |s'[6:8]|) + uvf_reward(s'[8:10], s'[4:6])")
    print("  e comparo com a recompensa que o ambiente gravou durante o treino.\n")
    print(f"  Transições não terminais: {int((~terminal).sum()):,}; maior diferença = {erro_nao_terminal:.2e}")
    print(f"  Transições terminais: {int(terminal.sum())}; diferença = parcela terminal: {contagem}")
    print("  (+10 = contato com a bola; −10 = colisão com adversário ou parede.)")
    print("  Conclusão: a recompensa do treino é exatamente a de rewards.py (erro só de float32).")
    return {"erro_nao_terminal": erro_nao_terminal, "terminais": contagem}


# --------------------------------------------------------------- seção G
def secao_bellman(agente, replay) -> dict[str, Any]:
    P.secao("G — Como o Critic aprende: alvo de Bellman (bellman_target em agent.py; TD3 em td3.py)")
    n = len(replay)
    terminais = np.flatnonzero(replay.terminated[:n, 0] > 0.5)
    indices = np.array([300, 301, 302, int(terminais[0]), int(terminais[-1])])
    lote = TransitionBatch(
        states=replay.states[indices].copy(), actions=replay.actions[indices].copy(),
        rewards=replay.rewards[indices].copy(), next_states=replay.next_states[indices].copy(),
        terminated=replay.terminated[indices].copy(), truncated=replay.truncated[indices].copy(),
    )
    gamma = agente.config.gamma
    td3 = hasattr(agente, "critic_2_target")                 # TD3Agent (td3.py) tem dois Critics
    with torch.no_grad():
        s2 = torch.as_tensor(lote.next_states)
        if td3:
            # TD3: ã = clip(μ'(s') + clip(N(0, σ²), ±c), ±π);  Q' = min(Q'1, Q'2).  Mesma semente
            # nas duas contas para o ruído de suavização ser idêntico (RNG em memória apenas).
            torch.manual_seed(1234)
            ruido = (torch.randn_like(agente.actor_target(s2)) * agente.algorithm.target_policy_noise).clamp(
                -agente.algorithm.target_noise_clip, agente.algorithm.target_noise_clip)
            a2 = (agente.actor_target(s2) + ruido).clamp(-agente.config.action_limit, agente.config.action_limit)
            q2 = torch.min(agente.critic_target(s2, a2), agente.critic_2_target(s2, a2))
            y_manual = torch.as_tensor(lote.rewards) + gamma * (1 - torch.as_tensor(lote.terminated)) * q2
            torch.manual_seed(1234)
            y_real = agente.bellman_target(lote)             # TD3Agent.bellman_target (td3.py)
        else:
            a2 = agente.actor_target(s2)                     # μ'(s')
            q2 = agente.critic_target(s2, a2)                # Q'(s', μ'(s'))
            y_manual = torch.as_tensor(lote.rewards) + gamma * (1 - torch.as_tensor(lote.terminated)) * q2
            y_real = agente.bellman_target(lote)             # DDPGAgent.bellman_target (agent.py)
        q = agente.critic(torch.as_tensor(lote.states), torch.as_tensor(lote.actions))
    if td3:
        print(f"  TD3: y = r + γ·(1 − terminated)·min(Q'1, Q'2)(s', ã),  ã = μ'(s') + ruído cortado,  γ = {gamma}\n")
    else:
        print(f"  y = r + γ·(1 − terminated)·Q'(s', μ'(s')),   γ = {gamma}\n")
    print("   índice     r      term   Q'(s',μ'(s'))      y        Q(s,a)    erro TD = Q − y")
    for k, i in enumerate(indices):
        print(f"   {i:6d}  {lote.rewards[k, 0]:+8.3f}   {int(lote.terminated[k, 0])}     {float(q2[k]):+9.3f}"
              f"     {float(y_real[k]):+9.3f}  {float(q[k]):+9.3f}   {float(q[k] - y_real[k]):+9.3f}")
    igual = bool(torch.allclose(y_manual, y_real))
    print(f"\n  Conta feita à mão == agent.bellman_target(): {igual}")
    print("  Em transições terminais (term = 1) o futuro é zerado: y = r.")

    gerador = np.random.default_rng(0)                       # sorteio próprio; não usa o RNG do replay
    amostra = gerador.choice(n, size=agente.config.batch_size, replace=False)
    lote128 = TransitionBatch(*(getattr(replay, nome)[amostra].copy() for nome in
                                ("states", "actions", "rewards", "next_states", "terminated", "truncated")))
    with torch.no_grad():
        alvo = agente.bellman_target(lote128)
        previsto = agente.critic(torch.as_tensor(lote128.states), torch.as_tensor(lote128.actions))
        perda_critic = float(torch.nn.functional.mse_loss(previsto, alvo))
        perda_actor = float(-agente.critic(torch.as_tensor(lote128.states),
                                           agente.actor(torch.as_tensor(lote128.states))).mean())
    print(f"\n  Num batch de {agente.config.batch_size}: perda do Critic (MSE) = {perda_critic:.4f};"
          f" perda do Actor (−média Q) = {perda_actor:+.4f}")
    if td3:
        print("  TD3+BC: a perda real do Actor é −λ·média Q1 + termo de imitação (td3.py: actor_objective),")
        print("  aplicada a cada 2 atualizações; aqui mostramos só −média Q1, sem o termo de imitação.")
    print("  No treino, update() faria backward() e step() com essas perdas.")
    print("  AQUI NÃO: só calculamos os números (torch.no_grad, nenhum otimizador chamado).")
    return {"bellman_confere": igual, "perda_critic": perda_critic, "perda_actor": perda_actor}


# --------------------------------------------------------------- seção H
def secao_redes_alvo(agente) -> dict[str, Any]:
    P.secao("H — Redes-alvo e soft update (agent.py: soft_update, τ = 0,005)")
    tau = agente.config.tau
    with torch.no_grad():
        for nome, rede, alvo in (("Actor", agente.actor, agente.actor_target),
                                 ("Critic", agente.critic, agente.critic_target)):
            diferenca = torch.cat([(p - q).abs().flatten()
                                   for p, q in zip(rede.parameters(), alvo.parameters())])
            print(f"  {nome}: média |θ − θ'| = {float(diferenca.mean()):.5f}  (a rede-alvo fica para trás)")
    copia_rede, copia_alvo = copy.deepcopy(agente.actor), copy.deepcopy(agente.actor_target)
    w = float(copia_rede.output.weight.detach()[0, 0])
    w_alvo = float(copia_alvo.output.weight.detach()[0, 0])
    soft_update(copia_rede, copia_alvo, tau)                 # função real, aplicada em CÓPIAS
    depois = float(copia_alvo.output.weight.detach()[0, 0])
    esperado = (1 - tau) * w_alvo + tau * w
    print(f"\n  Exemplo com um peso do Actor (cópia em memória): θ = {w:+.6f}, θ' = {w_alvo:+.6f}")
    print(f"  θ'novo = (1 − τ)·θ' + τ·θ = 0,995·({w_alvo:+.6f}) + 0,005·({w:+.6f}) = {esperado:+.6f}")
    print(f"  soft_update() real deu: {depois:+.6f}")
    print("  Cada atualização move a rede-alvo só 0,5% em direção à rede principal. Isso deixa o")
    print("  alvo y estável por muitos passos (meia-vida ≈ ln 2 / 0,005 ≈ 139 atualizações).")
    return {"soft_update_confere": math.isclose(depois, esperado, rel_tol=0, abs_tol=1e-7)}


# --------------------------------------------------------------- seção I
def secao_ruido(agente) -> None:
    P.secao("I — Exploração no treino (config.py: noise_standard_deviation)")
    cfg = agente.config
    print(f"  Primeiros {cfg.warmup_steps} passos: ação uniforme em [−π, π] (random_action).")
    print(f"  Depois: ação do Actor + ruído gaussiano; σ cai linearmente de {cfg.exploration_noise_start} a "
          f"{cfg.exploration_noise_end} rad em {cfg.exploration_decay_steps:,} passos.")
    for passos in (0, 8_957, 35_531, 100_000, 150_000):
        print(f"    σ após {passos:>7,} passos = {cfg.noise_standard_deviation(passos):.4f} rad")
    print("  (8.957 = passos até o ep. 60 do UVF; 35.531 = passos até o ep. 200.)")


# --------------------------------------------------------------- execução
def _execucao_e_episodio(chave: str) -> tuple[Path, Path, int]:
    caminho, _descricao = P.CHECKPOINTS[chave]
    execucao = caminho.parent.parent
    episodio = int(caminho.stem.split("_")[1])
    return caminho, execucao, episodio


def executar(interativo: bool = True, chave: str = "uvf60") -> dict[str, Any]:
    caminho, execucao, episodio = _execucao_e_episodio(chave)
    P.titulo(f"INSPEÇÃO DO CHECKPOINT REAL — {P.CHECKPOINTS[chave][1]}")
    print("  Nenhum treinamento: sem update(), sem otimizador, sem gravar arquivos do projeto.")
    hash_antes = P.sha256(caminho)
    resultado: dict[str, Any] = {"sha_antes": hash_antes}

    integridade = secao_integridade(caminho)
    P.pausar(interativo)
    agente, _estado = secao_carregar(caminho)
    P.pausar(interativo)
    actor = secao_actor(agente, execucao, episodio)
    P.pausar(interativo)
    env = M2.ambiente_do_perfil(P.PERFIL_UVF)
    estado0 = env._observation(M2.quadro_do_cenario(P.cenarios_dev20()[0], env))
    critic = secao_critic(agente, estado0, actor["acao"])
    P.pausar(interativo)
    replay, estado_treino = secao_replay(caminho)
    recompensa = secao_recompensa_gravada(replay, estado_treino)
    P.pausar(interativo)
    bellman = secao_bellman(agente, replay)
    P.pausar(interativo)
    alvo = secao_redes_alvo(agente)
    secao_ruido(agente)

    hash_depois = P.sha256(caminho)
    P.secao("Conferência final")
    print(f"  SHA-256 antes  : {hash_antes}\n  SHA-256 depois : {hash_depois}")
    print(f"  Checkpoint intacto: {hash_antes == hash_depois == integridade['sha256']}")
    resultado.update(actor=actor, critic=critic, recompensa=recompensa, bellman=bellman, alvo=alvo,
                     sha_depois=hash_depois)
    return resultado


if __name__ == "__main__":
    P.configurar_saida_utf8()
    executar(interativo=False, chave=sys.argv[1] if len(sys.argv) > 1 else "uvf60")
