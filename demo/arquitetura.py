"""Arquitetura, fluxo de dados e parâmetros reais — opção 6 do main.py.

Só usa a biblioteca padrão. As linhas mostradas são encontradas AGORA no
código real com ``ast`` (análise da árvore sintática), não copiadas à mão:
se alguém editar o código, os números continuam certos.
"""

from __future__ import annotations

import ast
from pathlib import Path

import json

from demo import caminhos as P

FLUXO = r"""
  ┌──────────────────────────────────────────────────────────────────────────┐
  │ FIRASim (simulador físico 3D, rede UDP + Protobuf)                       │
  └──────────────┬───────────────────────────────────────────────────────────┘
                 │ quadro: posições, orientações e velocidades (WorldFrame)
                 ▼                                      firasim_client.py
  VSSSNavigationEnv._observation()  ──►  estado s = 16 números      env.py
        └─ UnivectorField.direction() ──► (uvf_x, uvf_y) = s[8], s[9]  uvf.py
                 │
                 ▼
  Actor μ(s) = π·tanh(rede 16→256→256→1)  ──►  ação a = rumo em [-π, π]
        (treino: a + ruído gaussiano;  avaliação: sem ruído)   ddpg/networks.py
                 │                                              ddpg/agent.py
                 ▼
  OrientationController.command()  ──►  velocidades das rodas (esq., dir.)
                 │                                               controller.py
                 ▼
  FIRASimClient.hold_wheels_until_frame()  ──►  ~0,1 s depois, novo quadro s'
                 │
                 ▼
  _termination_reason()  +  base_reward()  +  uvf_reward()   env.py / rewards.py
        ──►  r, terminated (contato/colisão/parede), truncated (600 passos)
                 │
  ═══════════════╪═══════════ SÓ NO TREINAMENTO ═══════════════════════════════
                 ▼
  ReplayBuffer.add(s, a, r, s', terminated, truncated)   ddpg/replay_buffer.py
                 ▼
  DDPGAgent.update():  sorteia 128 transições
     Critic:  y = r + γ·(1 − terminated)·Q'(s', μ'(s'))   → minimiza (Q(s,a) − y)²
     Actor:   maximiza Q(s, μ(s))  (perda = −média de Q)
     Redes-alvo:  θ' ← (1 − τ)·θ' + τ·θ,  τ = 0,005            ddpg/agent.py
                 ▼
  save_checkpoint() a cada 20 episódios → checkpoints/episode_XXXX.pt
  evaluate_scenarios() a cada 20 episódios: 20 cenários fixos, SEM ruído,
  SEM atualizar pesos                              ddpg/checkpoint.py, evaluation.py
"""

# (arquivo relativo a academic_ai, nome qualificado, papel)
FUNCOES = [
    ("src/vsss_ai/firasim_client.py", "FIRASimClient.receive_frame", "recebe um quadro novo do simulador"),
    ("src/vsss_ai/firasim_client.py", "FIRASimClient.hold_wheels_until_frame", "envia rodas e espera ~0,1 s"),
    ("src/vsss_ai/firasim_client.py", "FIRASimClient.replace", "reposiciona robôs e bola (reset)"),
    ("src/vsss_ai/env.py", "VSSSNavigationEnv.reset", "início de episódio: posiciona e valida"),
    ("src/vsss_ai/env.py", "VSSSNavigationEnv._observation", "constrói o estado de 16 números"),
    ("src/vsss_ai/env.py", "VSSSNavigationEnv._uvf", "chama o UVF com robô, bola e adversários"),
    ("src/vsss_ai/env.py", "VSSSNavigationEnv.step", "ação -> rodas -> novo quadro -> recompensa"),
    ("src/vsss_ai/env.py", "VSSSNavigationEnv._termination_reason", "colisão, parede ou contato"),
    ("src/vsss_ai/env.py", "oriented_square_circle_contact", "critério de contato chassi-bola"),
    ("src/vsss_ai/uvf.py", "UnivectorField.direction", "direção final do campo (com obstáculos)"),
    ("src/vsss_ai/uvf.py", "UnivectorField.move_to_goal_angle", "duas espirais hiperbólicas (Eq. 4)"),
    ("src/vsss_ai/uvf.py", "UnivectorField.hyperbolic_spiral_angle", "espiral hiperbólica (Eq. 2)"),
    ("src/vsss_ai/uvf.py", "UnivectorField.gaussian_weight", "peso gaussiano do obstáculo (Eq. 6)"),
    ("src/vsss_ai/uvf.py", "UnivectorField.virtual_obstacle", "obstáculo virtual (Eq. 5)"),
    ("src/vsss_ai/controller.py", "OrientationController.command", "rumo desejado -> rodas"),
    ("src/vsss_ai/rewards.py", "base_reward", "progresso, custo por passo, terminais ±10"),
    ("src/vsss_ai/rewards.py", "uvf_reward", "β·((F̂·v)/vmax − c)  (Eq. 2)"),
    ("src/vsss_ai/policy.py", "UVFPolicy.predict", "UVF clássico: atan2(uvf_y, uvf_x)"),
    ("src/vsss_ai/ddpg/networks.py", "Actor.forward", "π·tanh(MLP(s))"),
    ("src/vsss_ai/ddpg/networks.py", "Critic.forward", "Q(s, a) = MLP([s, a])"),
    ("src/vsss_ai/ddpg/agent.py", "DDPGAgent.select_action", "Actor + ruído (treino) ou sem ruído"),
    ("src/vsss_ai/ddpg/agent.py", "DDPGAgent.bellman_target", "y = r + γ(1−term)Q'(s',μ'(s'))"),
    ("src/vsss_ai/ddpg/agent.py", "DDPGAgent.update", "1 passo de gradiente Critic + Actor"),
    ("src/vsss_ai/ddpg/agent.py", "soft_update", "redes-alvo com τ"),
    ("src/vsss_ai/ddpg/replay_buffer.py", "ReplayBuffer.add", "guarda uma transição"),
    ("src/vsss_ai/ddpg/replay_buffer.py", "ReplayBuffer.sample", "sorteia um batch sem repetição"),
    ("src/vsss_ai/ddpg/config.py", "DDPGConfig.noise_standard_deviation", "ruído 0,5 -> 0,05 rad"),
    ("src/vsss_ai/ddpg/training.py", "train_episode", "laço de um episódio de TREINO"),
    ("src/vsss_ai/ddpg/evaluation.py", "evaluate_scenarios", "AVALIAÇÃO determinística"),
    ("src/vsss_ai/ddpg/checkpoint.py", "save_checkpoint", "grava .pt + manifesto SHA-256"),
    ("src/vsss_ai/ddpg/checkpoint.py", "load_agent_for_evaluation", "carrega só o agente"),
    ("src/vsss_ai/ddpg/td3.py", "TD3Agent.bellman_target", "TD3: mínimo de 2 Critics (complementar)"),
    ("src/vsss_ai/ddpg/td3.py", "TD3Agent.actor_objective", "TD3+BC: −λQ + perda de imitação"),
    ("ddpg/train.py", "main", "script de treino (NÃO é chamado pelo main.py)"),
    ("ddpg/evaluate.py", "main", "script oficial de avaliação"),
]


def localizar(arquivo: Path, qualificado: str) -> int | None:
    """Devolve a linha em que ``Classe.metodo`` ou ``funcao`` é definida."""

    arvore = ast.parse(arquivo.read_text(encoding="utf-8"))
    partes = qualificado.split(".")
    nos = arvore.body
    linha = None
    for parte in partes:
        encontrado = next(
            (no for no in nos
             if isinstance(no, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef))
             and no.name == parte),
            None,
        )
        if encontrado is None:
            return None
        linha, nos = encontrado.lineno, getattr(encontrado, "body", [])
    return linha


def tabela_de_funcoes() -> list[tuple[str, str, int | None, str]]:
    linhas = []
    for relativo, nome, papel in FUNCOES:
        arquivo = P.RAIZ / relativo
        linha = localizar(arquivo, nome) if arquivo.exists() else None
        linhas.append((relativo, nome, linha, papel))
    return linhas


def mostrar_arquivos_de_dados() -> None:
    itens = [
        ("Perfil executado DDPG base", P.PERFIL_BASE),
        ("Perfil executado DDPG + UVF", P.PERFIL_UVF),
        ("Perfil TD3+BC (uvf seed 0)", P.PERFIL_TD3BC_UVF),
        ("20 cenários de avaliação (dev20)", P.CENARIOS_DEV20),
        ("DDPG base (24D, 107 ep.)", P.RUN_BASE),
        ("DDPG + UVF (27, 200 ep.)", P.RUN_UVF),
        ("UVF clássico nos mesmos 20 cenários", P.UVF_CLASSICO),
        ("TD3+BC, 12.000 episódios", P.TD3BC),
        ("Análise final (Etapa 29)", P.STAGE29_RESULTADOS),
    ]
    for rotulo, caminho in itens:
        estado = "ok " if caminho.exists() else "AUSENTE"
        print(f"  [{estado}] {rotulo:<38} {P.relativo(caminho)}")


def _padroes_dataclass(arquivo, classe: str) -> dict:
    """Lê os valores padrão de uma dataclass direto do código-fonte (sem importar)."""

    arvore = ast.parse(arquivo.read_text(encoding="utf-8"))
    for no in arvore.body:
        if isinstance(no, ast.ClassDef) and no.name == classe:
            valores = {}
            for item in no.body:
                if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name) and item.value is not None:
                    try:
                        valores[item.target.id] = ast.literal_eval(item.value)
                    except ValueError:
                        valores[item.target.id] = ast.unparse(item.value)
            return valores
    return {}


def mostrar_parametros() -> dict:
    P.secao("Parâmetros REAIS dos perfis executados (configs/*.json)")
    perfis = {nome: json.loads(caminho.read_text(encoding="utf-8")) for nome, caminho in
              (("DDPG base", P.PERFIL_BASE), ("DDPG + UVF", P.PERFIL_UVF), ("TD3+BC uvf", P.PERFIL_TD3BC_UVF))}
    chaves_ddpg = ["hidden_sizes", "actor_learning_rate", "critic_learning_rate", "gamma", "tau", "batch_size",
                   "replay_capacity", "exploration_noise_start", "exploration_noise_end",
                   "exploration_decay_steps", "warmup_steps", "update_after_steps"]
    chaves_recompensa = ["progress_scale", "base_step_penalty", "uvf_beta", "uvf_relative_step_penalty",
                         "vmax_mps", "success_reward", "collision_penalty", "out_of_bounds_penalty"]
    cabecalho = "  " + "parâmetro".ljust(28) + "".join(nome.ljust(21) for nome in perfis)
    for titulo, bloco, chaves in (("Rede e aprendizado", "ddpg", chaves_ddpg),
                                  ("Recompensa", "reward", chaves_recompensa)):
        print(f"\n  {titulo}:\n{cabecalho}")
        for chave in chaves:
            print("  " + chave.ljust(28) + "".join(str(p[bloco].get(chave, "—")).ljust(21) for p in perfis.values()))
    print("\n  Ambiente / execução:\n" + cabecalho)
    for chave in ("max_steps", "control_interval_s", "collision_model", "observation_normalization"):
        print("  " + chave.ljust(28) + "".join(str(p["environment"].get(chave)).ljust(21) for p in perfis.values()))
    for chave in ("variant", "seed", "episodes", "evaluation_frequency"):
        rotulo = "episodes (planejados)" if chave == "episodes" else chave
        print("  " + rotulo.ljust(28) + "".join(str(p["execution"].get(chave)).ljust(21) for p in perfis.values()))
    algoritmo = perfis["TD3+BC uvf"].get("algorithm", {})
    print(f"\n  Bloco 'algorithm': DDPG base/UVF = ausente (DDPGAgent original); TD3+BC = {algoritmo.get('name')}"
          f" (policy_delay {algoritmo.get('policy_delay')}, bc_alpha {algoritmo.get('bc_alpha')})")
    print("  Os campos uvf_* do perfil base existem, mas a variante é 'base' (use_uvf_reward = false): termo UVF = 0.")
    print("  Episódios EXECUTADOS: DDPG base 107 (parado a pedido), DDPG + UVF 200; TD3+BC 6 × 2.000 = 12.000.")

    config = P.SRC / "vsss_ai" / "config.py"
    controlador = _padroes_dataclass(config, "ControllerConfig")
    uvf = _padroes_dataclass(config, "UVFConfig")
    ambiente = _padroes_dataclass(config, "EnvironmentConfig")
    P.secao("Controlador, UVF e geometria (lidos de src/vsss_ai/config.py)")
    print("  Controlador:", ", ".join(f"{k} = {v}" for k, v in controlador.items()))
    print("  UVF:        ", ", ".join(f"{k} = {v}" for k, v in uvf.items()))
    print("  Geometria:   semilado do robô = {} m, raio da bola = {} m, tolerância de contato = {} m".format(
        ambiente.get("robot_radius_m"), ambiente.get("ball_radius_m"), ambiente.get("target_contact_tolerance_m")))
    print("  Observação: 16 números; ação: 1 ângulo absoluto em [-π, π] (env.py).")
    return {"perfis": list(perfis), "controlador": controlador, "uvf": uvf}


def executar(interativo: bool = True) -> dict:
    P.titulo("ARQUITETURA DO PROJETO, FLUXO DE DADOS E PARÂMETROS")
    print(FLUXO)
    P.pausar(interativo)

    P.secao("Onde cada etapa está no código real (linhas encontradas agora)")
    linhas = tabela_de_funcoes()
    ausentes = [nome for _, nome, linha, _ in linhas if linha is None]
    for relativo, nome, linha, papel in linhas:
        local = f"{relativo}:{linha}" if linha else f"{relativo}:???"
        print(f"  {local:<44} {nome:<40} {papel}")
    if ausentes:
        print(f"\n  ATENÇÃO: não encontrei {ausentes}")
    P.pausar(interativo)

    P.secao("Arquivos de dados usados nos experimentos comparados")
    mostrar_arquivos_de_dados()
    P.pausar(interativo)
    parametros = mostrar_parametros()
    print("\n  Explicação completa: docs/GUIA_DO_CODIGO.md e docs/PARAMETROS_E_EQUACOES.md")
    return {"funcoes": len(linhas), "ausentes": ausentes, "parametros": parametros}


if __name__ == "__main__":
    P.configurar_saida_utf8()
    executar(interativo=False)
