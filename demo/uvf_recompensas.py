"""Estado, Univector Field, controlador, recompensas e contato (opções 1 e 6 do main.py).

Tudo aqui chama funções VERDADEIRAS de ``src/vsss_ai``:

* ``VSSSNavigationEnv._observation`` e ``._uvf``  (env.py)
* ``UnivectorField.direction``                    (uvf.py)
* ``UVFPolicy.predict``                           (policy.py)
* ``OrientationController.command``               (controller.py)
* ``base_reward`` e ``uvf_reward``                (rewards.py)
* ``oriented_square_circle_contact``              (env.py)

O que NÃO acontece aqui: nenhuma conexão com o FIRASim e nenhum passo de
física. O "quadro" usado é montado a partir de um cenário de avaliação gravado
(posições exatas do cenário, velocidades zero), exatamente o que o ``reset``
tenta impor ao simulador. Isso é dito na tela sempre que aparece.
"""

from __future__ import annotations

import math
from typing import Any

from demo import caminhos as P

P.preparar_importacao()

import numpy as np  # noqa: E402

from vsss_ai.config import RewardConfig  # noqa: E402
from vsss_ai.env import VSSSNavigationEnv, oriented_square_circle_contact  # noqa: E402
from vsss_ai.experiment_config import load_experiment_profile  # noqa: E402
from vsss_ai.firasim_client import BallState, FieldState, RobotState, WorldFrame  # noqa: E402
from vsss_ai.policy import UVFPolicy  # noqa: E402
from vsss_ai.rewards import base_reward, uvf_reward  # noqa: E402

NOMES_DO_ESTADO = [
    ("x", "posição x do robô (m)"),
    ("y", "posição y do robô (m)"),
    ("sin(θ)", "seno da orientação"),
    ("cos(θ)", "cosseno da orientação"),
    ("vx", "velocidade x (m/s)"),
    ("vy", "velocidade y (m/s)"),
    ("bola_dx", "bola − robô, eixo x (m)"),
    ("bola_dy", "bola − robô, eixo y (m)"),
    ("uvf_x", "direção UVF unitária, x"),
    ("uvf_y", "direção UVF unitária, y"),
    ("adv1_dx", "adversário 1 − robô, x (m)"),
    ("adv1_dy", "adversário 1 − robô, y (m)"),
    ("adv2_dx", "adversário 2 − robô, x (m)"),
    ("adv2_dy", "adversário 2 − robô, y (m)"),
    ("adv3_dx", "adversário 3 − robô, x (m)"),
    ("adv3_dy", "adversário 3 − robô, y (m)"),
]


class SemSimulador:
    """Cliente que recusa qualquer comunicação.

    ``VSSSNavigationEnv`` aceita um cliente pronto. Passamos este para provar
    que a demonstração só usa funções que leem um quadro (``_observation`` e
    ``_uvf``): se algo tentasse falar com o FIRASim, daria erro na hora.
    """

    def __getattr__(self, nome: str) -> Any:
        raise RuntimeError(f"apresentação não conecta ao FIRASim (tentou usar client.{nome})")


def ambiente_do_perfil(perfil=P.PERFIL_UVF) -> VSSSNavigationEnv:
    """Mesmo ``EnvironmentConfig`` que ``ddpg/train.py`` monta a partir do perfil."""

    configuracao = load_experiment_profile(perfil).environment_config()
    return VSSSNavigationEnv(configuracao, client=SemSimulador())


def quadro_do_cenario(cenario: dict[str, Any], env: VSSSNavigationEnv) -> WorldFrame:
    """Quadro com as posições EXATAS do cenário e velocidades zero (não veio do FIRASim)."""

    cfg = env.config
    agente = RobotState(cfg.agent_id, cfg.agent_yellow, cenario["agent"]["x"], cenario["agent"]["y"],
                        cenario["agent"]["orientation_rad"], 0.0, 0.0, 0.0)
    adversarios = tuple(
        RobotState(robot_id, cfg.obstacle_yellow, item["x"], item["y"],
                   item.get("orientation_rad", 0.0), 0.0, 0.0, 0.0)
        for robot_id, item in zip(cfg.obstacle_ids, cenario["obstacles"])
    )
    return WorldFrame(
        step=1, received_monotonic=0.0,
        ball=BallState(cenario["target"]["x"], cenario["target"]["y"]),
        blue=(agente,), yellow=adversarios,
        field=FieldState(width=1.3, length=1.5, goal_width=0.4, goal_depth=0.1),
        goals_blue=0, goals_yellow=0,
    )


def fator_de_velocidade(env: VSSSNavigationEnv, peso_gaussiano: float) -> float:
    """Mesma fórmula de ``VSSSNavigationEnv.step`` (env.py, cálculo de ``speed_scale``).

    O ambiente real calcula isto dentro de ``step()``; aqui a fórmula é repetida
    apenas para exibir o número, porque ``step()`` exigiria o simulador.
    """

    minimo = env.config.controller.obstacle_min_speed_scale
    return max(minimo, 1.0 - peso_gaussiano * (1.0 - minimo))


# ------------------------------------------------------------------ passos
def passo_estado(env, quadro) -> np.ndarray:
    P.secao("PASSO A — Como o estado de 16 números é construído (env.py: _observation)")
    print("  Quadro montado a partir do cenário gravado (posições exatas, velocidades 0).")
    print("  Durante o treino, o MESMO código recebe um quadro real do FIRASim.\n")
    estado = env._observation(quadro)
    for indice, ((nome, significado), valor) in enumerate(zip(NOMES_DO_ESTADO, estado)):
        print(f"  s[{indice:2d}] {nome:<8} = {valor:+.4f}   {significado}")
    print("\n  Observe: não há normalização. Metros, m/s e vetores unitários convivem no")
    print("  mesmo vetor (perfil: observation_normalization = 'none').")
    return estado


def passo_uvf(env, quadro, estado) -> dict[str, Any]:
    P.secao("PASSO B — Como o UVF indica uma direção (uvf.py: UnivectorField.direction)")
    resultado = env._uvf(quadro)
    mover = math.degrees(math.atan2(resultado.move_to_goal_direction[1], resultado.move_to_goal_direction[0]))
    final = math.degrees(math.atan2(resultado.direction[1], resultado.direction[0]))
    print(f"  1) Campo move-to-goal (2 espirais hiperbólicas) aponta para {mover:+7.1f}°")
    print(f"  2) Adversário mais próximo: nº {resultado.closest_obstacle_index + 1}, "
          f"a {resultado.closest_obstacle_distance:.3f} m do robô")
    print(f"  3) Peso gaussiano do desvio: {resultado.gaussian_weight:.4f}"
          f"   (1 = só desviar; 0 = só ir ao alvo; d_min = {env.config.uvf.obstacle_min_distance_m} m,"
          f" σ = {env.config.uvf.obstacle_sigma_m} m)")
    print(f"  4) Direção final do UVF: {final:+7.1f}°  -> vai para s[8], s[9] = "
          f"({estado[8]:+.4f}, {estado[9]:+.4f})")
    acao_uvf = float(UVFPolicy().predict(estado)[0])
    print(f"\n  UVF CLÁSSICO (sem aprendizado, policy.py): ação = atan2(s[9], s[8]) = "
          f"{acao_uvf:+.4f} rad = {math.degrees(acao_uvf):+.1f}°")
    return {"resultado": resultado, "acao_uvf": acao_uvf}


SETAS = "→↗↑↖←↙↓↘"


def mapa_do_campo(env, cenario, colunas: int = 31, linhas: int = 13) -> str:
    """Desenha a direção do UVF em uma grade do campo, usando o UVF real."""

    bola = (cenario["target"]["x"], cenario["target"]["y"])
    obstaculos = [(item["x"], item["y"]) for item in cenario["obstacles"]]
    robo = (cenario["agent"]["x"], cenario["agent"]["y"])
    meio_x, meio_y = 0.70, 0.60
    texto = []
    for linha in range(linhas):
        y = meio_y - 2 * meio_y * linha / (linhas - 1)
        caracteres = []
        for coluna in range(colunas):
            x = -meio_x + 2 * meio_x * coluna / (colunas - 1)
            passo_x, passo_y = meio_x / (colunas - 1), meio_y / (linhas - 1)
            perto = lambda ponto: abs(ponto[0] - x) <= passo_x and abs(ponto[1] - y) <= passo_y  # noqa: E731
            if perto(bola):
                caracteres.append("B")
            elif any(perto(o) for o in obstaculos):
                caracteres.append("X")
            elif perto(robo):
                caracteres.append("R")
            else:
                direcao = env.uvf.direction((x, y), bola, obstaculos).direction
                angulo = math.atan2(direcao[1], direcao[0])
                caracteres.append(SETAS[round(angulo / (math.pi / 4)) % 8])
        texto.append("  |" + "".join(caracteres) + "|")
    borda = "  +" + "-" * colunas + "+"
    return "\n".join([borda, *texto, borda])


def passo_controlador(env, quadro, acao: float, peso_gaussiano: float) -> dict[str, float]:
    P.secao("PASSO C — Como a ação chega ao controlador (controller.py: OrientationController.command)")
    cfg = env.config.controller
    robo = quadro.robot(env.config.agent_id, env.config.agent_yellow)
    escala = fator_de_velocidade(env, peso_gaussiano)
    comando = env.controller.command(robo.orientation, acao, speed_scale=escala)
    print(f"  Orientação atual θ = {math.degrees(robo.orientation):+.1f}°, rumo desejado (ação) = "
          f"{math.degrees(acao):+.1f}°")
    print(f"  erro = wrap(ação − θ)                    = {math.degrees(comando.heading_error):+7.1f}°")
    print(f"  fator de velocidade (perto de adversário) = {escala:.3f}  (mínimo {cfg.obstacle_min_speed_scale})")
    print(f"  avanço = {cfg.forward_wheel_speed}·max(0, cos(erro))·fator   = {comando.forward_component:+.3f}")
    print(f"  giro   = clamp({cfg.turn_gain}·erro, ±{cfg.max_turn_component})          = {comando.turn_component:+.3f}")
    print(f"  roda esquerda = clamp(avanço − giro, ±{cfg.max_wheel_speed}) = {comando.left:+.3f} rad/s")
    print(f"  roda direita  = clamp(avanço + giro, ±{cfg.max_wheel_speed}) = {comando.right:+.3f} rad/s")
    print("\n  Exemplos com o controlador real (θ = 0°, fator 1):")
    print("    erro     avanço    giro    esquerda  direita")
    for graus in (0, 30, 90, 180, -45):
        c = env.controller.command(0.0, math.radians(graus), speed_scale=1.0)
        print(f"   {graus:+5d}°  {c.forward_component:7.2f}  {c.turn_component:7.2f}  {c.left:8.2f}  {c.right:8.2f}")
    print("  -> erro grande: o robô para de avançar e só gira; erro 0: as duas rodas a 18 rad/s.")
    print("\n  Depois disso, env.step() envia as rodas ao FIRASim (FIRASimClient.hold_wheels_until_frame)")
    print("  e espera ~0,1 s de relógio até receber o próximo quadro. Esta demonstração para aqui.")
    return {"esquerda": comando.left, "direita": comando.right, "erro": comando.heading_error}


def _perfis_de_recompensa() -> dict[str, RewardConfig]:
    return {
        "DDPG base (24D)": load_experiment_profile(P.PERFIL_BASE).reward,
        "DDPG + UVF (27)": load_experiment_profile(P.PERFIL_UVF).reward,
        "TD3+BC uvf (23)": RewardConfig.from_mapping(P.ler_json(P.PERFIL_TD3BC_UVF)["reward"]),
    }


def passo_recompensas() -> dict[str, Any]:
    P.secao("PASSO D — Como a recompensa é calculada (rewards.py: base_reward + uvf_reward)")
    perfis = _perfis_de_recompensa()
    print("  base = progress_scale·(d_antes − d_depois) − base_step_penalty + terminal")
    print("  uvf  = β·( (F̂·v)/vmax − c )        F̂ = direção UVF normalizada, v = velocidade do robô")
    print("  total = base + uvf  (no braço base, uvf = 0 porque use_uvf_reward = false)\n")
    print(f"  {'perfil':<17} progress  passo   UVF    β      c     vmax  sucesso colisão parede")
    for nome, cfg in perfis.items():
        ligado = nome != "DDPG base (24D)"
        uvf = (f"sim  {cfg.uvf_beta:5.2f}  {cfg.uvf_relative_step_penalty:5.2f}  {cfg.vmax_mps:4.2f}" if ligado
               else "não    —      —      — ")
        print(f"  {nome:<17} {cfg.progress_scale:6.2f}  {cfg.base_step_penalty:5.2f}   {uvf}"
              f"  {cfg.success_reward:+6.1f}  {cfg.collision_penalty:+6.1f}  {cfg.out_of_bounds_penalty:+6.1f}")
    print("  (O perfil base também tem campos uvf_*, mas use_uvf_reward = false: o termo é 0.)")

    exemplos = [
        ("Andou 3 cm em direção à bola, v = 0,30 m/s alinhada ao UVF", 0.50, 0.47, None, (1.0, 0.0), (0.30, 0.0)),
        ("Andou 3 cm, mas de lado em relação ao UVF (v ⟂ F̂)", 0.50, 0.47, None, (1.0, 0.0), (0.0, 0.30)),
        ("Andou 3 cm para longe, v contrária ao UVF", 0.50, 0.53, None, (1.0, 0.0), (-0.30, 0.0)),
        ("Parado (oscilando no lugar)", 0.50, 0.50, None, (1.0, 0.0), (0.0, 0.0)),
        ("Encostou na bola (target_contact)", 0.08, 0.06, "target_contact", (1.0, 0.0), (0.20, 0.0)),
        ("Bateu em adversário (collision)", 0.40, 0.39, "collision", (1.0, 0.0), (0.10, 0.0)),
    ]
    tabela = {}
    print("\n  Exemplos numéricos calculados pelas funções reais:")
    for descricao, antes, depois, termino, direcao, velocidade in exemplos:
        print(f"\n  • {descricao}")
        print(f"    d: {antes:.2f} → {depois:.2f} m, término = {termino}, F̂ = {direcao}, v = {velocidade} m/s")
        for nome, cfg in perfis.items():
            uvf_ligado = nome != "DDPG base (24D)"
            parte_base = base_reward(antes, depois, termino, cfg)
            parte_uvf = uvf_reward(direcao, velocidade, cfg) if uvf_ligado else 0.0
            tabela[(descricao, nome)] = parte_base + parte_uvf
            print(f"    {nome:<17} base = {parte_base:+8.4f}   uvf = {parte_uvf:+8.4f}   total = {parte_base + parte_uvf:+8.4f}")
    print("\n  Leitura: no DDPG + UVF o termo denso por passo (até ±0,96) é ~20× maior que o")
    print("  progresso do base (< 0,05 m por passo). Por isso retornos e Q dos dois braços")
    print("  NÃO são comparáveis entre si; o desempenho é medido pela taxa de contato.")
    return tabela


def passo_contato(env) -> dict[str, bool]:
    P.secao("PASSO E — Critério de contato com a bola (env.py: oriented_square_circle_contact)")
    cfg = env.config
    print(f"  Chassi: quadrado de semilado {cfg.robot_radius_m} m; bola: círculo de raio {cfg.ball_radius_m} m;")
    print(f"  tolerância numérica {cfg.target_contact_tolerance_m} m. Contato frontal ocorre a "
          f"{cfg.robot_radius_m + cfg.ball_radius_m:.4f} m entre centros.\n")
    casos = [
        ("frente, centros a 0,0590 m", 0.0, (0.0590, 0.0)),
        ("frente, centros a 0,0600 m", 0.0, (0.0600, 0.0)),
        ("frente, centros a 0,0500 m (critério antigo '< 5 cm')", 0.0, (0.0500, 0.0)),
        ("robô girado 45°, bola no canto a 0,0745 m", math.pi / 4, (0.0745, 0.0)),
        ("robô girado 45°, bola a 0,0760 m", math.pi / 4, (0.0760, 0.0)),
    ]
    saida = {}
    for descricao, orientacao, bola in casos:
        contato = oriented_square_circle_contact((0.0, 0.0), orientacao, cfg.robot_radius_m,
                                                 bola, cfg.ball_radius_m, cfg.target_contact_tolerance_m)
        saida[descricao] = contato
        print(f"  {'CONTATO' if contato else 'não toca':<9} {descricao}")
    print("\n  '< 5 cm entre centros' só aconteceria com a bola DENTRO do robô. Por isso o projeto")
    print("  usa contato físico como sucesso e guarda '< 5 cm' só como métrica histórica.")
    print(f"\n  Prioridade de término no mesmo quadro: {' > '.join(env.TERMINATION_PRIORITY)}")
    print(f"  Limite de tempo: {cfg.max_steps} passos → truncated (sem penalidade; mantém bootstrap).")
    return saida


def executar(interativo: bool = True, indice_cenario: int = 0) -> dict[str, Any]:
    P.titulo("UVF CLÁSSICO — estado, campo, controlador e recompensas (código real, sem simulador)")
    cenarios = P.cenarios_dev20()
    cenario = cenarios[indice_cenario]
    env = ambiente_do_perfil()
    print(f"  Cenário: {cenario['scenario_id']} (categoria {cenario['category']}), "
          f"um dos 20 usados nas avaliações.")
    print(f"  Ambiente: {env.config.collision_model}, {env.config.max_steps} passos, "
          f"{env.config.control_interval_s} s por decisão.")
    quadro = quadro_do_cenario(cenario, env)

    estado = passo_estado(env, quadro)
    P.pausar(interativo)
    uvf = passo_uvf(env, quadro, estado)
    print("\n  Mapa do campo (setas = direção do UVF real; R robô, B bola, X adversário):")
    print(mapa_do_campo(env, cenario))
    P.pausar(interativo)
    controle = passo_controlador(env, quadro, uvf["acao_uvf"], uvf["resultado"].gaussian_weight)
    P.pausar(interativo)
    recompensas = passo_recompensas()
    P.pausar(interativo)
    contato = passo_contato(env)
    return {"estado": estado, "acao_uvf": uvf["acao_uvf"], "controle": controle,
            "recompensas": recompensas, "contato": contato}


if __name__ == "__main__":
    P.configurar_saida_utf8()
    executar(interativo=False)
