"""Testes de regressão da entrega (nenhum treinamento).

Cobrem: importações; UVF e recompensas; Actor, Critic e replay buffer de checkpoints
reais; leitura e integridade dos checkpoints; carregamento dos perfis executados;
números principais dos resultados; execução do ``main.py``; reprodução das figuras
da Etapa 29 (quando ``logs/`` e o ambiente de análise existem); e avaliação ao vivo
de um episódio no FIRASim (só quando o simulador está aberto).
"""

from __future__ import annotations

import importlib
import math
import subprocess
import sys
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from demo import caminhos as C  # noqa: E402

C.preparar_importacao()

MODULOS_CIENTIFICOS = [
    "vsss_ai", "vsss_ai.env", "vsss_ai.uvf", "vsss_ai.controller", "vsss_ai.rewards", "vsss_ai.policy",
    "vsss_ai.config", "vsss_ai.experiment_config", "vsss_ai.environment_identity",
    "vsss_ai.collision_geometry", "vsss_ai.firasim_client",
    "vsss_ai.ddpg.agent", "vsss_ai.ddpg.networks", "vsss_ai.ddpg.replay_buffer", "vsss_ai.ddpg.config",
    "vsss_ai.ddpg.training", "vsss_ai.ddpg.evaluation", "vsss_ai.ddpg.checkpoint", "vsss_ai.ddpg.td3",
    "vsss_ai.ddpg.initialization", "vsss_ai.imitation.behavior_cloning",
]


@pytest.mark.parametrize("modulo", MODULOS_CIENTIFICOS)
def test_importa_modulos_cientificos(modulo):
    importlib.import_module(modulo)


def test_resultados_conferem_com_o_manifesto():
    total, divergentes = C.conferir_manifesto_resultados()
    assert total >= 70 and divergentes == []


@pytest.mark.parametrize("chave", sorted(C.CHECKPOINTS))
def test_checkpoint_confere_com_o_manifesto_do_treino(chave):
    ok, esperado, obtido = C.conferir_manifesto_checkpoint(C.CHECKPOINTS[chave][0])
    assert ok, (esperado, obtido)


def test_perfis_executados_carregam_com_os_valores_documentados():
    from vsss_ai.experiment_config import load_experiment_profile

    base, uvf = load_experiment_profile(C.PERFIL_BASE), load_experiment_profile(C.PERFIL_UVF)
    assert (base.reward.progress_scale, base.reward.base_step_penalty, base.execution.variant) == (1.0, 0.01, "base")
    assert (uvf.reward.progress_scale, uvf.reward.uvf_beta, uvf.execution.variant) == (0.0, 1.0, "uvf")
    for perfil in (base, uvf):
        assert perfil.algorithm is None                                   # DDPGAgent original
        assert (perfil.ddpg.actor_learning_rate, perfil.ddpg.critic_learning_rate) == (1e-4, 1e-3)
        assert (perfil.ddpg.gamma, perfil.ddpg.tau, perfil.ddpg.batch_size) == (0.99, 0.005, 128)
        assert perfil.environment_config().collision_model == "v2_physical_contact"
    for variante in ("base", "uvf"):
        for seed in (0, 1, 2):
            td3bc = load_experiment_profile(C.CONFIGS / f"stage23_td3bc_{variante}_seed{seed}_v1.json")
            assert td3bc.algorithm.name == "td3_bc_online" and td3bc.execution.episodes == 2000


def test_uvf_controlador_e_recompensas(capsys):
    from demo import uvf_recompensas

    r = uvf_recompensas.executar(interativo=False)
    estado = r["estado"]
    assert estado.shape == (16,)
    assert math.isclose(math.hypot(estado[8], estado[9]), 1.0, abs_tol=1e-5)
    assert math.isclose(r["acao_uvf"], math.atan2(estado[9], estado[8]), abs_tol=1e-6)
    assert r["contato"]["frente, centros a 0,0590 m"] and not r["contato"]["frente, centros a 0,0600 m"]
    alinhado = "Andou 3 cm em direção à bola, v = 0,30 m/s alinhada ao UVF"
    assert math.isclose(r["recompensas"][(alinhado, "DDPG + UVF (27)")], 0.59, abs_tol=1e-9)
    assert math.isclose(r["recompensas"][(alinhado, "DDPG base (24D)")], 0.02, abs_tol=1e-9)


@pytest.mark.parametrize("chave", ["base100", "uvf60", "td3bc_val_uvf100"])
def test_actor_critic_replay_de_checkpoint_real(chave, capsys):
    from demo import ddpg_checkpoint

    r = ddpg_checkpoint.executar(interativo=False, chave=chave)
    assert r["sha_antes"] == r["sha_depois"]                  # o checkpoint não muda
    assert r["bellman"]["bellman_confere"]                    # conta manual == bellman_target
    assert r["alvo"]["soft_update_confere"]                   # (1 − τ)θ' + τθ
    assert r["recompensa"]["erro_nao_terminal"] < 1e-5        # replay == rewards.py
    assert set(r["recompensa"]["terminais"]) <= {10.0, -10.0}
    assert max(r["actor"]["diferencas_firasim"]) < 5.0        # Actor reproduz a ação gravada no FIRASim


def test_numeros_principais_dos_resultados():
    base = C.ler_json(C.RUN_BASE / "summary.json")
    uvf = C.ler_json(C.RUN_UVF / "summary.json")
    assert len(base["episodes"]) == 107 and len(uvf["episodes"]) == 200
    contatos = lambda run, ep: C.ler_json(run / "evaluations" / f"episode_{ep:04d}.json")["aggregate"]["successes"]  # noqa: E731
    assert max(contatos(C.RUN_BASE, ep) for ep in range(0, 101, 20)) == 2
    assert contatos(C.RUN_UVF, 60) == 16 and contatos(C.RUN_UVF, 200) == 5
    assert max(contatos(C.RUN_UVF, ep) for ep in range(0, 201, 20)) == 16
    assert C.ler_json(C.UVF_CLASSICO)["aggregate"]["successes"] == 19
    dados = C.TD3BC / "01_coleta_final_20261117T073345_942874Z" / "dados"
    execucoes = C.ler_csv(dados / "execucoes.csv")
    assert len(execucoes) == 6 and all(e["episodes"] == "2000" and e["source_summary_status"] == "completed"
                                       for e in execucoes)
    assert len(C.ler_csv(dados / "episodios.csv")) == 12_000


def test_main_executa_todas_as_opcoes_sem_firasim():
    saida = subprocess.run([sys.executable, str(RAIZ / "main.py"), "--tudo", "--nao-interativo"],
                           cwd=RAIZ, capture_output=True, text=True, encoding="utf-8", timeout=900)
    assert saida.returncode == 0, saida.stdout[-3000:] + saida.stderr[-3000:]
    for trecho in ("UVF CLÁSSICO", "INSPEÇÃO DO CHECKPOINT REAL", "RESULTADOS DE TREINAMENTO",
                   "TD3+BC NÃO É O DDPG", "PARÂMETROS", "Checkpoint intacto: True"):
        assert trecho in saida.stdout


def test_reproducao_das_figuras_stage29(tmp_path):
    if not (RAIZ / "logs" / "stage24c_ddpg_pilot").exists():
        pytest.skip("dados brutos de logs/ ausentes (não versionados)")
    if C.faltando("pandas", "scipy", "matplotlib"):
        pytest.skip("ambiente de análise ausente (requirements-analise.txt)")
    sys.path.insert(0, str(RAIZ / "tools"))
    import reproduzir_figuras_stage29 as reproducao

    resultado = reproducao.reproduzir(tmp_path)
    assert resultado["diferentes"] == [] and resultado["faltando"] == []
    assert len(resultado["iguais"]) == 33


@pytest.fixture(scope="module")
def firasim_aberto():
    from demo import firasim

    if not firasim.firasim_respondendo(2.0):
        pytest.skip("FIRASim não está aberto (avaliação ao vivo só com o simulador)")
    return firasim


def test_avaliacao_ao_vivo_uvf_classico_um_episodio(firasim_aberto, capsys):
    r = firasim_aberto.avaliar_uvf_classico(0, 1)
    assert r["ok"] and len(r["linhas"]) == 1


def test_avaliacao_ao_vivo_ddpg_um_episodio(firasim_aberto, capsys):
    r = firasim_aberto.avaliar_checkpoint("uvf60", 0, 1)
    assert r["ok"] and len(r["linhas"]) == 1 and r["linhas"][0]["historico"] is not None
