#!/usr/bin/env python3
"""Ponto de entrada do projeto: Univector Field como recompensa para DDPG no VSSS (FIRASim).

    python main.py                         menu interativo
    python main.py --opcao 3               vai direto a uma opção
    python main.py --opcao 3 --checkpoint uvf200 --ao-vivo --cenarios 0:5
    python main.py --tudo --nao-interativo verificação rápida de todas as opções (sem FIRASim)

Opções:
  1  UVF clássico: campo, controlador e recompensas (código real) + avaliação ao vivo no FIRASim
  2  DDPG base: carregar checkpoint, inspecionar Actor/Critic/replay e avaliar ao vivo
  3  DDPG + UVF: idem
  4  Resultados de treinamento e avaliação do DDPG (históricos, com rastreabilidade)
  5  Experimentos TD3+BC (12.000 episódios, históricos) + checkpoint TD3+BC da validação
  6  Arquitetura, fluxo de dados e parâmetros reais

Garantias: nada aqui treina, atualiza pesos, sobrescreve logs/checkpoints ou modifica o
FIRASim. Avaliações ao vivo usam os scripts oficiais (ddpg/evaluate.py e
tools/evaluate_uvf_baseline.py) e gravam só em saidas/. Sem FIRASim, a avaliação ao vivo
não é feita, e o resultado gravado aparece identificado como HISTÓRICO.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from demo import caminhos as C  # noqa: E402

C.preparar_importacao()

OPCOES = {
    "1": ("UVF clássico: demonstração e avaliação no FIRASim", C.DEPENDENCIAS_CIENTIFICAS),
    "2": ("DDPG base: carregar e avaliar checkpoint", C.DEPENDENCIAS_DDPG),
    "3": ("DDPG + UVF: carregar e avaliar checkpoint", C.DEPENDENCIAS_DDPG),
    "4": ("Resultados de treinamento do DDPG (históricos)", ()),
    "5": ("Experimentos TD3+BC (históricos) e checkpoint TD3+BC", ()),
    "6": ("Arquitetura e parâmetros", ()),
}
CHECKPOINTS_POR_OPCAO = {"2": ("base100", ("base0", "base20", "base100")),
                         "3": ("uvf60", ("uvf0", "uvf60", "uvf200")),
                         "5": ("td3bc_val_uvf100", ("td3bc_val_uvf100",))}


def historico_do_checkpoint(chave: str) -> None:
    execucao, episodio = C.execucao_do_checkpoint(chave)
    arquivo = execucao / "evaluations" / f"episode_{episodio:04d}.json"
    if not arquivo.exists():
        return
    agregado = C.ler_json(arquivo)["aggregate"]
    C.aviso_historico(f"Avaliação gravada deste checkpoint ({C.relativo(arquivo)}):")
    print(f"  contatos {agregado['successes']}/{agregado['episodes']}, colisões com adversário "
          f"{agregado['obstacle_collisions']}, paredes {agregado['wall_collisions']}, timeouts {agregado['timeouts']}")


def escolher_checkpoint(opcao: str, interativo: bool, pedido: str | None) -> str:
    padrao, permitidos = CHECKPOINTS_POR_OPCAO[opcao]
    if pedido in permitidos:
        return pedido
    if not interativo or len(permitidos) == 1:
        return padrao
    print("\n  Checkpoints disponíveis (cópias íntegras dos gravados no treino):")
    for numero, chave in enumerate(permitidos, start=1):
        print(f"   {numero}. {C.CHECKPOINTS[chave][1]}")
    escolha = C.perguntar(True, f"  Escolha [Enter = {padrao}]: ", "")
    return permitidos[int(escolha) - 1] if escolha.isdigit() and 1 <= int(escolha) <= len(permitidos) else padrao


def avaliacao_ao_vivo(tipo: str, chave: str | None, args, interativo: bool) -> None:
    """Executa a avaliação real no FIRASim, se ele estiver disponível; nunca a simula."""

    from demo import firasim

    C.secao("Avaliação AO VIVO no FIRASim")
    querer = args.ao_vivo or (interativo and C.perguntar(
        True, "  Avaliar agora no FIRASim (episódios reais, sem treino)? [S/n] ", "s").lower().startswith("s"))
    if not querer:
        print("  Avaliação ao vivo não solicitada.")
        return
    if C.faltando("torch") and tipo != "uvf":
        print("  IMPEDIMENTO: falta torch neste Python; a avaliação ao vivo não foi feita.")
        return
    if not firasim.garantir_firasim(interativo, iniciar=args.iniciar_firasim):
        print("  >>> AVALIAÇÃO AO VIVO NÃO EXECUTADA (FIRASim indisponível). Nenhum resultado foi simulado.")
        return
    if args.cenarios:
        inicio, quantidade = (int(v) for v in args.cenarios.split(":"))
    else:
        inicio, quantidade = firasim.escolher_cenarios(interativo)
    if tipo == "uvf":
        firasim.avaliar_uvf_classico(inicio, quantidade)
    else:
        firasim.avaliar_checkpoint(chave, inicio, quantidade)


def opcao_uvf(args, interativo: bool) -> None:
    from demo import uvf_recompensas

    uvf_recompensas.executar(interativo)
    C.pausar(interativo)
    agregado = C.ler_json(C.UVF_CLASSICO)["aggregate"]
    C.aviso_historico("UVF clássico nos 20 cenários de avaliação (colisão v2), referência do artigo:")
    print(f"  contatos {agregado['successes']}/20, paredes {agregado['wall_collisions']}, "
          f"colisões com adversário {agregado['obstacle_collisions']}")
    avaliacao_ao_vivo("uvf", None, args, interativo)


def opcao_checkpoint(opcao: str, args, interativo: bool) -> None:
    from demo import ddpg_checkpoint

    chave = escolher_checkpoint(opcao, interativo, args.checkpoint)
    ddpg_checkpoint.executar(interativo, chave=chave)
    historico_do_checkpoint(chave)
    avaliacao_ao_vivo("checkpoint", chave, args, interativo)


def opcao_td3bc(args, interativo: bool) -> None:
    from demo import resultados_td3bc

    resultados_td3bc.executar(interativo)
    chave = CHECKPOINTS_POR_OPCAO["5"][0]
    C.secao("Checkpoint TD3+BC disponível nesta cópia")
    print(f"  {C.CHECKPOINTS[chave][1]}")
    print("  Os checkpoints da campanha de 12.000 episódios ficaram no computador onde ela rodou e")
    print("  NÃO estão aqui. Este é da bateria de validação (4 × 100 episódios, mesmo algoritmo TD3+BC")
    print("  online e Actor inicial BC16; resultados/td3bc_validacao400/README.md).")
    faltam = C.faltando(*C.DEPENDENCIAS_DDPG)
    if faltam:
        print(f"  Inspeção/avaliação do checkpoint exige: {', '.join(faltam)}.")
        return
    querer = args.ao_vivo or args.checkpoint == chave or (interativo and C.perguntar(
        True, "  Inspecionar este checkpoint TD3+BC (e avaliá-lo ao vivo)? [s/N] ", "n").lower().startswith("s"))
    if querer:
        from demo import ddpg_checkpoint

        ddpg_checkpoint.executar(interativo, chave=chave)
        historico_do_checkpoint(chave)
        avaliacao_ao_vivo("checkpoint", chave, args, interativo)


def executar_opcao(opcao: str, args, interativo: bool) -> int:
    _nome, dependencias = OPCOES[opcao]
    faltam = C.faltando(*dependencias)
    if faltam:
        print(f"\n  IMPEDIMENTO: faltam bibliotecas neste Python ({sys.executable}): {', '.join(faltam)}")
        if C.wsl_disponivel() and C.venv_wsl_existe():
            resposta = C.perguntar(interativo, "  Rodar esta opção no WSL, com o .venv do projeto? [S/n] ", "s")
            if resposta.lower().startswith("s"):
                extra = [f"--opcao {opcao}"] + (["--nao-interativo"] if not interativo else [])
                for nome in ("checkpoint", "cenarios"):
                    if getattr(args, nome):
                        extra.append(f"--{nome} {getattr(args, nome)}")
                for nome in ("ao_vivo", "iniciar_firasim"):
                    if getattr(args, nome):
                        extra.append("--" + nome.replace("_", "-"))
                return C.executar_no_wsl(extra)
        print("  Instale as dependências (README, seção Instalação). Os resultados gravados continuam")
        print("  disponíveis nas opções 4, 5 e 6, identificados como HISTÓRICOS.")
        return 1
    if opcao == "1":
        opcao_uvf(args, interativo)
    elif opcao in ("2", "3"):
        opcao_checkpoint(opcao, args, interativo)
    elif opcao == "4":
        from demo import resultados_ddpg
        resultados_ddpg.executar(interativo)
    elif opcao == "5":
        opcao_td3bc(args, interativo)
    elif opcao == "6":
        from demo import arquitetura
        arquitetura.executar(interativo)
    return 0


def menu(args) -> int:
    while True:
        C.titulo("VSSS — Univector Field como recompensa para DDPG (FIRASim)")
        ambiente = "WSL" if C.esta_no_wsl() else sys.platform
        print(f"  Python {sys.version.split()[0]} ({ambiente}) — {C.RAIZ}")
        for chave, (nome, dependencias) in OPCOES.items():
            faltam = C.faltando(*dependencias)
            print(f"   {chave}. {nome}" + (f"   [precisa: {', '.join(faltam)}]" if faltam else ""))
        print("   0. Sair")
        escolha = C.perguntar(True, "\n  Opção: ", "0")
        if escolha in ("0", "q", "sair"):
            return 0
        if escolha in OPCOES:
            try:
                executar_opcao(escolha, args, True)
            except KeyboardInterrupt:
                print("\n  (interrompido)")
            C.pausar(True)


def main() -> int:
    C.configurar_saida_utf8()
    parser = argparse.ArgumentParser(description="Demonstrações e avaliações reais, sem treinamento.")
    parser.add_argument("--opcao", choices=sorted(OPCOES))
    parser.add_argument("--tudo", action="store_true", help="executa as opções 1 a 6 em sequência")
    parser.add_argument("--checkpoint", choices=sorted(C.CHECKPOINTS))
    parser.add_argument("--ao-vivo", action="store_true", help="avaliar no FIRASim sem perguntar")
    parser.add_argument("--iniciar-firasim", action="store_true", help="abrir o FIRASim (sem janela) se fechado")
    parser.add_argument("--cenarios", help="INICIO:QUANTIDADE dos 20 cenários dev20 (ex.: 0:5)")
    parser.add_argument("--nao-interativo", action="store_true", help="sem pausas nem perguntas")
    args = parser.parse_args()
    interativo = not args.nao_interativo
    if args.tudo:
        return max(executar_opcao(opcao, args, interativo) for opcao in sorted(OPCOES))
    if args.opcao:
        return executar_opcao(args.opcao, args, interativo)
    return menu(args)


if __name__ == "__main__":
    raise SystemExit(main())
