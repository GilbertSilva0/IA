"""Resultados experimentais do DDPG (HISTÓRICOS) — opção 4 do main.py.

Só biblioteca padrão. Lê o que já foi gravado:

* ``analysis/stage29/results/*.csv`` e ``stage29_results.json`` (análise final);
* ``resultados/ddpg/*/evaluations/episode_XXXX.json`` (avaliações brutas, copiadas de
  ``logs/stage24c_ddpg_pilot``);
* ``resultados/ddpg/uvf_classico/uvf_classic.json`` (UVF clássico).

Antes de mostrar a tabela, confere se os números da análise final batem com
os arquivos brutos de cada avaliação (rastreabilidade).
"""

from __future__ import annotations

from pathlib import Path

from demo import caminhos as P

FIGURAS = [
    ("s29_fig1_common_episodes", "Base × UVF nos episódios 0–100 (avaliação e treino)"),
    ("s29_fig2_uvf_evolution_and_degradation", "UVF até 200 episódios e matriz por cenário"),
    ("s29_fig3_terminations", "Contato, parede, colisão e timeout por checkpoint"),
    ("s29_fig4_vs_uvf_classic", "Comparação com o UVF clássico"),
    ("s29_fig5_q_and_losses", "Q e perda do Critic"),
    ("s29_fig6_hypothetical_scenarios", "CENÁRIOS HIPOTÉTICOS — NÃO EXECUTADOS"),
    ("s29_fig7_retrospective_validation", "Por que não projetar até 2.000 episódios"),
]


def conferir_com_brutos(braco: str, execucao: Path) -> list[tuple[int, int, int, bool]]:
    """Compara 'contact' da Etapa 29 com 'successes' do JSON bruto de cada avaliação."""

    linhas = P.ler_csv(P.STAGE29_RESULTADOS / f"evaluations_{braco}.csv")
    conferencia = []
    for linha in linhas:
        episodio = int(linha["after_episode"])
        bruto = P.ler_json(execucao / "evaluations" / f"episode_{episodio:04d}.json")
        conferencia.append((episodio, int(linha["contact"]), int(bruto["aggregate"]["successes"]),
                            int(linha["contact"]) == int(bruto["aggregate"]["successes"])))
    return conferencia


def tabela_avaliacoes() -> dict[str, dict[int, dict[str, str]]]:
    dados = {}
    for braco in ("base", "uvf"):
        dados[braco] = {int(l["after_episode"]): l for l in P.ler_csv(P.STAGE29_RESULTADOS / f"evaluations_{braco}.csv")}
    episodios = sorted(set(dados["base"]) | set(dados["uvf"]))
    print("  Avaliação determinística (sem ruído) nos MESMOS 20 cenários (dev20), seed 0 nos dois braços.\n")
    largura = 36
    print("   ep. │ " + "DDPG base".ljust(largura) + "│ DDPG + UVF")
    print("       │ " + "contato  adversário  parede  timeout".ljust(largura) + "│ contato  adversário  parede  timeout")
    print("  ─────┼─" + "─" * largura + "┼─" + "─" * largura)
    for ep in episodios:
        partes = []
        for braco in ("base", "uvf"):
            l = dados[braco].get(ep)
            celula = ("(não executado)" if l is None else
                      f"{int(l['contact']):2d}/20    {int(l['obstacle']):6d}    {int(l['wall']):6d}  {int(l['timeout']):7d}")
            partes.append(celula.ljust(largura))
        print(f"  {ep:4d} │ {partes[0]}│ {partes[1]}")
    return dados


def grafico_ascii(dados, classico: int) -> None:
    print("\n  Contatos (de 20) por checkpoint     b = DDPG base   U = DDPG + UVF   | = UVF clássico")
    for ep in sorted(set(dados["base"]) | set(dados["uvf"])):
        for braco, letra in (("base", "b"), ("uvf", "U")):
            linha = dados[braco].get(ep)
            if linha is None:
                continue
            contato = int(linha["contact"])
            barra = (letra * contato).ljust(20)
            barra = barra[:classico] + "|" + barra[classico + 1:] if contato <= classico else barra
            print(f"   ep {ep:3d} {braco:<4} {barra} {contato:2d}")


def resumo_estatistico() -> None:
    final = P.ler_json(P.STAGE29_RESULTADOS / "stage29_results.json")
    print("\n  McNemar exato, pareado por cenário (base × UVF, mesma seed):")
    for item in final["common_0_100"]:
        print(f"    ep {item['after_episode']:3d}: base {item['base_contact']:2d}/20, UVF {item['uvf_contact']:2d}/20, "
              f"só UVF {item['mcnemar_only_first']:2d}, só base {item['mcnemar_only_second']:2d}, "
              f"p = {item['mcnemar_p_exact']:.4f}")
    t = final["training_contact_first_100"]
    print(f"\n  Treino com exploração, episódios 0–99: base {t['base']}/100, UVF {t['uvf']}/100.")
    c = final["vs_uvf_classic"]
    print(f"\n  UVF clássico: {c['classic_contact']}/20 (média de {c['classic_steps_mean']:.1f} passos até o contato).")
    for item in c["comparisons"]:
        print(f"    {item['arm']:<4} {item['checkpoint']:<6} (ep {item['episode']:3d}): {item['contact']:2d}/20 "
              f"× clássico 19/20 → p = {item['mcnemar_p_exact']:.4g}")
    d = final["uvf_degradation"]
    print(f"\n  Degradação do UVF: {d['solved_at_peak']} cenários no pico (ep 60) → {d['solved_at_final']} no final "
          f"(ep 200); {d['solved_peak_lost_final']} perdidos; McNemar p = {d['mcnemar_peak_vs_final']['p_exact']:.4f}.")
    print(f"\n  Projeção até 2.000 episódios: {final['projection']['classification']} "
          "(nenhuma extrapolação é tratada como resultado).")
    for braco in ("base", "uvf"):
        b = final[braco]
        print(f"  Execução {braco}: status {b['status']}, {b['episodes']} episódios, {b['environment_steps']:,} passos, "
              f"{b['updates']:,} atualizações, anomalias {b['anomalies']}.")


def tabela_treino() -> None:
    print("\n  Blocos de 20 episódios de TREINO (com ruído):")
    for braco in ("base", "uvf"):
        print(f"\n   {braco.upper()}: episódios  contato  Q médio  perda Critic")
        for l in P.ler_csv(P.STAGE29_RESULTADOS / f"training_blocks_{braco}.csv"):
            print(f"        {int(l['first']):3d}–{int(l['last']):3d}     {int(l['contact']):2d}/{int(l['n']):2d}"
                  f"   {float(l['q_mean']):+7.2f}    {float(l['critic_loss']):.3f}")
    print("\n  Escalas de Q NÃO são comparáveis entre braços (limites teóricos 11,98 e 109).")


def menu_figuras(interativo: bool) -> None:
    print("\n  Figuras da análise final (analysis/stage29/figures):")
    for numero, (nome, descricao) in enumerate(FIGURAS, start=1):
        existe = (P.STAGE29_FIGURAS / f"{nome}.png").exists()
        print(f"   {numero}. {nome}.png  {'' if existe else '(AUSENTE) '}— {descricao}")
    if not interativo:
        return
    while True:
        escolha = input("\n  Número da figura para abrir (Enter volta ao menu): ").strip()
        if not escolha:
            return
        if escolha.isdigit() and 1 <= int(escolha) <= len(FIGURAS):
            P.abrir_arquivo(P.STAGE29_FIGURAS / f"{FIGURAS[int(escolha) - 1][0]}.png")


def executar(interativo: bool = True) -> dict:
    P.titulo("RESULTADOS DE TREINAMENTO E AVALIAÇÃO DO DDPG (base × UVF, seed 0)")
    P.aviso_historico("DDPG base: Etapa 24D, 107 episódios (parada operacional). "
                      "DDPG + UVF: Etapa 27, 200 episódios.")

    P.secao("Rastreabilidade: análise final × arquivos brutos de avaliação")
    tudo_confere = True
    for braco, execucao in (("base", P.RUN_BASE), ("uvf", P.RUN_UVF)):
        conferencia = conferir_com_brutos(braco, execucao)
        ok = all(item[3] for item in conferencia)
        tudo_confere &= ok
        print(f"  {braco}: {len(conferencia)} avaliações; contatos idênticos aos JSON brutos: {ok}")

    classico = P.ler_json(P.UVF_CLASSICO)["aggregate"]["successes"]
    P.secao("Tabela de avaliações")
    dados = tabela_avaliacoes()
    grafico_ascii(dados, classico)
    P.pausar(interativo)
    P.secao("Comparações e estatística (Etapa 29)")
    resumo_estatistico()
    P.pausar(interativo)
    P.secao("Treino")
    tabela_treino()
    P.secao("O que isto demonstra — e o que não demonstra")
    print("  ✔ Com os mesmos pesos iniciais e cenários (seed 0), a recompensa UVF fez o DDPG")
    print("    alcançar a bola cedo (13/20 no ep 40, 16/20 no ep 60); o base ficou em 0–2/20.")
    print("  ✔ Depois do pico, o DDPG + UVF degradou (5/20 no ep 200), em todas as categorias.")
    print("  ✔ Nenhum checkpoint DDPG superou o UVF clássico (19/20).")
    print("  ✘ Não há inferência entre seeds (1 seed por braço), nem resultado em 2.000 episódios,")
    print("    nem generalização (sem conjunto reservado). O base parou no episódio 107.")
    menu_figuras(interativo)
    return {"rastreabilidade_ok": tudo_confere, "classico": classico}


if __name__ == "__main__":
    P.configurar_saida_utf8()
    executar(interativo=False)
