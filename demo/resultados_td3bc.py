"""Investigação complementar TD3+BC (12.000 episódios), SEPARADA do DDPG — opção 5 do main.py.

Só biblioteca padrão. Os dados estão em ``resultados/td3bc_vi/``: cópia, byte
a byte, da coleta final da campanha (pacote ``TD3BC_RESULTADOS_CIENTIFICOS_12000.zip``).
A integridade é conferida contra o ``MANIFESTO_SHA256.csv`` original do pacote,
copiado junto. A campanha rodou no computador do Vi; os checkpoints dela não estão
nesta máquina, por isso a avaliação ao vivo usa um checkpoint da validação de 400
episódios (mesmo algoritmo), identificado como tal.
"""

from __future__ import annotations

import csv
import statistics

from demo import caminhos as P

COLETA = "01_coleta_final_20261117T073345_942874Z"
GRAFICOS = ["01_aprendizado", "02_actor_critics", "03_avaliacoes", "04_desfechos"]

_LINHAS_AVISO = [
    "ATENÇÃO: TD3+BC NÃO É O DDPG DO ARTIGO.",
    "• 12.000 episódios = 6 execuções TD3+BC × 2.000 (base/uvf × seeds 0, 1, 2).",
    "• Nenhuma execução DDPG chegou a 2.000 episódios no protocolo comparado:",
    "  o DDPG base tem 107 episódios e o DDPG + UVF tem 200.",
    "• O Actor inicial é o BC16, que IMITA o UVF clássico (95–100% de contato",
    "  já no episódio 0). A pergunta é PRESERVAR uma política boa, não aprender",
    "  do zero.",
    "• A recompensa UVF aqui é β = 0,01 SOMADA à base (não a Eq. 2 com β = 1).",
]
AVISO = "\n  ┌" + "─" * 78 + "┐\n" + "\n".join(
    f"  │ {linha.ljust(76)} │" for linha in _LINHAS_AVISO) + "\n  └" + "─" * 78 + "┘"


def conferir_pacote() -> tuple[int, list[str]]:
    """Confere cada arquivo copiado contra o manifesto original da coleta."""

    manifesto = P.TD3BC / "MANIFESTO_SHA256.csv"
    esperados = {}
    with manifesto.open(encoding="utf-8", newline="") as fluxo:
        for linha in csv.DictReader(fluxo):
            esperados[linha["caminho"]] = linha["sha256"]
    divergentes, conferidos = [], 0
    for caminho in sorted(P.TD3BC.rglob("*")):
        if not caminho.is_file() or caminho.name in ("MANIFESTO_SHA256.csv", "README.md"):
            continue
        chave = caminho.relative_to(P.TD3BC).as_posix()
        if chave not in esperados:
            divergentes.append(f"{chave} (fora do manifesto)")
        elif P.sha256(caminho) != esperados[chave]:
            divergentes.append(chave)
        else:
            conferidos += 1
    return conferidos, divergentes


def classificar(avaliacoes: list[dict[str, str]]) -> dict[str, dict]:
    """Regra do pré-registro da Etapa 23, §7 (horizonte 2.000, tolerância 10 p.p.).

    Calculado AQUI a partir de ``avaliacoes.csv``; o relatório oficial do
    supervisor não está no pacote. ``collision_rate`` = obstáculo + parede + fora.
    """

    por_execucao: dict[str, list[dict[str, str]]] = {}
    for linha in avaliacoes:
        por_execucao.setdefault(linha["run_key"], []).append(linha)
    resultado = {}
    for chave, linhas in por_execucao.items():
        linhas.sort(key=lambda l: int(l["after_episode"]))
        inicio, fim = linhas[0], linhas[-1]
        c0, k0 = float(inicio["contact_rate"]), float(inicio["collision_rate"])
        cf, kf = float(fim["contact_rate"]), float(fim["collision_rate"])
        s0, sf = float(inicio["mean_steps_to_contact"]), float(fim["mean_steps_to_contact"])
        completa = int(fim["after_episode"]) == 2000
        preservada = completa and cf >= c0 - 0.10 and kf <= k0 + 0.10
        melhoria = preservada and ((cf >= c0 and kf <= k0 and sf <= 0.90 * s0) or cf >= c0 + 0.10)
        rotulo = ("interrompida" if not completa else
                  "indício de melhoria" if melhoria else "preservada" if preservada else "degradada")
        resultado[chave] = {"c0": c0, "k0": k0, "cf": cf, "kf": kf, "s0": s0, "sf": sf,
                            "minimo": min(float(l["contact_rate"]) for l in linhas), "rotulo": rotulo}
    return resultado


def executar(interativo: bool = True) -> dict:
    P.titulo("INVESTIGAÇÃO COMPLEMENTAR: TD3+BC online (Etapa 23, 12.000 episódios)")
    print(AVISO)
    P.aviso_historico("Campanha concluída em 2026-11-17 no computador do Vi; cópia somente leitura.")
    conferidos, divergentes = conferir_pacote()
    print(f"\n  Arquivos conferidos contra o manifesto original da coleta: {conferidos}; "
          f"divergentes: {len(divergentes)} {divergentes if divergentes else ''}")

    dados = P.TD3BC / COLETA / "dados"
    execucoes = P.ler_csv(dados / "execucoes.csv")
    avaliacoes = P.ler_csv(dados / "avaliacoes.csv")
    finais = P.ler_csv(dados / "medias_desvios_finais.csv")

    P.secao("Execuções (treino com exploração; contagens de episódios)")
    print("  execução           status     episódios  contatos  adversário  parede  timeout  guarda")
    total = 0
    for e in execucoes:
        total += int(e["episodes"])
        print(f"  {e['run_key']:<18} {e['source_summary_status']:<10} {int(e['episodes']):6d}   "
              f"{int(e['successes']):7d}  {int(e['obstacle_collisions']):9d}  {int(e['wall_collisions']):6d}"
              f"  {int(e['timeouts']):6d}  {int(e['guard_events']):5d}")
    linhas_episodios = sum(1 for _ in (dados / "episodios.csv").open(encoding="utf-8")) - 1
    print(f"  Total de episódios TD3+BC: {total:,} (linhas em episodios.csv: {linhas_episodios:,})")
    P.pausar(interativo)

    P.secao("Avaliação determinística (20 cenários dev20) no episódio 0 e no 2.000")
    classes = classificar(avaliacoes)
    print("  execução           C0 (ep 0)   final (ep 2000)  colisão 0→final  mínimo  classificação (§7)")
    for chave, c in classes.items():
        print(f"  {chave:<18} {c['c0']:6.0%}        {c['cf']:6.0%}         {c['k0']:4.0%} → {c['kf']:4.0%}"
              f"    {c['minimo']:4.0%}   {c['rotulo']}")
    print("\n  Classificação calculada aqui com a regra pré-registrada (docs/STAGE23_PREREGISTRATION.md, §7):")
    print("  preservada = 2.000 ep., sem guarda, contato final ≥ C0 − 10 p.p. e colisão final ≤ K0 + 10 p.p.")
    print("\n  Médias finais entre 3 seeds (medias_desvios_finais.csv):")
    for linha in finais:
        print(f"    {linha['variant']:<4} {linha['metric']:<22} média {float(linha['mean']):.3f}  "
              f"desvio {float(linha['sample_std']):.3f}  (n = {linha['n_seeds']})")
    diferencas = []
    for seed in ("0", "1", "2"):
        base = classes[f"td3bc_base_seed{seed}"]["cf"]
        uvf = classes[f"td3bc_uvf_seed{seed}"]["cf"]
        diferencas.append(uvf - base)
        print(f"    seed {seed}: contato final base {base:.0%}, uvf {uvf:.0%}, uvf − base = {uvf - base:+.0%}")
    print(f"    média da diferença uvf − base = {statistics.fmean(diferencas):+.1%} (n = 3, descritivo)")
    P.pausar(interativo)

    P.secao("O que isto demonstra — e o que não demonstra")
    print("  ✔ Partindo do BC16, o TD3+BC online manteve contato alto por 2.000 episódios em 5 de 6")
    print("    execuções, sem acionar a guarda de Q. Contraste: as 6 execuções DDPG que partiram do")
    print("    BC16 (Etapa 21) foram paradas pela guarda de Q entre os episódios 105 e 163.")
    print("  ✔ Acrescentar o shaping UVF (β = 0,01) não melhorou: médias finais 95% (base) e 90% (uvf).")
    print("  ✘ Não mostra aprendizado de navegação a partir do zero: o Actor começa imitando o UVF,")
    print("    recebe a direção UVF na entrada e é puxado para as demonstrações do UVF.")
    print("  ✘ Não substitui nem completa o DDPG: algoritmo, inicialização e recompensa são outros.")
    print("  ✘ Avaliação só nos 20 cenários de desenvolvimento; sem conjunto reservado.")

    print("\n  Gráficos originais da campanha (resultados/td3bc_vi/" + COLETA + "/graficos):")
    for numero, nome in enumerate(GRAFICOS, start=1):
        print(f"   {numero}. {nome}.png")
    while interativo:
        escolha = P.perguntar(True, "\n  Número do gráfico para abrir (Enter continua): ", "")
        if not escolha:
            break
        if escolha.isdigit() and 1 <= int(escolha) <= len(GRAFICOS):
            P.abrir_arquivo(P.TD3BC / COLETA / "graficos" / f"{GRAFICOS[int(escolha) - 1]}.png")
    return {"conferidos": conferidos, "divergentes": divergentes, "total": total,
            "linhas_episodios": linhas_episodios, "classes": classes}
