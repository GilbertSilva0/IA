#!/usr/bin/env python3
"""Gera dados/dados_apresentacao.js a partir dos arquivos oficiais (somente leitura).

Inclui: geometria do campo (FIRASim, Divisão B), os 20 cenários de avaliação, trajetórias
gravadas das avaliações (UVF clássico, DDPG base ep. 20 e 100, DDPG + UVF ep. 60 e 200),
o campo UVF calculado pela implementação, as séries dos gráficos e o TD3+BC.
Não treina, não usa o FIRASim e não altera nenhum dado.

Uso (raiz do projeto, .venv do WSL):
    PYTHONPATH=src .venv/bin/python apresentacao/html/ferramentas/gerar_dados.py
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[3]
DDPG = RAIZ / "resultados" / "ddpg"
TD3 = RAIZ / "resultados" / "td3bc_vi" / "01_coleta_final_20261117T073345_942874Z" / "dados"
SAIDA = Path(__file__).resolve().parents[1] / "dados"


def ler_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def ler_csv(p: Path) -> list[dict[str, str]]:
    with p.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def wilson(k: int, n: int, z: float = 1.959964) -> list[float]:
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(100 * max(0.0, c - h), 2), round(100 * min(1.0, c + h), 2)]


r3 = lambda v: round(float(v), 3)  # noqa: E731  (milímetros)

# ------------------------------------------------------------------ cenários
doc = ler_json(RAIZ / "configs" / "stage20b_pilot_evaluation_scenarios_v1.json")
cenarios = []
for i, s in enumerate(doc["scenarios"]):
    cenarios.append({"indice": i, "id": s["scenario_id"].replace("s20b-pilot-dev-", ""), "categoria": s["category"],
                     "robo": [r3(s["agent"]["x"]), r3(s["agent"]["y"]), r3(s["agent"]["orientation_rad"])],
                     "bola": [r3(s["target"]["x"]), r3(s["target"]["y"])],
                     "obstaculos": [[r3(o["x"]), r3(o["y"]), r3(o["orientation_rad"])] for o in s["obstacles"]],
                     "linha_bloqueada": bool(s["features"].get("line_blocked"))})
ids = [c["id"] for c in cenarios]


# ------------------------------------------------------------------ trajetórias gravadas
def trajetorias(csv_path: Path, json_path: Path, com_obstaculos: bool) -> dict:
    resumo = {e["scenario_id"].replace("s20b-pilot-dev-", ""): e for e in ler_json(json_path)["episodes"]}
    por_cenario: dict[str, list[dict[str, str]]] = {}
    for linha in ler_csv(csv_path):
        por_cenario.setdefault(linha["scenario_id"].replace("s20b-pilot-dev-", ""), []).append(linha)
    out = {}
    for cid in ids:
        linhas = sorted(por_cenario.get(cid, []), key=lambda l: int(l["step"]))
        e = resumo[cid]
        item = {"passos": int(e["steps"]), "termino": e["termination_reason"], "contato": bool(e["success"]),
                "robo": [[r3(l["robot_x"]), r3(l["robot_y"]), r3(l["robot_orientation"])] for l in linhas],
                "bola": [[r3(l["target_x"]), r3(l["target_y"])] for l in linhas]}
        if com_obstaculos and linhas and "obstacle_0_x" in linhas[0]:
            item["obstaculos"] = [[[r3(l[f"obstacle_{k}_x"]), r3(l[f"obstacle_{k}_y"])] for k in range(3)] for l in linhas]
        out[cid] = item
    return out


execucoes = {
    "uvf_classico": ("UVF clássico", DDPG / "uvf_classico" / "uvf_classic.csv", DDPG / "uvf_classico" / "uvf_classic.json", True),
    "base20": ("DDPG base, ep. 20", DDPG / "base_seed0/evaluations/episode_0020.csv", DDPG / "base_seed0/evaluations/episode_0020.json", False),
    "base100": ("DDPG base, ep. 100", DDPG / "base_seed0/evaluations/episode_0100.csv", DDPG / "base_seed0/evaluations/episode_0100.json", False),
    "uvf60": ("DDPG + UVF, ep. 60", DDPG / "uvf_seed0/evaluations/episode_0060.csv", DDPG / "uvf_seed0/evaluations/episode_0060.json", False),
    "uvf200": ("DDPG + UVF, ep. 200", DDPG / "uvf_seed0/evaluations/episode_0200.csv", DDPG / "uvf_seed0/evaluations/episode_0200.json", False),
}
replay = {}
for chave, (rotulo, c, j, obs) in execucoes.items():
    t = trajetorias(c, j, obs)
    replay[chave] = {"rotulo": rotulo, "contatos": sum(v["contato"] for v in t.values()), "cenarios": t,
                     "fonte": str(c.relative_to(RAIZ)).replace("\\", "/")}

# ------------------------------------------------------------------ campo UVF (implementação real)
from vsss_ai.config import UVFConfig  # noqa: E402
from vsss_ai.uvf import UnivectorField  # noqa: E402

campo_uvf = UnivectorField(UVFConfig())
cen_campo = cenarios[5]  # blocked_line-001: linha direta bloqueada, UVF clássico com contato
setas = []
for i in range(23):
    for j in range(19):
        x, y = -0.69 + i * (1.38 / 22), -0.59 + j * (1.18 / 18)
        d = campo_uvf.direction((x, y), tuple(cen_campo["bola"]), [tuple(o[:2]) for o in cen_campo["obstaculos"]]).direction
        setas.append([r3(x), r3(y), r3(d[0]), r3(d[1])])

# ------------------------------------------------------------------ séries dos gráficos
def contatos(pasta: str, eps) -> dict:
    out = {}
    for ep in eps:
        doc_av = ler_json(DDPG / pasta / "evaluations" / f"episode_{ep:04d}.json")
        r = [e["termination_reason"] for e in doc_av["episodes"]]
        k = r.count("target_contact")
        out[ep] = {"k": k, "n": len(r), "pct": 100 * k / len(r), "ic": wilson(k, len(r)),
                   "adversario": r.count("collision"), "parede": r.count("wall_collision") + r.count("out_of_bounds"),
                   "tempo": r.count("time_limit")}
    return out


classico = ler_json(DDPG / "uvf_classico" / "uvf_classic.json")
k_cl = sum(bool(e["success"]) for e in classico["episodes"])
treino_uvf = ler_csv(DDPG / "uvf_seed0" / "episodes.csv")
graficos = {
    "base": contatos("base_seed0", range(0, 101, 20)),
    "uvf": contatos("uvf_seed0", range(0, 201, 20)),
    "classico": {"k": k_cl, "n": 20, "pct": 100 * k_cl / 20, "ic": wilson(k_cl, 20)},
    "uvf_treino": {"episodio": [int(e["episode"]) for e in treino_uvf],
                   "q": [round(float(e["mean_q"]), 4) for e in treino_uvf],
                   "perda": [round(float(e["mean_critic_loss"]), 5) for e in treino_uvf]},
}
td3 = {}
for l in ler_csv(TD3 / "avaliacoes.csv"):
    td3.setdefault(f"{l['variant']}_s{l['seed']}", []).append([int(l["after_episode"]), round(100 * float(l["contact_rate"]), 2)])
for k in td3:
    td3[k].sort()
graficos["td3bc"] = td3
graficos["td3bc_episodios"] = sum(int(e["episodes"]) for e in ler_csv(TD3 / "execucoes.csv"))

dados = {
    "campo": {"comprimento": 1.50, "largura": 1.30, "raio_centro": 0.20, "gol_largura": 0.40, "gol_profundidade": 0.10,
              "meio_lado_robo": 0.0375, "raio_bola": 0.0215,
              "fonte": "third_party/FIRASim/src/configwidget.cpp (Divisão B); env.py (robô e bola)"},
    "cenarios": cenarios,
    "replay": replay,
    "campo_uvf": {"cenario": cen_campo["id"], "setas": setas, "fonte": "src/vsss_ai/uvf.py com UVFConfig() dos experimentos"},
    "graficos": graficos,
}
SAIDA.mkdir(parents=True, exist_ok=True)
texto = json.dumps(dados, ensure_ascii=False, separators=(",", ":"))
(SAIDA / "dados_apresentacao.json").write_text(texto, encoding="utf-8")
(SAIDA / "dados_apresentacao.js").write_text(
    "// Gerado por ferramentas/gerar_dados.py a partir de resultados/ e configs/. Não editar.\n"
    "window.DADOS = " + texto + ";\n", encoding="utf-8")
print(f"{len(texto) / 1e6:.2f} MB; replays: " + ", ".join(f"{k} {v['contatos']}/20" for k, v in replay.items())
      + f"; TD3+BC {graficos['td3bc_episodios']} episódios")
