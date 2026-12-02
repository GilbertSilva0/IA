/* Desenho do campo, do UVF, dos gráficos e do reprodutor de trajetórias gravadas.
   Tudo é lido de window.DADOS (dados/dados_apresentacao.js, gerado de resultados/). */
"use strict";

const NS = "http://www.w3.org/2000/svg";
const COR = { classico: "#338ced", base: "#e76624", uvf: "#00a888", texto: "#f3f6fa", texto2: "#a7b6c9", texto3: "#6f8299" };

function criar(tag, attrs = {}, pai = null, texto = null) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (texto !== null) e.textContent = texto;
  if (pai) pai.appendChild(e);
  return e;
}
const num = (v, casas = 0) => v.toFixed(casas).replace(".", ",");

/* ------------------------------------------------------------------ campo */
/* Unidades em milímetros. O grupo .mundo inverte o eixo y (y para cima, como no FIRASim). */
function campo(svg, { rotulos = true } = {}) {
  const c = DADOS.campo;
  const L = c.comprimento * 1000, W = c.largura * 1000, gw = c.gol_largura * 1000, gd = c.gol_profundidade * 1000;
  svg.setAttribute("viewBox", `${-L / 2 - gd - 30} ${-W / 2 - 30} ${L + 2 * gd + 60} ${W + 60 + (rotulos ? 70 : 0)}`);
  svg.classList.add("campo");
  const mundo = criar("g", { class: "mundo", transform: "scale(1,-1)" }, svg);
  criar("rect", { class: "gramado", x: -L / 2, y: -W / 2, width: L, height: W }, mundo);
  const m = { class: "marcacao" };
  criar("rect", { ...m, x: -L / 2, y: -W / 2, width: L, height: W }, mundo);
  criar("line", { ...m, x1: 0, y1: -W / 2, x2: 0, y2: W / 2 }, mundo);
  criar("circle", { ...m, cx: 0, cy: 0, r: c.raio_centro * 1000 }, mundo);
  criar("rect", { ...m, x: L / 2, y: -gw / 2, width: gd, height: gw }, mundo);
  criar("rect", { ...m, x: -L / 2 - gd, y: -gw / 2, width: gd, height: gw }, mundo);
  const camadas = { mundo, setas: criar("g", {}, mundo), trajetos: criar("g", {}, mundo), objetos: criar("g", {}, mundo),
                    rotulos: criar("g", {}, svg) };
  if (rotulos) {
    // escala de 20 cm, no canto inferior esquerdo
    const x0 = -L / 2 + 40, y0 = W / 2 + 62;
    criar("line", { x1: x0, y1: y0, x2: x0 + 200, y2: y0, stroke: COR.texto3, "stroke-width": 4 }, camadas.rotulos);
    criar("text", { class: "rotulo", x: x0 + 220, y: y0 + 11 }, camadas.rotulos, "20 cm");
  }
  return camadas;
}

function quadrado(pai, x, y, theta, classe, lado) {
  const g = criar("g", { transform: `translate(${x * 1000} ${y * 1000}) rotate(${(theta * 180) / Math.PI})` }, pai);
  criar("rect", { class: classe, x: -lado / 2, y: -lado / 2, width: lado, height: lado, rx: 4 }, g);
  criar("line", { class: "frente", x1: 0, y1: 0, x2: lado / 2 - 6, y2: 0 }, g);
  return g;
}

function objetosDoCenario(camadas, cen, { agente = true } = {}) {
  const lado = DADOS.campo.meio_lado_robo * 2000;
  cen.obstaculos.forEach(o => quadrado(camadas.objetos, o[0], o[1], o[2], "adversario", lado));
  criar("circle", { class: "bola", cx: cen.bola[0] * 1000, cy: cen.bola[1] * 1000, r: DADOS.campo.raio_bola * 1000 + 6 },
        camadas.objetos);
  if (agente) quadrado(camadas.objetos, cen.robo[0], cen.robo[1], cen.robo[2], "robo-agente", lado);
}

function rotulo(camadas, x, y, texto, { dx = 0, dy = 0, ancora = "middle", forte = false } = {}) {
  criar("text", { class: "rotulo" + (forte ? " forte" : ""), x: x * 1000 + dx, y: -y * 1000 + dy, "text-anchor": ancora },
        camadas.rotulos, texto);
}

function caminho(pontos) {
  return pontos.map((p, i) => `${i ? "L" : "M"}${(p[0] * 1000).toFixed(1)} ${(p[1] * 1000).toFixed(1)}`).join(" ");
}

function trajeto(camadas, pontos, cor, { duracao = 2.4, atraso = 0.5 } = {}) {
  return criar("path", { class: "trajeto traco", d: caminho(pontos), stroke: cor, pathLength: 1,
                         style: `--duracao:${duracao}s;--atraso-traco:${atraso}s` }, camadas.trajetos);
}

function setasUVF(camadas) {
  const comp = 38;
  for (const [x, y, ux, uy] of DADOS.campo_uvf.setas) {
    const X = x * 1000, Y = y * 1000, x1 = X - ux * comp, y1 = Y - uy * comp, x2 = X + ux * comp, y2 = Y + uy * comp;
    const a = Math.atan2(uy, ux), h = 14;
    const d = `M${x1} ${y1} L${x2} ${y2} M${x2 - h * Math.cos(a - 0.5)} ${y2 - h * Math.sin(a - 0.5)} L${x2} ${y2} ` +
              `L${x2 - h * Math.cos(a + 0.5)} ${y2 - h * Math.sin(a + 0.5)}`;
    criar("path", { class: "seta", d }, camadas.setas);
  }
}

/* ------------------------------------------------------------------ gráficos */
function grafico(svg, o) {
  const { w, h, m, x, y } = o;
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  svg.classList.add("grafico");
  const X = v => m.l + ((v - x[0]) / (x[1] - x[0])) * (w - m.l - m.r);
  const Y = v => h - m.b - ((v - y[0]) / (y[1] - y[0])) * (h - m.t - m.b);
  const g = criar("g", {}, svg);
  for (const t of o.yticks) {
    criar("line", { class: "grade", x1: m.l, x2: w - m.r, y1: Y(t), y2: Y(t) }, g);
    criar("text", { class: "tick", x: m.l - 12, y: Y(t) + 6, "text-anchor": "end" }, g, (o.fmtY || (v => v))(t));
  }
  for (const t of o.xticks) criar("text", { class: "tick", x: X(t), y: h - m.b + 30, "text-anchor": "middle" }, g, (o.fmtX || (v => v))(t));
  criar("line", { class: "eixo", x1: m.l, x2: w - m.r, y1: h - m.b, y2: h - m.b }, g);
  if (o.xlabel) criar("text", { class: "titulo-eixo", x: (m.l + w - m.r) / 2, y: h - 8, "text-anchor": "middle" }, g, o.xlabel);
  if (o.ylabel) criar("text", { class: "titulo-eixo", x: -(m.t + h - m.b) / 2, y: 22, transform: "rotate(-90)", "text-anchor": "middle" }, g, o.ylabel);
  return { X, Y, g, svg };
}

function serieComIC(gr, pontos, cor, { desloc = 0, marcador = "circulo", atraso = 0.4 } = {}) {
  // pontos: [{x, pct, ic:[lo,hi]}]
  const ic = criar("g", { "data-entrada-grafico": "", style: "--atraso:2" }, gr.g);
  for (const p of pontos) {
    if (!p.ic) continue;
    const xx = gr.X(p.x) + desloc;
    criar("line", { class: "ic", x1: xx, x2: xx, y1: gr.Y(p.ic[0]), y2: gr.Y(p.ic[1]), stroke: cor }, ic);
    for (const v of p.ic) criar("line", { class: "ic", x1: xx - 6, x2: xx + 6, y1: gr.Y(v), y2: gr.Y(v), stroke: cor }, ic);
  }
  const d = pontos.map((p, i) => `${i ? "L" : "M"}${gr.X(p.x) + desloc} ${gr.Y(p.pct)}`).join(" ");
  criar("path", { class: "serie traco", d, stroke: cor, pathLength: 1, style: `--duracao:1.8s;--atraso-traco:${atraso}s` }, gr.g);
  const pts = criar("g", { "data-entrada-grafico": "", style: "--atraso:1" }, gr.g);
  for (const p of pontos) {
    const xx = gr.X(p.x) + desloc, yy = gr.Y(p.pct);
    if (marcador === "quadrado") criar("rect", { class: "ponto", x: xx - 8, y: yy - 8, width: 16, height: 16, fill: cor }, pts);
    else criar("circle", { class: "ponto", cx: xx, cy: yy, r: 8.5, fill: cor }, pts);
  }
}

function referencia(gr, valor, cor, texto, xmin, xmax, { lado = "fim", dy = -12 } = {}) {
  const grp = criar("g", { "data-entrada-grafico": "", style: "--atraso:0" }, gr.g);
  criar("line", { class: "ref", x1: gr.X(xmin), x2: gr.X(xmax), y1: gr.Y(valor), y2: gr.Y(valor), stroke: cor }, grp);
  criar("text", { class: "rotulo-serie", x: lado === "fim" ? gr.X(xmax) : gr.X(xmin), y: gr.Y(valor) + dy,
                  "text-anchor": lado === "fim" ? "end" : "start", fill: COR.texto }, grp, texto);
}

function anotar(gr, x, y, linhas, { ax, ay, ancora = "start", atraso = 3, topo = false } = {}) {
  const grp = criar("g", { "data-entrada-grafico": "", style: `--atraso:${atraso}` }, gr.g);
  // topo: a linha de chamada termina acima do texto (não cruza as letras)
  if (ax !== undefined) criar("line", { x1: gr.X(ax), y1: gr.Y(ay), x2: topo ? gr.X(ax) : gr.X(x) + (ancora === "end" ? 10 : -10), y2: topo ? gr.Y(y) - 36 : gr.Y(y) - 4, stroke: COR.texto3, "stroke-width": 1.5 }, grp);
  linhas.forEach((t, i) => criar("text", { class: "anotacao" + (i ? " sec" : ""), x: gr.X(x), y: gr.Y(y) - 10 + i * 26, "text-anchor": ancora }, grp, t));
}

function pontosContato(serie) {
  return Object.entries(serie).map(([ep, v]) => ({ x: +ep, pct: v.pct, ic: v.ic, k: v.k, n: v.n })).sort((a, b) => a.x - b.x);
}

/* Slide 9: episódios comuns 0–100 */
function graficoComuns(svg) {
  const G = DADOS.graficos;
  const gr = grafico(svg, { w: 1000, h: 600, m: { l: 78, r: 170, t: 30, b: 70 }, x: [0, 100], y: [0, 100],
    xticks: [0, 20, 40, 60, 80, 100], yticks: [0, 20, 40, 60, 80, 100], fmtY: v => v + "%",
    xlabel: "episódio de treino (avaliação a cada 20)", ylabel: "contato na avaliação" });
  referencia(gr, G.classico.pct, COR.classico, `UVF clássico ${num(G.classico.pct)}%`, 0, 100, { lado: "inicio", dy: -14 });
  const uvf = pontosContato(G.uvf).filter(p => p.x <= 100), base = pontosContato(G.base);
  serieComIC(gr, uvf, COR.uvf, { desloc: 5 });
  serieComIC(gr, base, COR.base, { desloc: -5, marcador: "quadrado", atraso: 0.6 });
  const fim = criar("g", { "data-entrada-grafico": "", style: "--atraso:3" }, gr.g);
  criar("text", { class: "rotulo-serie", x: gr.X(100) + 22, y: gr.Y(uvf.at(-1).pct) + 8, fill: COR.texto }, fim, "DDPG + UVF");
  criar("text", { class: "rotulo-serie", x: gr.X(100) + 22, y: gr.Y(base.at(-1).pct) + 8, fill: COR.texto }, fim, "DDPG base");
  const p60u = uvf.find(p => p.x === 60), p60b = base.find(p => p.x === 60);
  anotar(gr, 66, p60u.pct + 9, [`ep. 60: ${num(p60u.pct)}%`], { atraso: 4 });
  anotar(gr, 64, p60b.pct + 9, [`ep. 60: ${num(p60b.pct)}%`], { atraso: 4 });
}

/* Slide 10: DDPG + UVF até o episódio 200 */
function graficoEvolucao(svg) {
  const G = DADOS.graficos;
  const gr = grafico(svg, { w: 1000, h: 470, m: { l: 78, r: 30, t: 30, b: 70 }, x: [0, 200], y: [0, 100],
    xticks: [0, 40, 80, 120, 160, 200], yticks: [0, 25, 50, 75, 100], fmtY: v => v + "%",
    xlabel: "episódio de treino (avaliação a cada 20)", ylabel: "contato" });
  referencia(gr, G.classico.pct, COR.classico, `UVF clássico ${num(G.classico.pct)}%`, 0, 200, { dy: -14 });
  const uvf = pontosContato(G.uvf);
  serieComIC(gr, uvf, COR.uvf, { atraso: 0.4 });
  const p60 = uvf.find(p => p.x === 60), p200 = uvf.find(p => p.x === 200);
  anotar(gr, 90, 86, [`pico: ${p60.k}/20 (${num(p60.pct)}%)`, "no episódio 60"], { ax: 62, ay: p60.pct + 1 });
  // acima da barra de IC do ep. 200, sem linha de chamada (nada cruza o texto)
  anotar(gr, 200, 67, [`ep. 200: ${p200.k}/20 (${num(p200.pct)}%)`, "último executado"], { ancora: "end", atraso: 4 });
}

function mini(svg, valores, { y, yticks, fmt, titulo, log = false }) {
  const tr = log ? v => Math.log10(v) : v => v;
  const gr = grafico(svg, { w: 480, h: 230, m: { l: 66, r: 16, t: 44, b: 46 }, x: [0, 200], y: y.map(tr),
    xticks: [0, 100, 200], yticks: yticks.map(tr), fmtY: v => fmt(log ? 10 ** v : v) });
  criar("text", { class: "titulo-eixo", x: 66, y: 24 }, gr.g, titulo);
  const pts = valores.filter(([, v]) => v > 0 || !log);
  const d = pts.map(([e, v], i) => `${i ? "L" : "M"}${gr.X(e)} ${gr.Y(tr(v))}`).join(" ");
  criar("path", { class: "serie traco", d, stroke: COR.uvf, "stroke-width": 2.5, pathLength: 1, style: "--duracao:2s;--atraso-traco:1.2s" }, gr.g);
}

function minisCritic(svgQ, svgP) {
  const t = DADOS.graficos.uvf_treino;
  mini(svgQ, t.episodio.map((e, i) => [e, t.q[i]]), { y: [0, 25], yticks: [0, 10, 20], fmt: v => num(v), titulo: "Q médio estimado (DDPG + UVF)" });
  // episódio 0 fora: só 59 atualizações ao fim dos passos aleatórios iniciais
  mini(svgP, t.episodio.slice(1).map((e, i) => [e, t.perda[i + 1]]), { y: [0.2, 3], yticks: [0.2, 0.5, 1, 2], log: true,
       fmt: v => num(v, v < 1 ? 1 : 0), titulo: "Erro do Critic, escala log (DDPG + UVF)" });
}

/* Slide 11: TD3+BC, um painel por variante */
function graficoTD3(svg) {
  const T = DADOS.graficos.td3bc;
  svg.setAttribute("viewBox", "0 0 1000 700");
  svg.classList.add("grafico");
  const paineis = [["base", "TD3+BC, recompensa base", 0], ["uvf", "TD3+BC, base + UVF (β = 0,01)", 350]];
  for (const [v, titulo, oy] of paineis) {
    const sub = criar("svg", { x: 0, y: oy, width: 1000, height: 350, overflow: "visible" }, svg);
    const gr = grafico(sub, { w: 1000, h: 350, m: { l: 78, r: 120, t: 50, b: 60 }, x: [0, 2000], y: [50, 100],
      xticks: oy ? [0, 500, 1000, 1500, 2000] : [], yticks: [50, 75, 100], fmtY: v2 => v2 + "%",
      xlabel: oy ? "episódio de treino (avaliação a cada 100)" : "" });
    sub.removeAttribute("viewBox");
    criar("text", { class: "titulo-eixo", x: 78, y: 28, "font-weight": 600 }, gr.g, titulo);
    const cor = v === "base" ? COR.base : COR.uvf;
    const curvas = [0, 1, 2].map(s => T[`${v}_s${s}`]);
    curvas.forEach((c, s) => {
      const degradada = v === "uvf" && s === 1;
      const d = c.map(([e, p], i) => `${i ? "L" : "M"}${gr.X(e)} ${gr.Y(p)}`).join(" ");
      // a semente degradada fica tracejada (sem a animação de traço, que usaria o mesmo stroke-dasharray)
      criar("path", degradada
        ? { class: "serie", d, stroke: cor, "stroke-width": 3.5, style: "stroke-dasharray:12 8" }
        : { class: "serie traco", d, stroke: cor, "stroke-width": 2, opacity: 0.7, pathLength: 1, style: "--duracao:1.6s;--atraso-traco:0.4s" }, gr.g);
    });
    // rótulos finais ordenados pelo valor e afastados no mínimo 24 px (evita sobreposição)
    const finais = curvas.map((c, s) => ({ s, p: c.at(-1)[1], y: gr.Y(c.at(-1)[1]) })).sort((a, b) => a.y - b.y);
    finais.forEach((f, i) => { if (i && f.y < finais[i - 1].y + 24) f.y = finais[i - 1].y + 24; });
    finais.forEach(f => criar("text", { class: "tick", x: gr.X(2000) + 14, y: f.y + 6, fill: COR.texto2 }, gr.g, `s${f.s}: ${num(f.p)}%`));
    const media = curvas[0].map(([e], i) => [e, (curvas[0][i][1] + curvas[1][i][1] + curvas[2][i][1]) / 3]);
    criar("path", { class: "serie traco", d: media.map(([e, p], i) => `${i ? "L" : "M"}${gr.X(e)} ${gr.Y(p)}`).join(" "),
                    stroke: COR.texto, "stroke-width": 3.5, pathLength: 1, style: "--duracao:1.6s;--atraso-traco:1s" }, gr.g);
    if (v === "uvf") {
      const fim = curvas[1].at(-1);
      anotar(gr, 2000, 63, ["semente 1 (tracejada): 100% → 80%", "degradada pelo critério pré-registrado"], { ax: 2000, ay: fim[1] - 1.5, ancora: "end", topo: true, atraso: 4 });
    }
  }
  const leg = criar("g", { transform: "translate(470 18)" }, svg);
  criar("line", { x1: 0, x2: 34, y1: 0, y2: 0, stroke: COR.texto, "stroke-width": 3.5 }, leg);
  const tMedia = criar("text", { class: "tick", x: 44, y: 6 }, leg, "média de 3 sementes");
  const x2 = 44 + ((tMedia.getComputedTextLength && tMedia.getComputedTextLength()) || 200) + 36;
  criar("line", { x1: x2, x2: x2 + 34, y1: 0, y2: 0, stroke: COR.texto2, "stroke-width": 2 }, leg);
  criar("text", { class: "tick", x: x2 + 44, y: 6 }, leg, "cada semente");
}

/* ------------------------------------------------------------------ reprodutor de trajetórias gravadas */
class Reprodutor {
  constructor(svg, estado) {
    this.svg = svg; this.estado = estado; this.passo = 0; this.velocidade = 2; this.tocando = false; this._ultimo = 0;
    this.camadas = campo(svg);
    this.cor = { uvf_classico: COR.classico, base20: COR.base, base100: COR.base, uvf60: COR.uvf, uvf200: COR.uvf };
  }
  carregar(chave, indice) {
    this.pausar();
    this.chave = chave; this.cen = DADOS.cenarios[indice]; this.run = DADOS.replay[chave].cenarios[this.cen.id];
    const c = this.camadas; c.trajetos.replaceChildren(); c.objetos.replaceChildren();
    this.linha = criar("path", { class: "trajeto", stroke: this.cor[chave], d: "" }, c.trajetos);
    const lado = DADOS.campo.meio_lado_robo * 2000;
    this.obs = this.cen.obstaculos.map(o => quadrado(c.objetos, o[0], o[1], o[2], "adversario", lado));
    this.bola = criar("circle", { class: "bola", r: DADOS.campo.raio_bola * 1000 + 6 }, c.objetos);
    this.robo = quadrado(c.objetos, this.cen.robo[0], this.cen.robo[1], this.cen.robo[2], "robo-agente", lado);
    this.passo = 0; this.desenhar();
  }
  desenhar() {
    const r = this.run, n = r.robo.length, i = Math.min(this.passo, n - 1);
    const p = n ? r.robo[i] : this.cen.robo, b = n ? r.bola[i] : this.cen.bola;
    this.robo.setAttribute("transform", `translate(${p[0] * 1000} ${p[1] * 1000}) rotate(${(p[2] * 180) / Math.PI})`);
    this.bola.setAttribute("cx", b[0] * 1000); this.bola.setAttribute("cy", b[1] * 1000);
    if (r.obstaculos) r.obstaculos[i].forEach((o, k) => {
      const ang = this.cen.obstaculos[k][2];
      this.obs[k].setAttribute("transform", `translate(${o[0] * 1000} ${o[1] * 1000}) rotate(${(ang * 180) / Math.PI})`);
    });
    this.linha.setAttribute("d", caminho([this.cen.robo, ...r.robo.slice(0, i + 1)]));
    const termino = { target_contact: "contato com a bola", collision: "colisão com adversário", wall_collision: "colisão com a parede",
                      out_of_bounds: "saída do campo", time_limit: "tempo esgotado (600 decisões)" }[r.termino] || r.termino;
    const fim = this.passo >= n - 1;
    this.estado.innerHTML = `decisão <b>${Math.min(this.passo + 1, n)}</b> / ${n} · ${(Math.min(this.passo + 1, n) / 10).toFixed(1).replace(".", ",")} s` +
      (fim ? ` · término gravado: <b>${termino}</b>` : "");
  }
  tocar() {
    if (this.passo >= this.run.robo.length - 1) this.passo = 0;
    this.pausar();
    this.tocando = true;
    // 10 decisões por segundo (0,1 s cada, como no FIRASim) × velocidade; temporizador simples
    this._timer = setInterval(() => {
      this.passo = Math.min(this.passo + 1, this.run.robo.length - 1);
      this.desenhar();
      if (this.passo >= this.run.robo.length - 1) { this.pausar(); this.aoParar && this.aoParar(); }
    }, 100 / this.velocidade);
  }
  pausar() { this.tocando = false; clearInterval(this._timer); }
  reiniciar() { this.passo = 0; this.desenhar(); }
}

window.Visual = { campo, objetosDoCenario, rotulo, trajeto, setasUVF, graficoComuns, graficoEvolucao, minisCritic, graficoTD3, Reprodutor, criar, num };
