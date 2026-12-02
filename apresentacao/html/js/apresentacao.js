/* Navegação, escala 16:9, notas do apresentador, vídeos, reprodutor e autoteste. Sem dependências externas. */
"use strict";

(function () {
  const palco = document.getElementById("palco");
  const slides = Array.from(document.querySelectorAll(".slide"));
  const contador = document.getElementById("contador");
  const progresso = document.getElementById("progresso");
  const params = new URLSearchParams(location.search);
  let atual = 0;

  /* ------------------------------------------------------------ escala */
  function ajustar() {
    // palco de 1920 × 1080 centrado e escalado para caber na janela (16:9, sem cortar)
    const s = Math.min(window.innerWidth / 1920, window.innerHeight / 1080);
    palco.style.transformOrigin = "center center";
    palco.style.transform = `translate(-50%, -50%) scale(${s})`;
  }
  window.addEventListener("resize", ajustar);

  /* ------------------------------------------------------------ navegação */
  function ir(i, { historico = true } = {}) {
    i = Math.max(0, Math.min(slides.length - 1, i));
    slides[atual].classList.remove("ativo");
    slides[atual].querySelectorAll("video").forEach(v => v.pause());
    atual = i;
    slides[atual].classList.add("ativo");
    contador.textContent = `${String(atual + 1).padStart(2, "0")} / ${slides.length}`;
    progresso.style.width = `${((atual + 1) / slides.length) * 100}%`;
    if (historico) history.replaceState(null, "", `#${atual + 1}`);
    document.querySelector(".ajuda").style.visibility = atual === 0 ? "visible" : "hidden";
    if (document.getElementById("camada-notas").classList.contains("aberta")) mostrarNotas();
    document.dispatchEvent(new CustomEvent("slide", { detail: atual }));
  }
  const proximo = () => ir(atual + 1), anterior = () => ir(atual - 1);

  document.addEventListener("keydown", e => {
    if (e.target.closest && e.target.closest("select, input, textarea")) return;
    const k = e.key;
    if (["ArrowRight", "ArrowDown", "PageDown", " "].includes(k)) { e.preventDefault(); proximo(); }
    else if (["ArrowLeft", "ArrowUp", "PageUp"].includes(k)) { e.preventDefault(); anterior(); }
    else if (k === "Home") ir(0);
    else if (k === "End") ir(slides.length - 1);
    else if (k === "f" || k === "F") telaCheia();
    else if (k === "n" || k === "N") alternarNotas();
    else if (k === "Escape") fecharCamadas();
  });
  document.getElementById("btn-anterior").addEventListener("click", anterior);
  document.getElementById("btn-proximo").addEventListener("click", proximo);
  document.getElementById("btn-tela-cheia").addEventListener("click", telaCheia);
  document.getElementById("btn-notas").addEventListener("click", alternarNotas);

  function telaCheia() {
    if (!document.fullscreenElement) document.documentElement.requestFullscreen?.().catch(() => {});
    else document.exitFullscreen?.();
  }

  /* ------------------------------------------------------------ camadas: notas e vídeos */
  const camadaNotas = document.getElementById("camada-notas"), camadaVideos = document.getElementById("camada-videos");
  function mostrarNotas() {
    const notas = slides[atual].querySelector("aside.notas");
    camadaNotas.querySelector(".quem").textContent =
      `Slide ${atual + 1} de ${slides.length} · fala: ${notas ? notas.dataset.quem : "—"}`;
    camadaNotas.querySelector(".texto-notas").innerHTML = notas ? notas.innerHTML : "<p>Sem notas.</p>";
  }
  function alternarNotas() {
    if (camadaNotas.classList.toggle("aberta")) mostrarNotas();
  }
  function fecharCamadas() {
    camadaNotas.classList.remove("aberta");
    camadaVideos.classList.remove("aberta");
    camadaVideos.querySelectorAll("video").forEach(v => v.pause());
  }
  document.querySelectorAll("[data-fechar]").forEach(b => b.addEventListener("click", fecharCamadas));
  document.getElementById("btn-videos").addEventListener("click", () => camadaVideos.classList.add("aberta"));

  /* ------------------------------------------------------------ slide 5: treino × avaliação */
  const s5 = document.getElementById("s5");
  const textoModo = {
    treino: "Treinamento: ruído na ação, experiências no replay buffer e atualização do Critic e do Actor a cada passo.",
    avaliacao: "Avaliação: sem ruído e sem atualizar pesos. É assim que os resultados foram medidos.",
  };
  document.querySelectorAll("#s5 .alternador button").forEach(b => b.addEventListener("click", () => {
    const modo = b.dataset.modo;
    s5.classList.toggle("modo-avaliacao", modo === "avaliacao");
    document.querySelectorAll("#s5 .alternador button").forEach(x => x.setAttribute("aria-pressed", String(x === b)));
    document.getElementById("estado-modo").textContent = textoModo[modo];
  }));
  document.getElementById("estado-modo").textContent = textoModo.treino;

  /* ------------------------------------------------------------ slide 13: copiar comandos */
  function copiarAntigo(texto) {
    const t = document.createElement("textarea"); t.value = texto; document.body.appendChild(t); t.select();
    let ok = false; try { ok = document.execCommand("copy"); } catch (_) { ok = false; }
    t.remove(); return ok;
  }
  async function copiar(texto) {
    // A API moderna pode ficar pendente (permissão) em páginas file://: limite de 400 ms, depois o método antigo.
    if (navigator.clipboard && navigator.clipboard.writeText) {
      const limite = new Promise(r => setTimeout(() => r("tempo"), 400));
      const r = await Promise.race([navigator.clipboard.writeText(texto).then(() => "ok", () => "erro"), limite]);
      if (r === "ok") return true;
    }
    return copiarAntigo(texto);
  }
  document.querySelectorAll("button.copiar").forEach(b => b.addEventListener("click", async () => {
    const ok = await copiar(b.dataset.comando);
    const antes = b.textContent; b.textContent = ok ? "Copiado" : "Copie manualmente"; b.classList.toggle("ok", ok);
    setTimeout(() => { b.textContent = antes; b.classList.remove("ok"); }, 1800);
  }));

  /* ------------------------------------------------------------ desenhos */
  const V = window.Visual;
  const cenLinha = DADOS.cenarios.find(c => c.id === DADOS.campo_uvf.cenario);
  const trajClassico = DADOS.replay.uvf_classico.cenarios[cenLinha.id];

  // slide 1: trajetória gravada desenhando-se no campo
  (function () {
    const c = V.campo(document.getElementById("campo-abertura"), { rotulos: false });
    V.objetosDoCenario(c, cenLinha, { agente: true });
    V.trajeto(c, [cenLinha.robo, ...trajClassico.robo], "#338ced", { duracao: 3.2, atraso: 0.8 });
  })();

  // slide 3: problema
  (function () {
    const c = V.campo(document.getElementById("campo-problema"));
    V.objetosDoCenario(c, cenLinha);
    V.criar("line", { class: "linha-bloqueada", x1: cenLinha.robo[0] * 1000, y1: cenLinha.robo[1] * 1000,
                      x2: cenLinha.bola[0] * 1000, y2: cenLinha.bola[1] * 1000 }, c.trajetos);
    V.trajeto(c, [cenLinha.robo, ...trajClassico.robo], "#338ced", { duracao: 2.6, atraso: 1.0 });
    // rótulos em áreas livres: à esquerda da linha direta, longe da rota de desvio (que contorna pela direita)
    V.rotulo(c, cenLinha.robo[0], cenLinha.robo[1], "início", { dx: -60, dy: 14, ancora: "end", forte: true });
    V.rotulo(c, cenLinha.bola[0], cenLinha.bola[1], "bola", { dx: -55, dy: 14, ancora: "end", forte: true });
    const o = cenLinha.obstaculos.reduce((a, b) => (b[0] < a[0] ? b : a));
    V.rotulo(c, o[0], o[1], "adversários", { dy: 100 });
    const mx = (cenLinha.robo[0] + cenLinha.bola[0]) / 2, my = (cenLinha.robo[1] + cenLinha.bola[1]) / 2;
    V.rotulo(c, mx, my, "trajeto direto", { dx: -90, dy: 165, ancora: "end" });
    V.rotulo(c, mx, my, "bloqueado", { dx: -90, dy: 213, ancora: "end" });
  })();

  // slide 4: campo UVF calculado pela implementação
  (function () {
    const c = V.campo(document.getElementById("campo-uvf"));
    V.setasUVF(c);
    V.objetosDoCenario(c, cenLinha);
    V.trajeto(c, [cenLinha.robo, ...trajClassico.robo], "#338ced", { duracao: 2.4, atraso: 0.9 });
  })();

  V.graficoComuns(document.getElementById("grafico-comuns"));
  V.graficoEvolucao(document.getElementById("grafico-evolucao"));
  V.minisCritic(document.getElementById("mini-q"), document.getElementById("mini-perda"));
  V.graficoTD3(document.getElementById("grafico-td3"));

  // slide 13: reprodutor das avaliações gravadas
  const rep = new V.Reprodutor(document.getElementById("campo-replay"), document.getElementById("replay-estado"));
  const selExec = document.getElementById("sel-execucao"), selCen = document.getElementById("sel-cenario");
  const btnTocar = document.getElementById("btn-tocar"), btnReiniciar = document.getElementById("btn-reiniciar"),
        selVel = document.getElementById("sel-velocidade");
  DADOS.cenarios.forEach(c => selCen.add(new Option(`${c.indice} · ${c.id}`, c.indice)));
  selCen.value = String(cenLinha.indice);
  const carregar = () => { rep.carregar(selExec.value, +selCen.value); btnTocar.textContent = "Reproduzir"; atualizarResumo(); };
  function atualizarResumo() {
    const r = DADOS.replay[selExec.value];
    document.getElementById("replay-resumo").textContent =
      `${r.rotulo}: ${r.contatos}/20 contatos nesta avaliação gravada · fonte: ${r.fonte}`;
  }
  rep.aoParar = () => { btnTocar.textContent = "Reproduzir"; };
  selExec.addEventListener("change", carregar);
  selCen.addEventListener("change", carregar);
  selVel.addEventListener("change", () => { rep.velocidade = +selVel.value; if (rep.tocando) rep.tocar(); });
  btnTocar.addEventListener("click", () => {
    if (rep.tocando) { rep.pausar(); btnTocar.textContent = "Reproduzir"; } else { rep.tocar(); btnTocar.textContent = "Pausar"; }
  });
  btnReiniciar.addEventListener("click", () => { rep.pausar(); rep.reiniciar(); btnTocar.textContent = "Reproduzir"; });
  carregar();
  document.addEventListener("slide", e => { if (e.detail !== 12) { rep.pausar(); btnTocar.textContent = "Reproduzir"; } });

  /* ------------------------------------------------------------ professor (opcional, js/config.js) */
  if (window.CONFIG && CONFIG.professor) {
    const p = document.getElementById("professor"); p.textContent = `Professor(a): ${CONFIG.professor}`; p.hidden = false;
  }

  /* ------------------------------------------------------------ início */
  if (params.has("estatico")) document.body.classList.add("estatico");
  ajustar();
  const pedido = parseInt(params.get("slide") || location.hash.slice(1), 10);
  slides[0].classList.add("ativo");
  ir(Number.isFinite(pedido) ? pedido - 1 : 0, { historico: false });
  if (params.has("notas")) alternarNotas();
  if (params.has("videos")) camadaVideos.classList.add("aberta");

  window.Apresentacao = { ir, proximo, anterior, atual: () => atual, total: slides.length, reprodutor: rep };
  if (params.has("teste")) window.addEventListener("load", () => setTimeout(() => window.Autoteste && Autoteste.rodar(), 300));
})();
