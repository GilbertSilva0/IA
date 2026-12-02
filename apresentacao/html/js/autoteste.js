/* Autoteste da apresentação: index.html?teste=1. Escreve o relatório em <pre id="teste"> e no título. */
"use strict";

window.Autoteste = {
  async rodar() {
    const A = window.Apresentacao, R = [], ok = (nome, cond, info = "") => R.push({ nome, ok: !!cond, info: String(info) });
    const esperar = ms => new Promise(r => setTimeout(r, ms));
    const slides = Array.from(document.querySelectorAll(".slide"));
    document.body.classList.add("estatico");

    ok("13 slides", slides.length === 13, slides.length);
    slides.forEach((s, i) => {
      const n = s.querySelector("aside.notas");
      ok(`slide ${i + 1}: notas e responsável`, n && n.dataset.quem && n.textContent.trim().length > 40, n ? n.dataset.quem : "sem notas");
    });

    // mídias locais
    for (const img of document.querySelectorAll("img")) {
      if (!img.complete) await new Promise(r => { img.onload = img.onerror = r; setTimeout(r, 5000); });
      ok(`imagem ${img.getAttribute("src")}`, img.naturalWidth > 0, `${img.naturalWidth}×${img.naturalHeight}`);
    }
    for (const v of document.querySelectorAll("video")) {
      if (v.readyState < 1) await new Promise(r => { v.onloadedmetadata = v.onerror = r; v.load(); setTimeout(r, 8000); });
      ok(`vídeo ${v.querySelector("source")?.getAttribute("src") || v.src}`, v.videoWidth > 0 && v.duration > 0,
         `${v.videoWidth}×${v.videoHeight}, ${v.duration ? v.duration.toFixed(1) : "?"} s`);
    }
    const externos = Array.from(document.querySelectorAll("[src],[href]"))
      .map(e => e.getAttribute("src") || e.getAttribute("href")).filter(u => /^(https?:)?\/\//.test(u));
    ok("sem recursos externos (funciona offline)", externos.length === 0, externos.join(" "));

    // números exibidos × dados validados
    const G = DADOS.graficos;
    ok("ep. 60: base 10%", G.base[60].pct === 10, G.base[60].pct);
    ok("ep. 60: DDPG + UVF 80%", G.uvf[60].pct === 80, G.uvf[60].pct);
    ok("ep. 200: DDPG + UVF 25%", G.uvf[200].pct === 25, G.uvf[200].pct);
    ok("UVF clássico 95%", G.classico.pct === 95, G.classico.pct);
    ok("TD3+BC 12.000 episódios", G.td3bc_episodios === 12000, G.td3bc_episodios);
    ok("TD3+BC uvf semente 1 final 80%", G.td3bc.uvf_s1.at(-1)[1] === 80, G.td3bc.uvf_s1.at(-1));
    ok("TD3+BC: 21 avaliações por execução", Object.values(G.td3bc).every(c => c.length === 21), "");
    for (const [k, r] of Object.entries(DADOS.replay)) {
      const coerente = Object.values(r.cenarios).every(c => c.robo.length === c.passos);
      ok(`trajetórias ${k}: passos = linhas gravadas`, coerente, `${r.contatos}/20`);
    }
    const texto = i => slides[i].textContent.replace(/\s+/g, " ");
    const contem = (i, ...t) => t.every(x => texto(i).includes(x));
    ok("slide 8 informa 107, 200, 20 cenários, 0 a 100 e 2.000 planejados", contem(7, "107", "200", "20 cenários", "0–100", "2.000"));
    ok("slide 9 destaca 10%, 80% e 95%", contem(8, "10%", "80%", "95%"));
    ok("slide 10 destaca 80% e 25%", contem(9, "80%", "25%"));
    ok("slide 11 informa 12.000 episódios e 6 execuções", contem(10, "12.000", "6"));
    ok("slide 13 identifica TD3+BC e plano B", contem(12, "TD3+BC", "gravad"));

    // layout: nada fora do palco nem cortado
    const palco = document.getElementById("palco");
    for (let i = 0; i < slides.length; i++) {
      A.ir(i);
      await esperar(60);
      const pr = palco.getBoundingClientRect(), esc = pr.width / 1920, falhas = [];
      // áreas reservadas: contador de slides e botões de navegação (nada pode encostar neles)
      const reservadas = ["contador", "navegacao"].map(id => document.getElementById(id).getBoundingClientRect());
      const cruza = (a, b) => a.left < b.right && a.right > b.left && a.top < b.bottom && a.bottom > b.top;
      slides[i].querySelectorAll("h1,h2,h3,p,li,pre,code,figure,img:not(.recorte img),svg.campo,svg.grafico,svg.diagrama,.leitura,.metodo,.passo,.faixa,.mensagem,.terminais,.protocolo,.limitacoes,.legenda,.recorte,math,.alternador,.replay-topo")
        .forEach(el => {
          const r = el.getBoundingClientRect();
          if (r.width === 0 || el.closest(".camada")) return;
          const top = (r.top - pr.top) / esc, bot = (r.bottom - pr.top) / esc, esq = (r.left - pr.left) / esc, dir = (r.right - pr.left) / esc;
          if (reservadas.some(z => cruza(r, z))) falhas.push(`sobre o contador/navegação: ${el.tagName.toLowerCase()}.${el.className.baseVal ?? el.className}`);
          if (top < -1 || esq < -1 || dir > 1921 || bot > 1040) falhas.push(`${el.tagName.toLowerCase()}.${el.className.baseVal ?? el.className} [${Math.round(esq)},${Math.round(top)}–${Math.round(dir)},${Math.round(bot)}]`);
          if (["P", "LI", "H1", "H2", "H3", "CODE", "PRE"].includes(el.tagName) && (el.scrollWidth > el.clientWidth + 2 || el.scrollHeight > el.clientHeight + 2) && getComputedStyle(el).overflow !== "visible")
            falhas.push(`cortado: ${el.tagName.toLowerCase()} "${el.textContent.trim().slice(0, 40)}"`);
        });
      ok(`slide ${i + 1}: nada fora do palco nem cortado`, falhas.length === 0, falhas.slice(0, 4).join(" | "));
    }

    // teclado
    const tecla = k => document.dispatchEvent(new KeyboardEvent("keydown", { key: k, bubbles: true }));
    A.ir(0); tecla("ArrowRight"); const a1 = A.atual(); tecla("PageDown"); const a2 = A.atual(); tecla("PageUp"); const a3 = A.atual();
    tecla("End"); const a4 = A.atual(); tecla("Home"); const a5 = A.atual(); tecla("ArrowLeft"); const a6 = A.atual();
    ok("teclado: → PageDown PageUp End Home ←", [a1, a2, a3, a4, a5, a6].join() === "1,2,1,12,0,0", [a1, a2, a3, a4, a5, a6].join());
    tecla("n"); ok("tecla N abre as notas", document.getElementById("camada-notas").classList.contains("aberta"));
    tecla("Escape"); ok("Esc fecha as notas", !document.getElementById("camada-notas").classList.contains("aberta"));

    // botões: cada um tem efeito verificável
    A.ir(4);
    document.querySelector('#s5 .alternador button[data-modo="avaliacao"]').click();
    ok("slide 5: botão Avaliação desliga as partes de treino", document.getElementById("s5").classList.contains("modo-avaliacao"));
    document.querySelector('#s5 .alternador button[data-modo="treino"]').click();
    ok("slide 5: botão Treinamento religa", !document.getElementById("s5").classList.contains("modo-avaliacao"));
    A.ir(12);
    const rep = A.reprodutor;
    document.getElementById("sel-velocidade").value = "8"; document.getElementById("sel-velocidade").dispatchEvent(new Event("change"));
    document.getElementById("btn-tocar").click(); await esperar(700);
    ok("slide 13: Reproduzir avança a trajetória gravada", rep.passo > 0, `decisão ${rep.passo}`);
    document.getElementById("btn-reiniciar").click();
    ok("slide 13: Reiniciar volta ao início", rep.passo === 0 && !rep.tocando);
    const sel = document.getElementById("sel-execucao"); sel.value = "uvf60"; sel.dispatchEvent(new Event("change"));
    ok("slide 13: troca de execução carrega DDPG + UVF ep. 60", rep.chave === "uvf60" && rep.run.robo.length > 0);
    const copia = document.querySelector("button.copiar"); copia.click(); await esperar(700);
    ok("slide 13: botão de copiar responde", /Copiado|Copie/.test(copia.textContent), copia.textContent);
    document.getElementById("btn-videos").click();
    ok("botão Vídeos abre a camada de vídeos", document.getElementById("camada-videos").classList.contains("aberta"));
    document.querySelector("#camada-videos [data-fechar]").click();
    ok("botão Fechar fecha os vídeos", !document.getElementById("camada-videos").classList.contains("aberta"));
    document.getElementById("btn-notas").click();
    ok("botão de notas abre as notas", document.getElementById("camada-notas").classList.contains("aberta"));
    document.querySelector("#camada-notas [data-fechar]").click();
    const conhecidos = new Set(["btn-anterior", "btn-proximo", "btn-tela-cheia", "btn-notas", "btn-videos", "btn-tocar", "btn-reiniciar"]);
    const semFuncao = Array.from(document.querySelectorAll("button")).filter(b =>
      !conhecidos.has(b.id) && !b.dataset.modo && !b.dataset.comando && !b.hasAttribute("data-fechar"));
    ok("todos os botões têm função testada", semFuncao.length === 0, semFuncao.map(b => b.textContent.trim()).join(", "));

    A.ir(0);
    const falhas = R.filter(r => !r.ok).length;
    const pre = document.getElementById("teste");
    pre.textContent = JSON.stringify({ total: R.length, falhas, resultados: R }, null, 1);
    document.title = falhas ? `AUTOTESTE: FALHOU (${falhas})` : `AUTOTESTE: OK (${R.length})`;
    pre.dataset.fim = "1";
  },
};
