(() => {
  "use strict";
  const G = window.Glimmer;
  const $ = id => document.getElementById(id);
  const el = (tag, text, cls) => {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (cls) node.className = cls;
    return node;
  };
  const button = (text, cls) => {
    const node = el("button", text, cls);
    node.type = "button";
    return node;
  };
  const put = (id, value) => { $(id).textContent = value; };
  const message = (id, value) => { put(id, value); $(id).hidden = !value; };
  const num = n => n.toLocaleString("en-US");
  const amount = n => num(n) + " MiB";
  const colors = ["#176857", "#db7d36", "#7763a5", "#c6d1cb", "#e7ede8"];
  const presets = [...document.querySelectorAll("[data-gpu]")];
  const landing = "https://paul-cch.github.io/which-gguf/glimmer-8gb/";
  const groupName = {layers: "GPU layers", ffn: "Feed-forward", card: "Model card"};
  const entries = ["vram", "ram", "gpuFree", "ramFree", "ctx", "kv", "dev"];
  const numeric = entries.slice(0, 5);
  const defLocal = $("loaded").textContent;
  let real = null, last = null, reader = 0, returnTo = null;
  let pick = "auto";
  const cacheLabel = s => s.ctx / 1024 + "K · " + s.kv.toUpperCase();
  const reportLine = s => (real ? real.dev + " · " + real.build :
    "Software Vulkan · b13710") + " · " + cacheLabel(s);
  function input() {
    const s = {pick};
    for (const id of entries) {
      const current = $(id).value;
      s[id] = numeric.includes(id) ? (current === "" ? NaN : Number(current)) : current;
    }
    return s;
  }
  function apply(s) {
    for (const id of entries) $(id).value = String(s[id]);
    pick = s.pick;
  }
  function resetResult() {
    last = null;
    $("result").hidden = $("outputs").hidden = $("launch").hidden = $("probeBlock").hidden = true;
    put("probe", "");
    put("serve", "");
    put("download", "");
  }
  function setFocus(container) {
    const key = container.contains(document.activeElement) && document.activeElement.dataset.key;
    return () => {
      if (!key) return;
      const next = [...container.querySelectorAll("[data-key]")].find(n => n.dataset.key === key);
      if (next) next.focus({preventScroll:true});
    };
  }
  function svgBar(values, limit, reserve, total) {
    const ns = "http://www.w3.org/2000/svg";
    const scale = Math.max(total, limit + reserve);
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", "0 0 1000 20");
    svg.setAttribute("preserveAspectRatio", "none");
    svg.setAttribute("aria-hidden", "true");
    function band(at, size, tint, height=20) {
      const rect = document.createElementNS(ns, "rect");
      for (const [k,v] of Object.entries({x:1000*at/scale,y:20-height,width:1000*size/scale,height,fill:tint}))
        rect.setAttribute(k, String(v));
      svg.appendChild(rect);
    }
    band(0, scale, colors[4]);
    band(limit, reserve, colors[3]);
    let offset = 0;
    values.forEach((v,i) => { band(offset,v,colors[i]); offset += v; });
    if (total >= limit) band(limit, Math.max(total-limit, scale*.003), "#a43817", 6);
    band(Math.min(limit,scale*.996),scale*.004,"#142f2b");
    return svg;
  }
  function bar(label, total, limit, reserve, values) {
    const box = el("div", undefined, "bar");
    const header = el("div", undefined, "name");
    const reading = el("span", undefined, "numbers");
    reading.append(el("b", num(total)), " / " + amount(limit));
    header.append(el("strong",label), reading);
    const foot = el("div", undefined, "legendText");
    const over = total >= limit;
    const phrase = over ? (total === limit ? "At limit · leave 1 MiB" :
      amount(total - limit) + " over") : amount(limit - total - 1) + " left after rounding";
    const breakdown = "Weights " + num(values[0]) + " · KV " + num(values[1]) +
      " · Compute " + amount(values[2]);
    foot.append(el("span",breakdown),el("strong",phrase,over?"short":""));
    box.append(header,svgBar(values,limit,reserve,total),foot);
    return box;
  }
  function neighbor(x, list) {
    const pool = G.group(list,x.kind);
    const i = pool.findIndex(v => v.id === x.id);
    return pool[i + (x.kind === "layers" ? 1 : -1)];
  }
  function comparison(x, list, b, best) {
    if (!G.fits(x,b)) {
      if (best) return "Try " + G.label(best) + " instead. It needs " + amount(best.gpu) +
        " on the GPU and " + amount(best.host) + " in RAM.";
      if (real && list.length < 110) return "No match in this subset. Run a full scan to check all 110 placements.";
      const near = G.nearest(list,b);
      const shortfall = [];
      if (near.gpu >= b.gpu) shortfall.push(amount(near.gpu + 1 - b.gpu) + " more VRAM");
      if (near.host >= b.host) shortfall.push(amount(near.host + 1 - b.host) + " more RAM");
      return "No placement fits. The nearest, " + G.label(near) + ", needs " + shortfall.join(" and ") + ".";
    }
    const next = neighbor(x,list);
    if (next && next.gpu >= b.gpu) return G.label(next) + " would need " + amount(next.gpu) +
      " of VRAM. " + (next.gpu === b.gpu ? "That leaves no rounding margin." :
      "That’s " + amount(next.gpu - b.gpu) + " over the budget.");
    if (best && best.id !== x.id && best.gw > x.gw) return G.label(best) + " would put " +
      amount(best.gw-x.gw) + " more weights on the GPU and stay inside both budgets.";
    return "This plan leaves " + amount(x.hw) + " of model weights in RAM. The GPU also needs room for the cache and computation.";
  }
  function description(x,s,b) {
    let line = "";
    if (x.kind === "layers") line = x.n === "all" ? "Request all layers." :
      x.n === "0" ? "Keep model weights in system RAM." :
      "Request " + x.n + (x.n === "1" ? " layer, including the output." : " layers, including the output.");
    if (x.kind === "ffn") line = x.n === "0" ? "Request all layers with no CPU feed-forward override." :
      "Keep the first " + x.n + (x.n === "1" ? " block’s" : " blocks’") + " feed-forward weights in RAM.";
    if (x.kind === "card") line = "Keep the embedding" + (x.n === "8" ? "" :
      " and feed-forward weights for blocks " + (x.n === "4" ? "12–35" : "20–29")) + " in RAM.";
    return line + " " + amount(x.gw) + " of weights on the GPU.";
  }
  function showResult(s, list, x, b, best) {
    const ok = G.fits(x,b);
    $("result").dataset.fit = String(ok);
    put("status", ok ? "Within budget" : "Over budget");
    put("backend",reportLine(s));
    put("answer",(ok ? "Try " : "Closest plan · ") + G.label(x));
    if (!ok && s.pick !== "auto") put("answer", G.label(x) + " exceeds the limit");
    put("why",description(x,s,b));
    $("bars").replaceChildren(
      bar("GPU memory",x.gpu,b.gpu,s.gpuFree,[x.gw,x.gc,x.gs]),
      bar("System RAM",x.host,b.host,s.ramFree,[x.hw,x.hc,x.hs]));
    put("line",comparison(x,list,b,best));
    put("scope",real ? "Local report · " + list.length +
      " placements. These are text buffer estimates. Check actual free memory before loading the file." :
      "Text only, planned on a CPU with software Vulkan. Your GPU can place tensors differently. Allow for runtime overhead.");
    $("share").hidden = !!real;
    $("jump").href = real && ok ? "#launch" : "#local";
    put("jump",real && ok ? "Server command ↓" : real ? "Local report ↓" : "Check on my GPU ↓");
  }
  function use(id) {
    pick = id;
    render();
  }
  function alternatives(s,list,x,b) {
    const area = $("alternatives");
    const focus = setFocus(area);
    area.replaceChildren();
    for (const kind of ["layers","ffn","card"]) {
      const pool = G.group(list,kind);
      if (!pool.length) continue;
      const cardGB = s.vram <= 4 ? 4 : s.vram <= 6 ? 6 : 8;
      const candidate = x.kind === kind ? x :
        (kind === "card" && pool.find(z=>z.id === "card:"+cardGB)) ||
        G.choose(pool,b,kind).first || G.nearest(pool,b);
      const btn = button(undefined, "option");
      btn.dataset.key = kind;
      btn.setAttribute("aria-pressed", String(x.id === candidate.id));
      const ok = G.fits(candidate,b);
      btn.append(el("strong",groupName[kind]),el("code",G.label(candidate)),
        el("span",amount(candidate.gpu) + " GPU · " + amount(candidate.host) + " RAM"),
        el("span",ok ? "Fits" : "Over budget",ok ? "verdict" : "verdict over"));
      btn.addEventListener("click",()=>use(candidate.id));
      area.appendChild(btn);
    }
    focus();
    $("auto").disabled = pick === "auto";
    const select = $("pick");
    select.replaceChildren(new Option("Automatic", "auto"));
    for (const option of list) {
      const title = G.label(option) + " · " + num(option.gpu) + " GPU / " +
        num(option.host) + " RAM" + (G.fits(option,b) ? "" : " · over");
      select.add(new Option(title,option.id));
    }
    select.value = pick;
    const ffn = G.choose(list,b,"ffn"), layers = G.choose(list,b,"layers");
    put("detail","Inside both budgets · " + layers.count + " of " + layers.total +
      " layer settings and " + ffn.count + " of " + ffn.total + " feed-forward settings. " +
      "MiB throughout. Totals can differ from the sum of the displayed parts.");
    put("explain", (pick === "auto" ? "Auto puts as much of the model on the GPU as the budgets allow. If two plans tie, it favors the one using less RAM. " :
      "You selected a placement. Choose automatic to recalculate it. ") +
      "We adapted the model card rules for b13710. More GPU weights don’t guarantee higher speed.");
  }
  function matrix(s,x,b) {
    $("matrix").hidden = Boolean(real);
    const area = $("cells"), focus = setFocus(area);
    area.replaceChildren();
    if (real) return;
    put("matrixIntro", "Keep " + G.label(x) + " and change the context or cache. These are software Vulkan plans.");
    area.appendChild(el("strong","Ctx"));
    for (const kv of G.caches) area.appendChild(el("strong",kv.toUpperCase()));
    for (const ctx of G.contexts) {
      area.appendChild(el("strong",ctx/1024 + "K"));
      for (const kv of G.caches) {
        const y=G.example({ctx,kv}).find(item=>item.id===x.id);
        const ok = G.fits(y,b);
        const btn = button(ok ? "Fits" : "Over",ok ? "cell" : "cell miss");
        btn.dataset.key = ctx + kv;
        btn.setAttribute("aria-pressed", String(ctx === s.ctx && kv === s.kv));
        const values = el("small");
        values.append(el("span",num(y.gpu)),el("i"," / "),el("span",num(y.host)));
        btn.append(values, el("span",cacheLabel({ctx,kv}) + " · GPU then RAM, in MiB", "sr-only"));
        btn.addEventListener("click",()=>{
          $("ctx").value=String(ctx);
          $("kv").value=kv;
          use(x.id);
        });
        area.appendChild(btn);
      }
    }
    focus();
  }
  function commands(s,x,b,deviceValid) {
    $("probeBlock").hidden = !deviceValid;
    message("probeError", deviceValid ? "" : "Use the exact device name, such as CUDA0 or Vulkan0.");
    put("probe", deviceValid ? G.probe(s) : "");
    $("launch").hidden = !deviceValid;
    const ok = deviceValid && G.fits(x,b);
    $("launchBody").hidden = !ok;
    put("launchNote",!ok ? "Choose a plan that fits both limits first." :
      (real ? "Your local estimate fits both budgets." :
      "This plan fits the software example. Check " + s.dev + " locally before downloading.") +
      " For " + cacheLabel(s) + " and " + G.label(x) + ", download the 8.05 GB text file and start llama-server.");
    put("download",ok ? "hf download " + G.data.repo + " " + G.data.name + " --revision " +
      G.data.revision + " --local-dir ." : "");
    put("serve",ok ? G.launch(s,x.id) : "");
  }
  function render() {
    for (const id of ["invalid","probeError","probeStatus","shareStatus","downloadStatus","serveStatus"])
      message(id,"");
    $("manual").hidden = true;
    const s = input();
    for (const btn of presets) btn.setAttribute("aria-pressed",String(s.vram === Number(btn.dataset.gpu)));
    for (const id of ["ctx","kv","dev"]) $(id).disabled = !!real;
    $("clear").hidden = $("review").hidden = !real;
    put("cacheNote", real ? "This report covers one context and cache. Switch back to the example to try others." :
      s.kv === "f16" ? "F16 keeps more precision. Try Q8 or Q4 if this plan runs out of room." :
      "A smaller cache saves memory and can change answers. Try F16 if you have room.");
    const deviceValid = G.deviceOK(s.dev);
    if (!deviceValid) s.dev = G.defaults.dev;
    let choice, list;
    try {
      G.settings(s);
      list = real ? real.rows : G.example(s);
      choice = G.select(list,s);
    } catch (e) {
      resetResult();
      message("invalid",e.message);
      return;
    }
    const {b,current:x,best} = choice;
    $("result").hidden = $("outputs").hidden = false;
    showResult(s,list,x,b,best);
    $("share").disabled = !deviceValid;
    alternatives(s,list,x,b);
    matrix(s,x,b);
    commands(s,x,b,deviceValid);
    last = {s,list,x,b,build:real ? real.build : G.data.build,isLocal:!!real};
  }
  function restore(fresh) {
    ++reader;
    real=null;
    $("report").value="";
    put("loaded",defLocal);
    message("fileError","");
    apply(fresh || returnTo || G.defaults);
    returnTo=null;
    render();
  }
  function start() {
    message("notice","");
    let s = G.defaults;
    try { s = G.fromHash(location.hash); }
    catch (e) { message("notice",e.message+" Showing the 4 GiB example."); }
    restore(s);
  }
  function save(blob,name) {
    const link=el("a");
    const url=URL.createObjectURL(blob);
    link.download=name;
    link.href=url;
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(()=>URL.revokeObjectURL(url),20000);
  }
  function csv() {
    if (!last) return;
    const {s,list,build,isLocal}=last;
    const text=G.table(list,{...s,dev:isLocal ? s.dev : G.data.device},build);
    save(new Blob([text],{type:"text/csv;charset=utf-8"}),
      "glimmer-" + (isLocal?"local":"software-vulkan") + "-" + s.ctx + "-" + s.kv + ".csv");
  }
  function picture(state) {
    const {x,s,b,list,build,isLocal}=state;
    const c=el("canvas");
    c.width=1200; c.height=630;
    const ctx=c.getContext("2d");
    const ink="#142f2b", green="#0a6553", dim="#4d635e", low="#963e1f";
    function block(a,y,w,h,tint) {
      ctx.fillStyle=tint;
      ctx.fillRect(a,y,w,h);
    }
    function text(t,a,y,sz,weight=550,color=ink,mono=false,align="left",max=1090) {
      ctx.fillStyle=color;
      ctx.font=weight+" "+sz+"px "+(mono?"Plex, monospace":"Inter, sans-serif");
      ctx.textAlign=align;
      ctx.fillText(t,a,y,max);
    }
    const ok=G.fits(x,b);
    block(0,0,1200,630,"#f7f9f4");
    block(0,0,1200,12,ok?green:low);
    text("WHICH GGUF?   /   MUSE GLIMMER 1.5 30B   /   8.05 GB",54,63,23,500,green,true);
    text(s.vram + " GiB GPU · " + s.ram + " GiB RAM",1146,63,23,500,ink,false,"right",395);
    text(G.label(x),54,140,58,620,ink,true,"left",710);
    text(ok?"Within budget":"Over budget",1146,135,36,630,ok?green:low,false,"right",360);
    text((isLocal ? "Local "+s.dev : "Software Vulkan") + "   ·   "+build+"   ·   "+cacheLabel(s)+"   ·   Text only",54,190,25,520,dim);
    const line=(y,name,values,total,budget,reserve)=>{
      text(name,54,y,27,640);
      text(amount(reserve)+" reserved",272,y,24,500,dim);
      text(num(total)+" / "+amount(budget),1146,y,29,500,total>=budget?low:ink,true,"right");
      const factor=1092/Math.max(budget+reserve,total);
      block(54,y+17,1092,36,colors[4]);
      block(54+budget*factor,y+17,reserve*factor,36,colors[3]);
      let start=54;
      values.forEach((v,i)=>{block(start,y+17,v*factor,36,colors[i]);start+=v*factor;});
      block(Math.min(1142,54+budget*factor),y+13,4,44,ink);
    };
    line(257,"GPU memory",[x.gw,x.gc,x.gs],x.gpu,b.gpu,s.gpuFree);
    line(370,"System RAM",[x.hw,x.hc,x.hs],x.host,b.host,s.ramFree);
    ["Weights","KV cache","Compute","Reserved"].forEach((lab,i)=>{
      block(54+231*i,457,17,17,colors[i]);
      text(lab,81+231*i,474,23,500,dim);
    });
    text(comparison(x,list,b,state.best),54,531,26,550,ink);
    text("llama.cpp allocation estimate. Check your own GPU before downloading.",54,583,22,500,dim);
    text("Which GGUF?",1146,583,22,630,green,false,"right",218);
    return c;
  }
  async function png() {
    if (!last) return;
    const state=last;
    try {
      await document.fonts.ready;
      if (last!==state) return;
      const image=picture({...state,best:G.select(state.list,state.s).best});
      image.toBlob(blob=>{
        if (state!==last) return;
        if (!blob) return message("shareStatus","Couldn’t create the PNG.");
        save(blob,state.isLocal?"glimmer-local.png":"glimmer-software-vulkan.png");
        message("shareStatus","PNG ready.");
      },"image/png");
    } catch { message("shareStatus","Couldn’t create the PNG in this browser."); }
  }
  async function copy(id) {
    if (!last) return;
    const state=last;
    const share=id==="share";
    if (share && state.isLocal) return;
    const value=share ? landing+G.hash(state.s) : $(id).textContent;
    if (!value) return;
    try {
      await navigator.clipboard.writeText(value);
      if (last===state) message(id+"Status",share?"Link copied.":"Copied.");
    } catch {
      if (last!==state) return;
      if (share) {
        $("manual").hidden=false;
        $("address").value=value;
        $("address").focus();
        $("address").select();
      } else {
        const range=document.createRange();
        range.selectNodeContents($(id));
        const selection=window.getSelection();
        selection.removeAllRanges();
        selection.addRange(range);
      }
      message(id+"Status","Selected for manual copying.");
    }
  }
  async function loadFile() {
    const file=$("report").files[0];
    if (!file) return;
    const token=++reader;
    const before=returnTo || last?.s || G.defaults;
    message("fileError","");
    put("loaded","Checking the report locally…");
    try {
      if (file.size>128*1024 || !file.size) throw Error("Choose a nonempty glimmer-fit JSON file under 128 KiB.");
      const next=G.local(JSON.parse(await file.text()));
      if (reader!==token) return;
      const current=last?.s || before;
      returnTo=before;
      real=next;
      apply({...current,dev:real.dev,kv:real.kv,ctx:real.ctx,pick:"auto"});
      put("loaded","Local report · " + real.dev + " · " + real.build + " · " + real.rows.length+
        (real.rows.length<110?" of 110 placements. Automatic selection only considers these rows.":" placements.") +
        " Your report stays in this tab.");
      render();
    } catch (err) {
      if (reader!==token) return;
      restore(before);
      message("fileError",(err instanceof SyntaxError ? "Invalid JSON." : err.message) +
        " Showing the software example.");
    }
  }
  for (const btn of presets) btn.addEventListener("click",()=>{
    $("vram").value=btn.dataset.gpu;
    use("auto");
  });
  for (const id of entries) $(id).addEventListener($(id).tagName==="INPUT"?"input":"change",render);
  $("pick").addEventListener("change",()=>use($("pick").value));
  $("auto").addEventListener("click",()=>use("auto"));
  $("reset").addEventListener("click",()=>{ message("notice",""); restore(G.defaults); });
  $("report").addEventListener("change",loadFile);
  $("clear").addEventListener("click",()=>restore());
  $("share").addEventListener("click",()=>copy("share"));
  $("csv").addEventListener("click",csv);
  $("png").addEventListener("click",png);
  for (const btn of document.querySelectorAll("[data-copy]"))
    btn.addEventListener("click",()=>copy(btn.dataset.copy));
  window.addEventListener("hashchange",()=>{ if (location.hash.includes("=")) start(); });
  start();
})();
