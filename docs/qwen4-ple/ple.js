/* global PleData */
"use strict";

const Ple = (() => {
  const HOME = "https://paul-cch.github.io/which-gguf/qwen4-ple/";
  const FIT = "https://github.com/paul-cch/which-gguf/releases/download/qwen4-ple-fit-v1.0.0/ple-fit.pyz";
  const publishers = {IQ4_NL:"Unsloth", "Q2_0-opt":"Qmint", PTQ1_0:"Which GGUF?", Q1_0:"Qmint"};
  const defaults = {device:"MTL0",ctx:16384,kv:"q8_0",mode:"auto",budget:"",table:"Q1_0",weights:false};
  const isContext = n => [2048,8192,16384,32768,65536,131072,262144].includes(n);
  const number = value => value.toLocaleString("en-US");
  const gib = bytes => (bytes / (2 ** 30)).toFixed(2);
  const decimal = mib => (mib / 1024).toFixed(2);
  const choices = {
    device:["cpu","MTL0","Vulkan0"],kv:["q8_0","q4_0","f16"],
    mode:["auto","on","off","moe","host"],table:Object.keys(publishers)
  };
  const labels = {MTL0:"Metal",Vulkan0:"Vulkan",cpu:"CPU"};
  const modes = {moe:"--cpu-moe",host:"--no-kv-offload",on:"--lazy-mode on",off:"--lazy-mode off",auto:""};
  const isBudget = value => value === "" ||
    (typeof value === "string" && /^\d{1,4}(?:\.\d{1,6})?$/.test(value) && +value >= .01 && +value <= 4096);

  function parse(hash) {
    const params = new URLSearchParams(hash.replace(/^#/,""));
    const options = {...defaults};
    for (const [k,values] of Object.entries(choices)) {
      if (values.includes(params.get(k))) options[k] = params.get(k);
    }
    const ctx = Number(params.get("ctx"));
    if (isContext(ctx)) options.ctx = ctx;
    if (isBudget(params.get("budget"))) options.budget = params.get("budget");
    options.weights = params.get("weights")==="1";
    return options;
  }

  function link(state) {
    const params = new URLSearchParams();
    for (const k of ["device","ctx","kv","mode","budget","table"]) {
      if (state[k] !== "") params.set(k,String(state[k]));
    }
    if (state.weights) params.set("weights","1");
    return HOME + "#" + params.toString();
  }

  function select(data, state) {
    const {device,ctx,kv,mode} = state;
    const match = data.plans.find(([d,n,k,m]) => device===d && ctx===n && kv===k && mode===m);
    if (!match) return {status:"unmeasured",rows:[]};
    if (!match[4][0]) return {status:"refused",rows:[]};
    const rows = match[4].map((sizes,i) => {
      const table = data.tables[i], file = data.files.tables[table];
      const disk = data.files.first.bytes + file.bytes;
      const host = sizes[0] + sizes[1] + sizes[2];
      const gpu = sizes.length===6 ? sizes[3] + sizes[4] + sizes[5] : 0;
      const compare = device==="Vulkan0" ? host : host + gpu;
      return {table,disk,host,gpu,compare,sizes};
    });
    return {status:"ok",rows};
  }

  function commands(data,state) {
    const {device,ctx,kv,mode,table} = state;
    if (!isContext(ctx) || Object.entries(choices).some(([k,v])=>!v.includes(state[k]))) {
      throw new Error("Unrecognized setting");
    }
    if (device==="cpu" && ["moe","host"].includes(mode)) return null;
    const extra = modes[mode] ? " " + modes[mode] : "";
    const check = "python3 ple-fit.pyz --device "+device+" --context "+ctx+" --kv "+kv+extra.replace("--lazy-mode","--lazy");
    const first = data.files.first, ple = data.files.tables[table];
    const valid = f => /^[a-zA-Z0-9._-]+\/[a-zA-Z0-9._-]+$/.test(f.repo) &&
      /^[a-zA-Z0-9._-]+\/[a-zA-Z0-9._-]+$/.test(f.path) && !f.path.includes("..") &&
      /^[0-9a-f]{40}$/.test(f.revision);
    if (!valid(first)||!valid(ple)) throw new Error("Unknown file path");
    const fetchCmd = f => "hf download "+f.repo+" "+f.path+" \\\n  --revision "+f.revision+" --local-dir ./qwen4";
    const place = device==="cpu" ? "--device none -ngl 0" : "--device "+device+" -ngl all";
    const fit = 'llama-fit-params -m "$FIRST" --ple "$TABLE" --offline --fit-print on --fit off \\\n  '+
      place+" --no-repack -fa on -b 512 -ub 128 -t 4 -tb 4 \\\n  -c "+ctx+" -ctk "+kv+" -ctv "+kv+extra;
    const files = [fetchCmd(first),fetchCmd(ple),"FIRST=./qwen4/"+first.path,"TABLE=./qwen4/"+ple.path,fit].join(" &&\n");
    return {check,files,fit};
  }

  function description(rows, state, invalid) {
    const {device,mode,budget} = state;
    const first = rows[0], last = rows[3];
    let detail = "Q1_0 saves "+gib(first.disk-last.disk)+" GiB on disk and "+
      number(first.host-last.host)+" MiB in the host estimate versus IQ4_NL.";
    if (device!=="cpu") {
      detail+=" "+labels[device]+" weights stay at "+number(first.sizes[3])+" MiB.";
    }
    if (mode==="moe") {
      detail+=" The CPU now holds the routed experts.";
    } else if (mode==="host") {
      detail+=" The CPU now holds the cache.";
    } else if (["on","off"].includes(mode)) {
      detail+=" Changing lazy mode left the weight estimates unchanged.";
    }
    if (invalid) return "Enter 0.01 to 4,096 GiB or clear the budget. "+detail;
    if (budget) {
      const fits = rows.filter(r=>r.compare<=+budget*1024);
      const note = fits.length===4 ? "All four estimates are within budget." :
        fits.length===0 ? "All four estimates exceed your budget." :
        "Within budget · "+fits.map(r=>r.table).join(" and ")+".";
      detail=note+" "+detail;
    }
    return detail;
  }

  function attach(data) {
    const get = id=>document.getElementById(id);
    const el = (tag,text,cl) => {
      const item = document.createElement(tag);
      if (text!==undefined) item.textContent=text;
      if (cl) item.className=cl;
      return item;
    };
    const anchor=(url,label)=>{
      const a=el("a",label);
      a.href=url;
      return a;
    };
    const source=(file,label)=>anchor("https://huggingface.co/"+file.repo+"/blob/"+file.revision+"/"+file.path,label);
    const ids=["device","ctx","kv","mode","budget","table"];
    let weights = false, current, version=0;
    async function copy(value, target) {
      const token=++version;
      target.replaceChildren();
      try {
        await navigator.clipboard.writeText(value);
        if (token===version) target.textContent="Copied";
      } catch {
        if (token!==version) return;
        const field=el("textarea");
        field.readOnly=true;
        field.value=value;
        field.setAttribute("aria-label","Text to copy");
        target.append("Select and copy",field);
        field.select();
      }
    }
    function renderChart(rows,s,invalid) {
      const gpu=s.device!=="cpu", unified=s.device==="MTL0";
      const backend=labels[s.device];
      const title=unified ? "Unified memory" : gpu ? "Vulkan and host memory" : "CPU memory";
      get("chartTitle").textContent=title+" · "+number(s.ctx)+" tokens";
      get("amount").textContent=unified?"Unified":"Host";
      const limit=invalid || !s.budget ? 0 : +s.budget*1024;
      const max=Math.max(...rows.map(r=>r.host+r.gpu));
      const key=get("keys");
      key.replaceChildren();
      if (gpu) key.append(el("span",backend,"device"));
      key.append(el("span","Host","host"));
      for (const row of rows) {
        const {table,host,gpu:device,compare}=row;
        const line=el("div",undefined,"hgrid memory");
        const name=el("div",undefined,"file");
        name.append(el("b",table),el("small",publishers[table]));
        const storage=el("div",gib(row.disk)+" GiB","disk");
        const label=el("div",undefined,"amount");
        label.append(el("b",decimal(compare)+" GiB"));
        if(limit) {
          const left=limit-compare;
          const magnitude=Math.abs(left);
          const size=Number.isInteger(magnitude)?number(magnitude):magnitude<.01?"<0.01":magnitude.toFixed(2);
          label.append(el("small",size+" MiB "+(left<0?"over":"left"),left<0?"over":"within"));
        }
        const graph=el("div",undefined,"graph");
        const track=el("div",undefined,"track");
        track.setAttribute("aria-hidden","true");
        for (const [value,name] of [[device,"device"],[host,"host"]]) {
          if (!value) continue;
          const seg=el("i",undefined,name);
          seg.style.width=(100*value/max)+"%";
          track.append(seg);
        }
        const text=(gpu ? number(device)+" MiB "+backend+" + ":"")+number(host)+" MiB host";
        graph.append(track,el("small",text));
        line.append(name,storage,graph,label);
        get("bars").append(line);
      }
      get("insight").textContent=description(rows,s,invalid);
      const breakdown=el("table");
      const heading=el("tr");
      for (const name of ["Table","Location","Weights","Context","Compute"]) heading.append(el("th",name));
      const head=el("thead"), body=el("tbody");
      head.append(heading);
      breakdown.append(head,body);
      for(const row of rows) {
        for(const [index,name] of (gpu?["Host",backend]:["Host"]).entries()) {
          const tr=el("tr");
          tr.append(el("th",row.table),el("td",name));
          for (const n of row.sizes.slice(index*3,index*3+3)) tr.append(el("td",number(n)));
          body.append(tr);
        }
      }
      get("raw").append(breakdown);
    }

    function controls(s,refused,available) {
      const cmds=commands(data,s);
      get("check").hidden=!cmds;
      if (!cmds) return;
      const real=weights && !refused;
      get("choose").hidden=!real;
      get("local").setAttribute("aria-pressed",String(!real));
      get("files").setAttribute("aria-pressed",String(real));
      get("files").disabled=refused;
      const info=get("instruction"), links=get("provenance");
      links.replaceChildren();
      if (real) {
        const f=data.files.first, t=data.files.tables[s.table];
        info.textContent="The first two commands use the Hugging Face CLI to download "+gib(f.bytes+t.bytes)+" GiB in total. Skip either download if you have the file and adjust FIRST or TABLE. The last command prints the plan.";
        if (!available) info.append(" We haven’t checked this combination.");
        links.append(source(f,"First file · "+gib(f.bytes)+" GiB"), " · ", source(t,s.table+" · "+gib(t.bytes)+" GiB")," · ", anchor("https://huggingface.co/docs/huggingface_hub/guides/cli","Install hf"));
        get("command").textContent=cmds.files;
      } else {
        info.replaceChildren("Save ",anchor(FIT,"ple-fit.pyz")," (13.5 KiB) and run this in the same folder. It compares all four tables with your local llama-fit-params. No weights needed.");
        if(refused) info.append(" This setting failed on our software driver.");
        links.append("Python 3.10+ · Linux or macOS · Sparse files · ",anchor("https://github.com/ggml-org/llama.cpp/releases","Get llama.cpp"));
        get("command").textContent=cmds.check;
      }
      links.append(el("p","For a different GPU, use the device ID from llama-fit-params --list-devices. CUDA is untested here."));
    }
    function render() {
      ++version;
      const s=Object.fromEntries(ids.map(id=>[id,get(id).value]));
      s.weights=weights;
      s.ctx=Number(s.ctx);
      current=s;
      const {rows,status}=select(data,s);
      const invalid=!isBudget(s.budget)||get("budget").validity.badInput;
      const available=status==="ok",refused=status==="refused";
      for (const id of ["bars","raw","saved","copied","invalid","keys"]) get(id).replaceChildren();
      get("budget").setAttribute("aria-invalid",String(invalid));
      get("budgetLabel").textContent=s.device==="Vulkan0"?"Host budget · GiB":"Available GiB";
      get("share").disabled=invalid;
      get("plot").hidden=get("breakdown").hidden=!available;
      get("invalid").hidden=available;
      get("insight").dataset.warn=String(invalid||!available);
      if (available) {
        renderChart(rows,s,invalid);
      } else {
        get("chartTitle").textContent=refused?"Cache placement failed":"No estimate for these settings";
        const box=get("invalid");
        const offer=(title,change)=>{
          const btn=el("button",title,"outline");
          btn.type="button";
          btn.addEventListener("click",()=>restore({...s,...change}));
          box.append(btn);
        };
        if (refused) {
          get("insight").textContent="Mesa’s software Vulkan driver rejected SET_ROWS for the key cache on all four tables. Moving the cache to the host or switching to Q4_0 returned estimates.";
          offer("Put cache on CPU",{mode:"host"});
          offer("Try Q4_0",{kv:"q4_0"});
        } else {
          get("insight").textContent=({
            host:"We checked host cache placement on software Vulkan at 16K Q8_0 and at 256K with all three cache types.",
            moe:"We checked CPU experts on Metal and software Vulkan at 16K and 32K with Q8_0.",
            on:"We checked forced lazy reads on every backend at 16K with Q8_0.",
            off:"We checked disabled lazy reads on every backend at 16K with Q8_0."
          })[s.mode];
          offer("Use default placement",{mode:"auto"});
          if (s.mode==="host") offer("Vulkan · 256K",{device:"Vulkan0",ctx:262144});
          if (s.mode==="moe" && s.device==="cpu") offer("Metal · 16K Q8_0",{device:"MTL0",ctx:16384,kv:"q8_0"});
          if (s.mode!=="host" && (s.mode!=="moe"||s.device!=="cpu")) offer("Use 16K Q8_0",{ctx:16384,kv:"q8_0"});
        }
      }
      const explain = {
        MTL0:"Metal and host allocations share one memory pool.",
        cpu:"These estimates cover the Linux CPU backend.",
        Vulkan0:"Mesa software driver. The right column and budget apply only to the host. This is a placement test on a CPU."
      };
      get("testHint").textContent="llama.cpp b"+data.builds[s.device]+" · "+explain[s.device]+" Leave room for your OS, runtime and apps. These estimates can differ from peak RAM.";
      get("summary").textContent=get("chartTitle").textContent+". "+get("insight").textContent;
      controls(s,refused,available);
    }
    function restore(s) {
      for (const id of ids) get(id).value=String(s[id]);
      weights=s.weights;
      render();
    }
    for (const id of ids) get(id).addEventListener(id==="budget"?"input":"change",render);
    get("local").addEventListener("click",()=>{weights=false;render();});
    get("files").addEventListener("click",()=>{weights=true;render();});
    get("reset").addEventListener("click",()=>restore(defaults));
    get("copy").addEventListener("click",()=>copy(get("command").textContent,get("copied")));
    get("share").addEventListener("click",()=>copy(link(current),get("saved")));
    get("csv").addEventListener("click",()=>{
      const a=anchor(URL.createObjectURL(new Blob([data.csv],{type:"text/csv;charset=utf-8"})),"");
      a.download="qwen4-ple-plans.csv";
      document.body.append(a);
      a.click();
      a.remove();
      setTimeout(()=>URL.revokeObjectURL(a.href),30000);
    });
    window.addEventListener("hashchange",()=>restore(parse(location.hash)));
    restore(parse(location.hash));
    get("calculator").hidden=false;
  }
  return {parse,select,commands,link,description,attach,isBudget,defaults};
})();
if (typeof module !== "undefined") module.exports=Ple;
if (typeof document !== "undefined") Ple.attach(PleData);
