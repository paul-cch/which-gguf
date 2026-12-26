/* Pair settings, not machines. The page and the download use this same index. */
'use strict';
const SpeedPairs = (() => {
  const page = 'https://paul-cch.github.io/which-gguf/llama-bench/results/';
  const axes = {depth:'Context depth',cpu_moe:'Experts on CPU',kv:'KV cache',gpu_layers:'GPU layers',quant:'Model file'};
  const examples = ['k199.k200','k152.k151','n4001.n4003','k032.k034','a018.a021','u042.u048'];
  const check = (ok,why='The public benchmark data is incomplete.') => { if (!ok) throw Error(why); };
  const numeric = (a,b) => a-b;
  const sortText = (a,b) => a<b ? -1 : a>b ? 1 : 0;
  const fmt = (n,places=0) => n.toLocaleString('en-US',{minimumFractionDigits:places,maximumFractionDigits:places});
  const short = n => n && n%1024===0 ? (n/1024)+'K' : fmt(n);
  const label = (k,value) => {
    switch (k) {
      case 'depth':return value===0 ? 'Empty' : short(value);
      case 'cpu_moe':return value===0 ? 'None' : fmt(value)+' layers';
      case 'gpu_layers':return value===-1 ? 'Auto' : fmt(value)+' requested';
      case 'kv':return value==='Unreported' ? 'Unreported' : value.toUpperCase();
      default:return value;
    }
  };
  const pct = (a,b) => 100*(b/a-1);
  function percent(x) {
    if (x===0) return '0%';
    if (Math.abs(x)<0.05) return '≈0%';
    return (x<0?'−':'+')+fmt(Math.abs(x),1)+'%';
  }
  function delta(x) {
    return Math.abs(x)<0.05 ? 'under 0.1% apart' : fmt(Math.abs(x),1)+'% '+(x>0?'faster':'slower');
  }
  function order(axis,a,b) {
    if (axis==='quant') return sortText(a,b);
    if (axis==='kv') {
      const kv=['f16','q8_0','q4_0'];
      check(kv.includes(a) && kv.includes(b));
      return kv.indexOf(a)-kv.indexOf(b);
    }
    return numeric(a,b);
  }
  function build(data) {
    const {sources,axes:dimensions,fields,controls}=data;
    check(new Set(fields).size===fields.length && fields.includes('run_id'));
    const rows=data.runs.map(values=>{
      check(values.length===fields.length);
      const row=Object.fromEntries(fields.map((k,i)=>[k,values[i]]));
      check(/^[a-z][a-z0-9]{3,4}$/.test(row.run_id) && Object.hasOwn(sources,row.source));
      check(row.tps>0 && Number.isFinite(row.tps) && Number.isFinite(row.sd) && row.sd>=0);
      check(row.repeats===3 && [128,256].includes(row.generation));
      return row;
    });
    check(new Set(rows.map(r=>r.run_id)).size===rows.length);
    const groups=[],pairs=new Map();
    for (const axis of dimensions) {
      const held=controls.concat(dimensions.filter(k=>k!==axis));
      const buckets=new Map();
      for (const row of rows) {
        const key=JSON.stringify(held.map(k=>row[k]));
        if (!buckets.has(key)) buckets.set(key,[]);
        buckets.get(key).push(row);
      }
      let count=0;
      for (const rows of buckets.values()) {
        if (rows.length<2) continue;
        check(new Set(rows.map(x=>x[axis])).size===rows.length);
        check(new Set(rows.map(x=>x.filename)).size===(axis==='quant'?rows.length:1));
        rows.sort((a,b)=>order(axis,a[axis],b[axis]));
        const first=rows[0],last=rows.at(-1);
        const group={axis,rows,first,model:first.model,device:first.device,id:first.run_id+'.'+last.run_id};
        groups.push(group);
        for (let i=0;i<rows.length;i++) {
          for (let j=i+1;j<rows.length;j++) {
            const a=rows[i],b=rows[j],id=a.run_id+'.'+b.run_id;
            check(!pairs.has(id));
            pairs.set(id,{group,a,b,id});
            count++;
          }
        }
      }
      check(count===data.counts[axis]);
    }
    check(examples.every(key=>pairs.has(key)));
    const get = id=>{
      if (typeof id!=='string' || id.length>11) return null;
      if (pairs.has(id)) return pairs.get(id);
      const keys=id.split('.');
      if (keys.length!==2) return null;
      const p=pairs.get(keys[1]+'.'+keys[0]);
      return p ? {group:p.group,a:p.b,b:p.a,id} : null;
    };
    return {rows,groups,pairs,sources,get};
  }
  function settings(group) {
    const {first:r,axis}=group;
    return [
      axis==='quant'?Number(r.params_b.toFixed(3))+'B reported':r.quant,
      axis!=='depth'&&(r.depth?short(r.depth)+' cached':'Empty cache'),
      axis!=='kv'&&r.kv!=='Unreported'&&label('kv',r.kv)+' KV',
      axis!=='cpu_moe'&&r.cpu_moe>0&&r.cpu_moe+' CPU expert layers',
      axis!=='gpu_layers'&&r.gpu_layers>=0&&'ngl '+r.gpu_layers,
      r.build+' · '+r.date,
    ].filter(Boolean).join(' · ');
  }
  function matrix(index) {
    const map=new Map();
    for (const p of index.pairs.values()) {
      if (p.group.axis!=='kv'||p.a.source!=='ultra') continue;
      check(p.a.kv==='f16' && p.b.kv==='q8_0');
      if (!map.has(p.a.model)) map.set(p.a.model,new Map());
      const cells=map.get(p.a.model);
      check(!cells.has(p.a.depth));
      cells.set(p.a.depth,p);
    }
    const depths=[512,4096,16384,32768,65536,131072];
    check(map.size===8);
    const rows=Array.from(map).map(([name,cells])=>{
      check(cells.size===depths.length && depths.every(n=>cells.has(n)));
      return {name,pairs:depths.map(depth=>cells.get(depth))};
    });
    return {rows,depths};
  }
  function command(r) {
    check(/^[a-zA-Z0-9][a-zA-Z0-9._-]+\.gguf$/.test(r.filename));
    check([r.gpu_layers,r.cpu_moe,r.depth,r.generation,r.repeats].every(Number.isSafeInteger));
    check(['auto','on'].includes(r.flash_attention) && ['Unreported','f16','q8_0','q4_0'].includes(r.kv));
    check([null,512,2048].includes(r.ubatch) && [null,2048].includes(r.batch));
    const pieces=['llama-bench --offline -m ./'+r.filename];
    if (r.backend==='CPU') pieces.push('--device none');
    if (r.gpu_layers!==-1) pieces.push('-ngl '+r.gpu_layers);
    if (r.cpu_moe) pieces.push('--n-cpu-moe '+r.cpu_moe);
    if (r.batch!==null) pieces.push('-b '+r.batch);
    if (r.ubatch!==null) pieces.push('-ub '+r.ubatch);
    pieces.push('-fa '+r.flash_attention);
    if (r.kv!=='Unreported') pieces.push('-ctk '+r.kv+' -ctv '+r.kv);
    pieces.push('-p 0 -n '+r.generation+' -d '+r.depth+' -r '+r.repeats+' -o json');
    return pieces.join(' ');
  }
  function link(p) {return page+'#'+p.id;}
  function credit(source) {
    return 'Data by ['+source.author+']('+source.homepage+') · [original measurements]('+source.source_url+') · [CC BY 4.0]('+source.license_url+')';
  }
  function markdown(p,source) {
    const {a,b,group:g}=p;
    const one = (key,r)=>'| '+key+' | `'+label(g.axis,r[g.axis])+'` | '+fmt(r.tps,2)+' ± '+fmt(r.sd,2)+' |';
    return ['**'+a.model+' · '+a.device+' · llama-bench tg'+a.generation+'**','',
      settings(g)+' · '+a.backend,'',
      '| Run | '+axes[g.axis]+' | Tokens/s, mean ± SD |','| --- | --- | ---: |',one('A',a),one('B',b),'',
      'B vs A '+percent(pct(a.tps,b.tps))+'. Three repetitions per setting.'+
        (a.high_spread||b.high_spread?' At least one SD exceeds 10% of its mean.':'')+
        (a.kv==='Unreported'?' KV type unreported.':''),
      '','[Matched by Which GGUF?]('+link(p)+') · '+credit(source)].join('\n');
  }
  function csv(p,source) {
    const keys=['run_id','device','model','params_b','filename','quant','depth','kv','gpu_layers','cpu_moe','generation','tps','sd','repeats','peak_vram_mib','backend','build','date','threads','flash_attention','batch','ubatch','cpu','host_ram_gib','driver','load_mode','repo','revision','input_file','record','raw_file','timings','high_spread'];
    const cell = v=>'"'+String(v??'').replaceAll('"','""')+'"';
    const peak = row=>row.peak_vram_mib===null?'':'Device total over the full setting including other activity';
    const print = (name,row)=>[name,p.group.axis,...keys.map(k=>row[k]),peak(row),source.author,source.homepage,source.source_url,source.license_url,link(p)];
    const lines=[['side','change',...keys,'peak_scope','author','homepage','source_url','license_url','pair_url'],print('A',p.a),print('B',p.b)];
    return lines.map(row=>row.map(cell).join(',')).join('\r\n')+'\r\n';
  }
  return {axes,examples,fmt,short,label,order,build,settings,pct,percent,delta,matrix,command,link,markdown,csv};
})();
if (typeof module!=='undefined') module.exports=SpeedPairs;
