/* Pure lookups in the pinned CPU plans. No file reads or network calls. */
const MTP = (() => {
  'use strict';
  const GiB = 2 ** 30, MiB = 2 ** 20;
  const labels = {embedded:'Built in',separate:'Separate file',unconfirmed:'No match'};
  const demo = ['ggml-org/Qwen3.5-0.8B-GGUF', 'Q8_0'];
  const windows = (data,b) => data.contexts.filter(x => x <= b.limit);
  const own = (o,k) => Object.prototype.hasOwnProperty.call(o,k);

  function choose(data,src,build,prev={}) {
    if (!src || !src.builds.includes(build)) throw Error('Unknown GGUF selection');
    const ns = windows(data,build);
    const option = build.plans.find(p => p.path === prev.option?.path) || build.plans[0] || null;
    const ctx = ns.includes(prev.ctx) ? prev.ctx : Math.min(ns.at(-1),prev.ctx || 32768);
    return {src,build,option,
      ctx:ns.includes(ctx) ? ctx : (ns.at(-1) || 0),
      kv:data.caches.includes(prev.kv) ? prev.kv : 'f16',
      limit:data.limits.includes(prev.limit) && prev.limit > 0 ? prev.limit : 2,
      ram:prev.ram ?? 16, reserve:prev.reserve ?? 3};
  }
  function parse(data,hash) {
    const p = new URLSearchParams(hash.replace(/^[?#]/,''));
    const repo = p.get('repo') || demo[0];
    const src = data.sources.find(x => x.repo === repo);
    const build = src?.builds.find(b => p.has('file') ? b.files.some(f => f.path === p.get('file')) :
      b.quant === (p.get('quant') || (p.has('repo') ? '' : demo[1])));
    if (!build || (p.has('revision') && p.get('revision') !== src.revision) ||
        (p.has('quant') && p.get('quant') !== build.quant)) return null;
    const s = choose(data,src,build);
    if (p.has('draft')) {
      const match = build.plans.find(x => x.path === p.get('draft'));
      if (!match) return null;
      s.option = match;
    }
    if (p.has('ctx') && s.option && !windows(data,build).includes(Number(p.get('ctx')))) return null;
    if (p.has('ctx') && s.option) s.ctx = Number(p.get('ctx'));
    if (data.caches.includes(p.get('kv'))) s.kv = p.get('kv');
    if (Number(p.get('max')) > 0 && data.limits.includes(Number(p.get('max')))) s.limit = Number(p.get('max'));
    for (const [k,min] of [['ram',1],['reserve',0]]) {
      const text = p.get(k);
      if (/^\d{1,4}(?:\.\d{1,2})?$/.test(text) && Number(text) >= min && Number(text) <= 8192) s[k] = Number(text);
    }
    return s;
  }
  function encode(s) {
    const p = new URLSearchParams({repo:s.src.repo,revision:s.src.revision,quant:s.build.quant});
    if (s.option) {
      if (s.option.path) p.set('draft',s.option.path);
      for (const [k,v] of Object.entries({ctx:s.ctx,kv:s.kv,max:s.limit,ram:s.ram,reserve:s.reserve})) p.set(k,v);
    }
    return p.toString();
  }
  function hubFile(text) {
    if (!/^https?:\/\//i.test(text)) return null;
    try {
      const url=new URL(text);
      if (url.origin!=='https://huggingface.co' || url.username || url.password) return false;
      const [owner,name,kind,revision,...parts]=url.pathname.slice(1).replace(/\/$/,'').split('/').map(decodeURIComponent);
      if (!owner || !name) return false;
      const repo=owner+'/'+name;
      if (!kind) return {repo};
      if (!['tree','resolve','blob'].includes(kind) || !revision) return false;
      const path=parts.join('/');
      if (kind!=='tree' && !path) return false;
      return {repo,revision,path,tree:kind==='tree'};
    } catch {return false;}
  }
  function digest(text) {
    return /^(?:sha256:)?[0-9a-f]{64}$/i.test(text) ? text.slice(-64).toLowerCase() : null;
  }
  // Only an exact draft or alias may select a draft for the command. A URL
  // must also match the publisher, revision and complete path.
  function matchingDrafts(data,raw) {
    const url=hubFile(raw);
    if (url===false || url?.tree || !(url?.path || raw)) return [];
    const hash=digest(raw);
    const result=[];
    for (const src of data.sources) {
      if (url && (src.repo!==url.repo || !['main',src.revision].includes(url.revision))) continue;
      for (const file of src.drafts) {
        const paths=[file.path,...file.aliases.split('|').filter(Boolean)];
        if (url ? paths.includes(url.path) : hash ? file.sha256===hash :
            paths.some(p=>raw===p || raw===p.split('/').at(-1))) result.push({src,file});
      }
    }
    return result;
  }
  function find(data,text='',filter='all') {
    const raw = text.trim().slice(0,512);
    const url=hubFile(raw);
    if (url===false) return [];
    const drafts=matchingDrafts(data,raw);
    const hash=digest(raw);
    const query = url ? [] : raw.toLowerCase().split(/\s+/).filter(Boolean);
    const result=[];
    for (const src of data.sources) {
      if (url && (src.repo!==url.repo || (url.revision && url.revision!=='main' && src.revision!==url.revision))) continue;
      const request=drafts.find(d=>d.src===src && d.file.status==='planned')?.file;
      if (drafts.length && !request) continue;
      const info = src.repo.toLowerCase()+' '+src.name.toLowerCase();
      const builds = src.builds.filter(b => {
        if (filter === 'planned' && !b.plans.length) return false;
        if (own(labels,filter) && filter !== b.route) return false;
        if (request) return b.plans.some(p=>p.path===request.path);
        if (hash) return b.files.some(f=>f.sha256===hash);
        if (url?.path) return b.files.some(f=>url.tree ? f.path.startsWith(url.path+'/') : f.path===url.path);
        const names = [info,b.quant,b.architecture,...b.files.map(f=>f.path)].join(' ').toLowerCase();
        return query.every(word => names.includes(word));
      });
      if (builds.length) result.push({src,builds,request});
    }
    return result;
  }

  function draft(s) {
    if (!s.option?.path) return null;
    const d = s.src.drafts.find(x => x.path === s.option.path && x.status === 'planned');
    if (!d) throw Error('Unavailable draft');
    return d;
  }
  function plan(data,s,limit=s.limit) {
    if (!s.option || !s.build.plans.includes(s.option)) return null;
    const ctxs=windows(data,s.build);
    const i=data.caches.indexOf(s.kv), j=ctxs.indexOf(s.ctx), k=data.limits.indexOf(limit);
    if (i<0 || j<0 || k<0) throw Error('Unsupported settings');
    const p=data.profiles[s.option.profile][(i*ctxs.length+j)*data.limits.length+k];
    if (!p || p.length!==5 || p.some(x => !Number.isSafeInteger(x) || x<0)) throw Error('Missing buffers');
    const [state,targetCompute,draftState,draftCompute,rollback]=p;
    const model=s.build.model;
    const head=limit ? s.option.weights : 0;
    const compute=Math.max(targetCompute,draftCompute);
    const total=model+state+head+draftState+compute;
    const left=(s.ram-s.reserve)*GiB-total;
    const disk=s.build.bytes + (limit ? draft(s)?.bytes || 0 : 0);
    return {model,head,state,draftState,targetCompute,draftCompute,compute,rollback,total,left,disk};
  }
  function delta(data,s) {
    const off=plan(data,s,0), on=plan(data,s);
    if (!off || !on) return null;
    return {off,on,weights:on.head,cache:on.state-off.state+on.draftState,
      compute:on.compute-off.compute,ram:on.total-off.total,disk:on.disk-off.disk};
  }
  function allowedPath(path) {
    return typeof path==='string' && path.endsWith('.gguf') &&
      path.split('/').every(x=>/^[A-Za-z0-9_][A-Za-z0-9_.-]*$/.test(x));
  }
  function commands(data,s,active=true) {
    if (!s.option) return null;
    const {src,build}=s;
    if (!data.sources.includes(src) || !src.builds.includes(build) || !build.plans.includes(s.option) ||
        !/^[\w][\w.-]*\/[\w][\w.-]*$/.test(src.repo) || !/^[a-f0-9]{40}$/.test(src.revision) ||
        ![1,2,4,8].includes(s.limit) || !windows(data,build).includes(s.ctx) ||
        !Number.isSafeInteger(s.ctx) || !['f16','q8_0','q4_0'].includes(s.kv)) throw Error('Invalid settings');
    const extra = active ? draft(s) : null;
    const parts = extra ? [...build.files,extra] : build.files;
    const dir = './gguf-' + src.revision.slice(0,10);
    const files = parts.map((f,i)=>{
      if (!allowedPath(f.path) || !/^[a-f0-9]{64}$/.test(f.sha256)) throw Error('Invalid pinned file');
      const path=dir+'/'+f.path;
      const link='https://huggingface.co/'+src.repo+'/blob/'+src.revision+'/'+f.path;
      return {path,link,name:f.path,sha:f.sha256,size:f.bytes,
        kind:i>=build.files.length ? 'Draft' : build.files.length===1 ? 'Model' : 'Part '+(i+1),
        download:'hf download '+src.repo+' '+f.path+' --revision '+src.revision+' --local-dir '+dir};
    });
    let args='llama-server -m '+files[0].path;
    if (extra) args+=' -md '+files.at(-1).path;
    args+=' -ngl 0 --fit off --no-repack --no-mmproj -fa on --parallel 1 -t 4 -tb 4 -b 512 -ub 128'+
      ' -c '+s.ctx+' -ctk '+s.kv+' -ctv '+s.kv+' --no-cache-prompt --cache-ram 0';
    if (active) args+=' --spec-type draft-mtp --spec-draft-n-max '+s.limit+' -ngld 0 -td 4 -tbd 4 -ctkd f16 -ctvd f16';
    return {files,run:args,download:files.map(x=>x.download).join('\n')};
  }
  function benchmark(data,s) {
    const active=commands(data,s);
    if (!active) return null;
    const main=active.files[0].path;
    const flags=s.option.path ? '--plain '+main+' --draft '+active.files.at(-1).path : '--embedded '+main;
    const totals=[0,1,2,4].map(limit=>plan(data,{...s,ctx:2048,kv:'f16'},limit).total);
    return {
      max:Math.max(...totals),
      command:'python3 gguf-mtp-bench.pyz --server /path/to/llama-server '+flags+' --quick --out first-run'
    };
  }
  return {GiB,MiB,labels,demo,windows,choose,parse,encode,find,matchingDrafts,hubFile,draft,plan,delta,commands,benchmark};
})();
if (typeof module !== 'undefined') module.exports = MTP;
