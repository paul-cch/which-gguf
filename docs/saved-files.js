/* Reuse the GGUF ID snapshot. A numbered set never crosses publisher or revision. */
const SavedFiles = (() => {
  'use strict';
  const address='https://raw.githubusercontent.com/paul-cch/which-gguf/0b6476a14f5721f385510e1517ba4f2d988713d9/docs/identify/catalog.js';
  const expected='5e0c1aa5a8c1b0f35175215bf287ebc4a14a9cf21c788a1bb6f02517a2f1a4e9';
  let pending;
  async function decode(text, Index) {
    const prefix='window.ggufData="';
    if (text.length!==1855188 || !text.startsWith(prefix) || !text.endsWith('";\n')) throw Error('Wrong file catalog');
    const digest=await crypto.subtle.digest('SHA-256',new TextEncoder().encode(text));
    const hash=Array.from(new Uint8Array(digest),n=>n.toString(16).padStart(2,'0')).join('');
    if (hash!==expected) throw Error('File catalog checksum failed');
    const packed=Uint8Array.from(atob(text.slice(prefix.length,-3)),c=>c.charCodeAt(0));
    const stream=new Blob([packed]).stream().pipeThrough(new DecompressionStream('gzip'));
    const index=new Index(await new Response(stream).json());
    if (index.paths!==23926 || index.repos!==1124) throw Error('Incomplete file catalog');
    return index;
  }
  async function read() {
    // All clients request the same pinned bytes. Treat them as data, never script.
    if (window.OFFLINE_INDEX) return window.OFFLINE_FILES;
    const controller=new AbortController();
    const timer=setTimeout(()=>controller.abort(),15000);
    try {
      const r=await fetch(address,{signal:controller.signal,credentials:'omit',referrerPolicy:'no-referrer',redirect:'error'});
      if (!r.ok) throw Error('File catalog unavailable');
      return await r.text();
    } finally { clearTimeout(timer); }
  }
  function load() {
    if (!pending) pending=read().then(text=>decode(text,GGUFIndex)).catch(e=>{pending=null;throw e;});
    return pending;
  }
  // Two pinned releases use --ple with an extra table. Tests cross-check
  // every pairing and every part against the independent table-reuse catalog.
  function tables(index, row) {
    const {repo,revision}=row.target;
    if (!repo.startsWith('ISTA-DASLab/')) return [];
    const qwen=repo==='ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF' &&
      revision==='5b8788d17dd22efd7ba0b78c05ac2d02ce35a121' &&
      row.count===2 && row.parts.length===1 && row.parts[0].path.part===1;
    const deep=repo==='ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF' &&
      revision==='02631ea947c2548e52b520d72a8fe63d43804bf5' &&
      row.count===5 && row.parts.length===5;
    if (!qwen && !deep) return [];
    const model=repo.split('/')[1].replace(/-GSQ-RCO-GGUF$/,'');
    if (!row.title.startsWith(model+'-GSQ-RCO-')) return [];
    const build=row.title.slice(model.length+1);
    const options=qwen ? [
      ['Q8_0','537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e'],
      ['BF16','7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49']
    ] : [['IQ4_NL','ddac0174e07f396ddf1933e651b6e595681cadee1bb8719179ccae79fd3c214a']];
    const weights=row.parts.reduce((n,f)=>n+f.size,0);
    return options.map(([format,sha])=>{
      const file=index.files.get(sha);
      const path=file?.paths.find(p=>p.repo===repo && p.revision===revision);
      if (!path) throw Error('Missing external table');
      const id=(qwen?'qwen4':'deepseek')+'/ISTA-DASLab/'+build+(qwen?'-'+format:'');
      return {id,format,sha,path,size:file.size,total:weights+file.size};
    });
  }
  function find(index, query) {
    const hits=[];
    const seen=new Set();
    const repo=query.repo?.toLowerCase();
    for (const {sha,size,paths} of index.files.values()) for (const path of paths) {
      if (repo && path.repo.toLowerCase()!==repo) continue;
      if (query.revision && query.revision!=='main' && query.revision!==path.revision) continue;
      if (query.path && query.path!==path.name) continue;
      if (query.folder && !path.name.startsWith(query.folder+'/')) continue;
      if (query.name && query.name!==path.name.split('/').at(-1)) continue;
      const group=index.sets.get(path.key);
      if (group && seen.has(group)) continue;
      if (group) seen.add(group);
      const parts=group ? [...group.parts.values()].sort((a,b)=>a.path.part-b.path.part) : [{sha,size,path}];
      const count=group?.total ?? 1;
      const bytes=parts.length===count ? parts.reduce((n,f)=>n+f.size,0) : null;
      if (bytes!==null && !Number.isSafeInteger(bytes)) throw Error('Invalid byte count');
      const target=query.path || query.name ? path : parts[0].path;
      const row={parts,bytes,count,target,title:group?.prefix ?? path.name};
      row.tables=tables(index,row);
      hits.push(row);
    }
    const minBytes=row=>row.tables[0]?.total ?? row.bytes ?? Infinity;
    return hits.sort((a,b)=>minBytes(a)-minBytes(b) ||
      a.title.localeCompare(b.title,'en') || a.target.repo.localeCompare(b.target.repo,'en'));
  }
  // The inspector understands text models only. A complete numbered set
  // can still require a separately published vision encoder or lookup table.
  function inspect(row,input) {
    if (row.tables.length || /(?:^|\/)(?:vectors|lora)\/|(?:^|[\/_.-])(?:adapter|tokenizer|projection|ggml-vocab)(?:$|[\/_.-])|(?:^|[-_.])lora\.gguf$/i.test(row.title)) return null;
    if (row.bytes===null || /(?:^|[\\/_.-])(?:engram|n-?gram|ple)(?:$|[\\/_.-])/i.test(row.title)) return null;
    const {repo,revision,name:path}=row.target;
    const query={repo,revision,path};
    const siblings=row.parts.map(p=>({rfilename:p.path.name,size:p.size}));
    try {
      const [match]=input.manifest({id:repo,sha:revision,siblings},query);
      return match.files.length===row.count ? query : null;
    } catch { return null; }
  }
  return {decode,load,find,inspect};
})();
if (typeof module!=='undefined') module.exports=SavedFiles;
