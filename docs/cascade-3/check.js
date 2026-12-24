/* Browser and Node share the file matching, size comparison and context logic. */
'use strict';
const Cascade = (() => {
  const flag = '--override-kv tokenizer.ggml.add_bos_token=bool:false';
  const gib = 2 ** 30, limit = 8 * 2 ** 20;
  const initial = {a:'6e210ddf2e79', b:'82900b52e767', ctx:32768, k:'f16', v:'f16', ram:48, reserve:3};
  const template = '4b82ee810198cef6707e07968e8c892b6083a65928246d6e8bf7d487134809ba';
  const label = file => file.label.replace(/^(?:(?:nvidia|Patriot)-Nemotron-(?:Labs-)?Cascade-3-)?30B-A3B[.-]/i,'');
  const owner = file => file.repo.split('/')[0];
  const title = file => owner(file) + ' · ' + label(file);
  const url = file => 'https://huggingface.co/' + file.repo + '/blob/' + file.revision + '/' + file.path;
  const gb = n => (n/1e9).toFixed(2) + ' GB';
  const binary = n => (n/gib).toFixed(2) + ' GiB';
  const examples = {
    original:[initial.a, initial.b], small:['5cbf353d79c5','03a38c83897f'],
    padded:['6ad8fb100b4a','b969cd552d21'], pruned:['03a38c83897f','8a1cc9ae3bc9']
  };
  function choose(state,side,id) {
    const other=side==='a'?'b':'a';
    if (id===state[other]) state[other]=state[side];
    state[side]=id;
  }
  function params(state) {
    const values=new URLSearchParams();
    for (const key of Object.keys(initial)) values.set(key,state[key]);
    return '?'+values.toString();
  }
  function valid(ram,reserve) {
    const number=(n,min)=>/^\d{1,4}(?:\.\d{1,2})?$/.test(n) && +n>=min && +n<=2048;
    return number(ram,1) && number(reserve,0) && +reserve<+ram;
  }
  function settings(data,query) {
    const p = new URLSearchParams(query), state = {...initial};
    for (const key of ['a','b']) {
      if (key==='b' && p.get('a')===p.get('b')) continue;
      if (data.files.some(f=>f.id===p.get(key))) choose(state,key,p.get(key));
    }
    for (const key of ['k','v']) if (data.formats.includes(p.get(key))) state[key]=p.get(key);
    if (data.contexts.includes(Number(p.get('ctx')))) state.ctx=Number(p.get('ctx'));
    const ram=p.get('ram')??state.ram, reserve=p.get('reserve')??state.reserve;
    if (valid(ram,reserve)) Object.assign(state,{ram:+ram,reserve:+reserve});
    return state;
  }
  function plan(data,file,state) {
    const f=data.formats, c=data.contexts;
    if (!f.includes(state.k) || !f.includes(state.v) || !c.includes(state.ctx)) throw Error('Invalid settings.');
    const index=(f.indexOf(state.k)*f.length+f.indexOf(state.v))*c.length+c.indexOf(state.ctx);
    const [context,compute]=data.profiles[file.profile][index];
    const total=file.weights+context+compute, budget=(state.ram-state.reserve)*gib;
    return {weights:file.weights,context,compute,total,budget,free:budget-total,fits:budget>=total};
  }
  function command(data,file,state) {
    if (!plan(data,file,state).fits) return null;
    return 'llama-server -m "$MODEL" --offline --jinja ' + flag +
      ' -ngl 0 --no-repack --fit off -np 1 -fa on -t 4 -tb 4 -b 512 -ub 128' +
      ' --cache-ram 0 --ctx-checkpoints 0' +
      ' -c ' + state.ctx + ' -ctk ' + state.k + ' -ctv ' + state.v;
  }
  function layout(data,file) {
    const all=new Map(), types=new Map();
    let expert=0;
    for (const id of file.tensors) {
      const [name,type,bytes,...shape]=data.tensors[id];
      all.set(name,{id,type,bytes,shape:shape.join(' × ')});
      if (name.endsWith('_exps.weight')) {
        expert+=bytes;
        types.set(type,(types.get(type)||0)+1);
      }
    }
    return {all,expert,types};
  }
  function difference(data,a,b) {
    const left=layout(data,a), right=layout(data,b), rows=[];
    let same=0, formats=0, shapes=0, oneSide=0;
    const names=new Set([...left.all.keys(),...right.all.keys()]);
    for (const name of names) {
      const x=left.all.get(name), y=right.all.get(name);
      if (x && y && x.id===y.id) {same++;continue;}
      let kind;
      if (!x || !y) {oneSide++;kind=x?'A only':'B only';}
      else if (x.shape!==y.shape) {shapes++;kind='Shape';}
      else {formats++;kind='Format';}
      rows.push({name,x,y,kind,delta:(y?.bytes||0)-(x?.bytes||0)});
    }
    rows.sort((a,b)=>Math.abs(b.delta)-Math.abs(a.delta) || a.name.localeCompare(b.name,'en',{numeric:true}));
    return {left,right,rows,same,formats,shapes,oneSide,overhead:b.bytes-b.weights-(a.bytes-a.weights)};
  }
  function digest(bytes) {
    if (!globalThis.crypto?.subtle) throw Error('Open the HTTPS page or the offline file in a recent browser to check a header.');
    return crypto.subtle.digest('SHA-256',bytes).then(result=>
      Array.from(new Uint8Array(result),v=>v.toString(16).padStart(2,'0')).join(''));
  }
  // For unlisted files read only the fields needed to identify the tokenizer.
  // All lengths, string arrays, keys and reads are bounded by the input prefix.
  async function inspect(bytes) {
    const view=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);
    const decoder=new TextDecoder('utf-8',{fatal:true});
    let at=0, strings=0;
    const require=ok=>{if(!ok) throw Error('Unrecognised or incomplete GGUF header. Choose the first part of a Cascade 3 model.');};
    function take(n) {
      require(Number.isSafeInteger(n) && n>=0 && at+n<=Math.min(limit,bytes.length));
      const p=at;at+=n;return p;
    }
    const u32=()=>view.getUint32(take(4),true);
    const u64=()=>{
      const value=Number(view.getBigUint64(take(8),true));
      require(Number.isSafeInteger(value));return value;
    };
    const blob=cap=>{
      const n=u64();require(n<=cap);
      const p=take(n);return bytes.subarray(p,p+n);
    };
    require(u32()===0x46554747 && u32()===3);
    const tensors=u64(), entries=u64();
    require(tensors>0 && tensors<10000 && entries>0 && entries<=4096);
    const widths=[1,1,2,2,4,4,4,1,0,0,8,8,8];
    const seen=new Set(), fields=new Map();
    for (let i=0;i<entries;i++) {
      const name=decoder.decode(blob(1024)), kind=u32();
      require(name && !seen.has(name) && kind<widths.length);
      seen.add(name);
      if (kind===8) {
        const raw=blob(limit);
        if (name==='general.architecture' && raw.length<=100) fields.set(name,decoder.decode(raw));
        if (name==='tokenizer.chat_template' && raw.length<=200000) fields.set(name,raw);
      } else if (kind===9) {
        const type=u32(), count=u64();
        require(type<widths.length && type!==9 && count<=1000000);
        if (type===8) {
          strings+=count;require(strings<=600000);
          for (let j=0;j<count;j++) {
            const s=blob(limit);
            if (name==='tokenizer.ggml.tokens' && (j===1 || j===10) && s.length<=64) fields.set(j,decoder.decode(s));
          }
        } else take(count*widths[type]);
      } else if (kind===7) {
        const value=bytes[take(1)];require(value<=1);fields.set(name,Boolean(value));
      } else if (kind===4) fields.set(name,u32());
      else take(widths[kind]);
    }
    const tpl=fields.get('tokenizer.chat_template'), bos=fields.get('tokenizer.ggml.add_bos_token');
    if (fields.get('general.architecture')!=='nemotron_h_moe' || fields.get(1)!=='<s>' ||
        fields.get(10)!=='<|im_start|>' || fields.get('tokenizer.ggml.bos_token_id')!==1 ||
        typeof bos!=='boolean' || !(tpl instanceof Uint8Array) || await digest(tpl)!==template) return null;
    return bos;
  }
  async function match(data,file) {
    if (!Number.isSafeInteger(file.size) || file.size<24) throw Error('Choose a GGUF file.');
    const candidates=data.files.filter(f=>f.first===file.size);
    const sizes=[...new Set(candidates.map(f=>f.header))];
    const length=sizes.length?Math.max(...sizes):Math.min(file.size,limit);
    if (length>limit) throw Error('Header exceeds the 8 MiB limit.');
    const bytes=new Uint8Array(await file.slice(0,length).arrayBuffer());
    if (bytes.length!==length) throw Error('The local file changed during the check.');
    const hashes=new Map();
    for (const n of sizes) hashes.set(n,await digest(bytes.subarray(0,n)));
    const hits=candidates.filter(f=>[f.digest,f.changed].includes(hashes.get(f.header)));
    const bos=hits.length?hashes.get(hits[0].header)===hits[0].digest:await inspect(bytes);
    return {hits,bos,read:bytes.length};
  }
  return {flag,initial,examples,choose,params,valid,settings,plan,command,layout,difference,label,owner,title,url,gb,binary,digest,match,inspect};
})();
if (typeof module!=='undefined') module.exports=Cascade;
