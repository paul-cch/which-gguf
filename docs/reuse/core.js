/* Only a recorded match can produce a command. No URL or local filename enters it. */
const GGUFReuse = (() => {
  'use strict';
  const families = {deepseek:'DeepSeek V4.1 Flash 1214',qwen4:'Qwen4 35B A3B'};
  const examples = {
    deepseek:['deepseek/unsloth/UD-IQ2_XXS','deepseek/unsloth/UD-Q2_K_XL'],
    qwen4:['qwen4/unsloth/Q8_0','qwen4/ISTA-DASLab/GSQ-RCO-IQ3_XXS-Q8_0'],
    bf16:['qwen4/unsloth/BF16','qwen4/ISTA-DASLab/GSQ-RCO-IQ3_XXS-BF16'],
    ista:['deepseek/unsloth/UD-IQ1_S','deepseek/ISTA-DASLab/GSQ-RCO-IQ2_XXS'],
    different:['qwen4/unsloth/UD-IQ2_XXS','qwen4/AtomicChat/AD-Q4-Quality']
  };
  const flags='--offline --fit-print on --fit off --no-repack -ngl 0 -fa on -c 32768 -ctk f16 -ctv f16 -b 512 -ub 128 -t 2 -tb 2';
  const hex = s=>typeof s==='string' && /^[a-f0-9]{64}$/.test(s);
  function check(condition) {if(!condition) throw Error('Invalid GGUF table index');}
  const valid = s=>typeof s==='string' && s.split('/').every(x=>/^[a-zA-Z0-9_][a-zA-Z0-9_.-]*$/.test(x));
  const size = n=>Number.isSafeInteger(n) && n>0 && n<2**42;
  const gb = n=>(n/1e9).toFixed(2);
  const family = id=>id.split('/')[0];
  const formatTitle = id=>{
    const [,pub,variant]=id.split('/');
    const label=variant.replace(/^table-/,'Shared table · ').replace(/^QUASAR-/,'');
    return pub+' · '+label;
  };
  const encode = (a,b)=>'#'+new URLSearchParams({from:a,to:b}).toString().replaceAll('%2F','/');
  function load(data) {
    check(data.schema===1 && data.engine==='b13638' && data.flags.join(' ')===flags);
    const files=new Map(), builds=new Map(), groups=new Map();
    const records=data.records;
    for(const [key,r] of Object.entries(records)) {
      check(hex(key)&&hex(r.group)&&hex(r.header_sha256)&&Object.hasOwn(records,r.group));
      check(size(r.size)&&size(r.payload_bytes)&&size(r.header_bytes)&&r.header_bytes<=4096);
      check(Number.isSafeInteger(r.padding_bytes)&&r.padding_bytes>=0&&r.padding_bytes<=4096);
      check(r.header_bytes+r.payload_bytes+r.padding_bytes===r.size);
      check(size(r.parts)&&size(r.part)&&r.part<=r.parts);
      const root=records[r.group];
      check(root.group===r.group && root.format===r.format && root.payload_bytes===r.payload_bytes);
      check(r.shape.length===2 && r.shape.every((n,i)=>size(n)&&n===root.shape[i]));
      if(!groups.has(r.group))groups.set(r.group,[]);
      groups.get(r.group).push(key);
    }
    function validID(id) {
      return valid(id)&&id.split('/').length===3&&Object.hasOwn(families,family(id));
    }
    for(const f of data.files) {
      check(validID(f.id)&&!files.has(f.id)&&valid(f.repo)&&f.repo.split('/').length===2);
      check(valid(f.path)&&f.repo.startsWith(f.id.split('/')[1]+'/')&&/^[a-f0-9]{40}$/.test(f.revision));
      check(hex(f.sha256)&&Object.hasOwn(records,f.sha256));
      files.set(f.id,{...f,record:records[f.sha256]});
    }
    for(const b of data.builds) {
      check(validID(b.id)&&!builds.has(b.id)&&files.has(b.table));
      const target=files.get(b.table);
      check(family(target.id)===family(b.id)&&target.repo.startsWith(b.id.split('/')[1]+'/'));
      check(b.mib===null || b.mib.length===3&&b.mib.every(size));
      check(b.files.length>0&&b.files.length<=12&&['numbered','separate'].includes(b.layout));
      const names=new Set([target.path]);
      for(const f of b.files) {
        check(valid(f.path)&&f.path.endsWith('.gguf')&&size(f.bytes)&&hex(f.sha256));
        check(!names.has(f.path)&&f.sha256!==target.sha256);
        names.add(f.path);
      }
      check(b.files[0].path.includes('-00001-of-'));
      builds.set(b.id,{...b,target,needed:b.files.reduce((n,f)=>n+f.bytes,0)});
    }
    check(files.size===87&&builds.size===89&&groups.size===17);
    function compare(a,b) {
      const have=files.get(a), want=builds.get(b);
      check(have&&want&&family(a)===family(b));
      const target=want.target;
      const sameFile=have.sha256===target.sha256;
      const equal=have.record.group===target.record.group;
      const sameType=have.record.format===target.record.format;
      const reason=a===b?'current':!want.mib?'unsupported':!sameType?'format':!equal?'data':sameFile?'file':'tensor';
      const allowed=reason==='file'||reason==='tensor';
      const total=want.needed+target.record.size;
      return {have,want,target,allowed,reason,sameFile,equal,sameType,total,
        saved:allowed?target.record.size:0,needed:allowed?want.needed:total};
    }
    function alternatives(a) {
      check(files.has(a));
      const matches=[], others=[];
      for(const b of builds.keys()) {
        if(family(b)!==family(a)||a===b)continue;
        const c=compare(a,b);
        (c.allowed?matches:others).push(c);
      }
      matches.sort((x,y)=>x.needed-y.needed||(x.want.id<y.want.id?-1:1));
      others.sort((x,y)=>formatTitle(x.want.id).localeCompare(formatTitle(y.want.id)));
      return {matches,others};
    }
    function decode(hash) {
      const raw=hash.replace(/^#/,'');
      if(!raw||['method','command','verify','compare','settings'].includes(raw))return examples.deepseek;
      const params=new URLSearchParams(raw);
      const a=params.get('from'),b=params.get('to');
      if(a===null && params.getAll('to').length===1 && builds.has(b) && builds.get(b).mib)return [null,b];
      if(!files.has(a)||!builds.has(b)||a===b||family(a)!==family(b)||
          params.getAll('from').length!==1||params.getAll('to').length!==1)return null;
      return [a,b];
    }
    function command(a,b,dry=false) {
      const {have,target,want,allowed}=compare(a,b);
      if(!allowed)return null;
      const dir='./gguf-'+target.revision.slice(0,8);
      const download=[
        'hf download '+target.repo+' \\',
        ...want.files.map(f=>'  '+f.path+' \\'),
        '  --revision '+target.revision+' --local-dir '+dir
      ];
      if(dry)return download.join('\n')+' --dry-run';
      return [
        '(',
        '  set -eu',
        "  table='./"+have.path+"'",
        '  case "$table" in *,*) echo "Use a path without commas" >&2; exit 1 ;; esac',
        '  [ -f "$table" ] || { echo "Table not found" >&2; exit 1; }',
        '  if command -v sha256sum >/dev/null 2>&1; then',
        '    actual=$(sha256sum < "$table")',
        '  else',
        '    actual=$(shasum -a 256 < "$table")',
        '  fi',
        '  [ "'+'$'+'{actual%% *}" = "'+have.sha256+'" ] || { echo "Wrong table" >&2; exit 1; }',
        ...download.map(x=>'  '+x),
        '  llama-fit-params -m '+dir+'/'+want.files[0].path+' --ple "$table" \\',
        '    '+flags,
        ')'
      ].join('\n');
    }
    const lookup=sha=>hex(sha)?[...files.values()].filter(f=>f.sha256===sha):[];
    return {files,builds,records,groups,compare,alternatives,decode,command,lookup};
  }
  return {load,examples,families,gb,encode,family,formatTitle};
})();
if (typeof module!=='undefined') module.exports=GGUFReuse;
