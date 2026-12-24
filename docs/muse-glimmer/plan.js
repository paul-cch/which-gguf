/* All numbers in the model and memory tables are bytes. No network access. */
const Glimmer = (() => {
  'use strict';
  const GiB = 2 ** 30, MiB = 2 ** 20;
  const labels = {f16:'F16', q8_0:'Q8', 'q8_0/q4_0':'Q8 / Q4', q4_0:'Q4'};
  const owner = build => build.repo.split('/')[0];
  const id = build => owner(build) + '/' + build.quant;
  const fileSize = build => build.files.reduce((sum, p) => sum + p.bytes, 0);
  const windowSize = n => n === 1048576 ? '1M' : (n / 1024) + 'K';
  const isKey = (object, key) => Object.prototype.hasOwnProperty.call(object, key);
  function defaults(data) {
    return {build:data.builds[0], ctx:262144, kv:'f16', ram:24, reserve:3,
      vision:'int4', cap:256, draft:false};
  }
  function parse(data, search) {
    const p = new URLSearchParams(search.replace(/^[?#]/,''));
    const base = defaults(data);
    base.build = data.builds.find(x => id(x) === p.get('model')) || base.build;
    if (data.lengths.includes(Number(p.get('ctx')))) base.ctx = Number(p.get('ctx'));
    if (data.caps.includes(Number(p.get('cap')))) base.cap = Number(p.get('cap'));
    if (data.caches.includes(p.get('kv'))) base.kv = p.get('kv');
    if (p.get('vision') === 'off' || isKey(data.vision, p.get('vision'))) base.vision = p.get('vision');
    base.draft = p.get('draft') === '1';
    for (const [k,min] of [['ram',1],['reserve',0]]) {
      const n = Number(p.get(k));
      if (/^\d{1,4}(?:\.\d{1,2})?$/.test(p.get(k)) && n >= min && n <= 2048) base[k] = n;
    }
    return base;
  }
  function encode(s) {
    return new URLSearchParams({model:id(s.build),ctx:s.ctx,kv:s.kv,ram:s.ram,
      reserve:s.reserve,vision:s.vision,cap:s.cap,draft:s.draft?1:0}).toString();
  }
  const projectors = {
    compact:'Compact', wide:'Wide', int4:'Meta INT4',
    q4:'Unsloth Q4_K_M', q8:'Unsloth Q8_0', bf16:'Unsloth BF16'
  };
  function answerView(query) {
    const p = new URLSearchParams(query);
    const a = isKey(projectors,p.get('a')) ? p.get('a') : 'compact';
    const b = isKey(projectors,p.get('b')) && p.get('b') !== a ? p.get('b') :
      a === 'int4' ? 'compact' : 'int4';
    const group = ['human','machine'].includes(p.get('group')) ? p.get('group') : 'all';
    return {a, b, group, metric:p.get('metric') === 'relaxed' ? 'relaxed' : 'exact'};
  }
  function answerQuery({a,b,group,metric}) {
    const p = new URLSearchParams({a,b});
    if (group !== 'all') p.set('group',group);
    if (metric !== 'exact') p.set('metric',metric);
    return p.toString();
  }
  function answerPairs(scores,{a,b,group,metric}) {
    const rows = scores.cases.filter(r => group === 'all' || group === r.group);
    const counts = {same:0,gain:0,loss:0,other:0};
    const result = rows.map(r => {
      const hit = r[a][metric], base = r[b][metric];
      const value = r[a]['matches_'+b] ? 'same' : hit === base ? 'other' : hit ? 'gain' : 'loss';
      counts[value]++;
      return value;
    });
    const proof = scores[group].scores[a].vs[b];
    if (rows.length !== scores[group].questions || counts.same !== proof.same_answer ||
        counts.gain !== proof[metric].gains || counts.loss !== proof[metric].losses) {
      throw Error('Unexpected counts');
    }
    return {rows,counts,result};
  }
  function plan(data,s) {
    const p = data.plans[s.draft ? 'dflash2':'server'][s.kv][s.ctx];
    const vision = s.vision === 'off' ? 0 : data.vision[s.vision].total[s.cap];
    const model = s.build.model;
    const cache = p.context;
    const work = p.shared ? Math.max(p.compute, p.draft_compute) : p.compute + p.draft_compute;
    const draft = p.draft_model + p.draft_context;
    const total = model + cache + work + draft + vision;
    if (total !== model + p.extra + vision) throw Error('Inconsistent memory plan');
    const left = (s.ram - s.reserve) * GiB - total;
    const usable = !vision || s.cap < s.ctx;
    return {model,cache,work,draft,vision,total,left,usable,fits:usable && left >= 0,
      disk:fileSize(s.build) + (vision ? data.vision[s.vision].bytes : 0) + (draft ? data.draft.bytes : 0)};
  }
  function longest(data,s) {
    return data.lengths.reduce((best,ctx) => plan(data,{...s,ctx}).fits ? ctx : best, 0);
  }
  function slope(data,key) {
    const p = data.plans.server[key];
    return (p[1048576].context - p[4096].context) / (1048576 - 4096) / 1024;
  }
  function device(s) {
    return 'python3 which-gguf-glimmer.pyz ' + s.build.repo + ' --quant ' + s.build.quant +
      ' --offline --context ' + s.ctx + ' --kv ' + s.kv + ' --gpu-layers 0,26,40,all --json';
  }
  function launch(data,s) {
    const files = [];
    function add(source,file,role) {
      // Only a pinned model from the bundled snapshot can appear in the generated shell command.
      if (!/^[\w.-]+\/[\w.-]+$/.test(source.repo) || !/^[0-9a-f]{40}$/.test(source.revision) ||
          !/^[\w./-]+\.gguf$/.test(file.path) || !file.path.split('/').every(part => /^[a-z0-9_][\w.-]*$/i.test(part)) ||
          !/^[0-9a-f]{64}$/.test(file.sha256)) throw Error('Invalid source in pinned snapshot');
      const path = './glimmer/' + role + '/' + file.path;
      const base = 'https://huggingface.co/' + source.repo;
      files.push({path, file, role, repo:source.repo, revision:source.revision,
        url:base+'/blob/'+source.revision+'/'+file.path,
        direct:base+'/resolve/'+source.revision+'/'+file.path,
        download:'hf download '+source.repo+' '+file.path+' --revision '+source.revision+' --local-dir ./glimmer/'+role});
      return path;
    }
    const [main] = s.build.files.map(f => add(s.build,f,'text'));
    const [key,val] = s.kv.split('/');
    const args = ['llama-server -m ' + main,'--fit off -ngl 0 -np 1 -c '+s.ctx+' -b 512 -ub 128 -fa on',
      '-ctk '+key+' -ctv '+(val || key)+' --cache-ram 0 --jinja'];
    if (s.vision !== 'off') {
      const v = data.vision[s.vision];
      args.push('--mmproj '+add(v,v,'vision')+' --no-mmproj-offload --image-max-tokens '+s.cap);
    }
    if (s.draft) {
      args.push('--spec-draft-model '+add(data.draft,data.draft,'draft'),
        '--spec-type draft-dflash2 --spec-draft-n-max 3 --spec-draft-ngl 0',
        '--spec-draft-type-k f16 --spec-draft-type-v f16');
    }
    const get = files.map(f => f.download).join('\n');
    return {files,download:get,run:args.join(' \\\n  '),checks:files.map(f=>f.file.sha256+'  '+f.path).join('\n')+'\n'};
  }
  return {GiB,MiB,labels,owner,id,fileSize,windowSize,defaults,parse,encode,plan,longest,slope,device,launch,
    projectors,answerView,answerQuery,answerPairs};
})();
if (typeof module !== 'undefined') module.exports = Glimmer;
